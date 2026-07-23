#include "solver/utils/PhysicsHalo.hpp"
#include "share/mpi/mpi.hpp"

#include "constants.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/halo.hpp"

#ifdef USE_GPU  
#include "share/gpu/utils.cuh"
#endif

#include <cstring>
#include <cstdio>
#include <algorithm>
#include <type_traits>


namespace WaveSem3D {

/**
 * @brief Build the halo communication pattern and allocate all send/receive
 *        metadata and buffers.
 * @param ndim_in Number of components per local degree of freedom.
 * @param num_neighbors_in Number of neighboring MPI ranks in this halo pattern.
 * @param ig2local_in Optional global-to-local index map used to filter incoming
 *        global ids down to locally owned indices.
 * @param neighbor_ranks_in Neighbor rank list, shape (num_neighbors).
 * @param neighbor_ptr_in CSR offsets for neighbor_indices_in, shape
 *        (num_neighbors + 1).
 * @param neighbor_indices_in Input ids for the halo graph, shape
 *        (neighbor_ptr_in[num_neighbors]).
 */
void PhysicsHalo::
build(
    int ndim_in,
    int num_neighbors_in,
    const int *ig2local_in,
    const int *neighbor_ranks_in,
    const int *neighbor_ptr_in,
    const int *neighbor_indices_in
)
{
    ndim          = ndim_in;
    num_nbrs = num_neighbors_in;

    // get filtered neighbor indices and ptr based on ig2local_in mapping
    nbr_ptr.resize(num_nbrs + 1);
    std::vector<int> filter_indices(neighbor_ptr_in[num_nbrs]);
    comm_size = 0;
    nbr_ptr[0] = 0;
    for (int ineigh = 0; ineigh < num_nbrs; ineigh++) {
        int istart = neighbor_ptr_in[ineigh];
        int iend = neighbor_ptr_in[ineigh + 1];
        for (int index = istart; index < iend; index++) {
            int ig = neighbor_indices_in[index];
            int inode = ig2local_in ? ig2local_in[ig] : ig;  // if ig2local_in is null, assume global ids are already local
            if (inode >= 0) {
                filter_indices[comm_size] = inode;
                comm_size++;
            }
        }
        nbr_ptr[ineigh + 1] = comm_size;
    }

    // -------------------------------------------------------------
    // Communication metadata
    // -------------------------------------------------------------
    std::vector<int> nbr_indices_vec;
    nbr_indices_vec.resize(comm_size);
    for(int i = 0; i < comm_size; i++) {
        nbr_indices_vec[i] = filter_indices[i];
    }

    // Store neighbor ranks on host (only ever consumed by host-side MPI calls).
    nbr_ranks.assign(neighbor_ranks_in,
                     neighbor_ranks_in + num_nbrs);

    // MPI request slots
    req_sd.assign(num_nbrs, MPI_REQUEST_NULL);
    req_rv.assign(num_nbrs, MPI_REQUEST_NULL);

    // create MPI communicator with neighbors (for simplicity we use MPI_COMM_WORLD and rely on tags to disambiguate different patterns)
    if(comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&comm_); // in case build is called multiple times
    }
    MPI_Comm_dup(MPI_COMM_WORLD, &comm_);

    // -------------------------------------------------------------
    // Sanity check: each neighbor's filtered send count on this rank must equal
    // the peer's filtered count for the reverse direction. Both sides pack/unpack
    // by the same CSR offsets, so if a shared interface is split across MPI ranks
    // for this physics (e.g. a fluid-solid interface cut between ranks), the two
    // sides filter different node subsets and the buffers desync -> deadlock or
    // silent corruption at exchange time. Catch it here with a clear error.
    // -------------------------------------------------------------
    if(num_nbrs > 0) {
        std::vector<int> my_counts(num_nbrs), peer_counts(num_nbrs);
        std::vector<MPI_Request> chk_sd(num_nbrs, MPI_REQUEST_NULL);
        std::vector<MPI_Request> chk_rv(num_nbrs, MPI_REQUEST_NULL);
        const int check_tag = 12042;
        for(int ineigh = 0; ineigh < num_nbrs; ineigh++) {
            my_counts[ineigh] = nbr_ptr[ineigh + 1] - nbr_ptr[ineigh];
        }
        for(int ineigh = 0; ineigh < num_nbrs; ineigh++) {
            mpi::isend(&my_counts[ineigh], 1, nbr_ranks[ineigh], check_tag,
                       &chk_sd[ineigh], comm_);
            mpi::irecv(&peer_counts[ineigh], 1, nbr_ranks[ineigh], check_tag,
                       &chk_rv[ineigh], comm_);
        }
        MPI_Waitall(num_nbrs, chk_rv.data(), MPI_STATUSES_IGNORE);
        MPI_Waitall(num_nbrs, chk_sd.data(), MPI_STATUSES_IGNORE);

        int myrank = mpi::rank(comm_);
        for(int ineigh = 0; ineigh < num_nbrs; ineigh++) {
            if(my_counts[ineigh] != peer_counts[ineigh]) {
                fprintf(stderr,
                    "PhysicsHalo::build: halo count mismatch between rank %d and "
                    "neighbor rank %d (%d vs %d); a shared interface is likely split "
                    "across MPI ranks for this physics.\n",
                    myrank, nbr_ranks[ineigh], my_counts[ineigh], peer_counts[ineigh]);
                MPI_Abort(comm_, 1);
            }
        }
    }

    // -------------------------------------------------------------
    // Send/receive buffers (packed CSR layout: indexed by neighbor_ptr offsets)
    // -------------------------------------------------------------
    buf_sd = pool_.addDevice<Real>("buf_sd",comm_size,ndim);
    buf_rv = pool_.addDevice<Real>("buf_rv",comm_size,ndim);

    // allocate buffers on host or device
    nbr_indices = pool_.addDevice<int>("nbr_indices",comm_size);

    // deep copy neighbor indices to device if using GPU
    detail::deep_copy(nbr_indices, View<const int,1>(nbr_indices_vec.data(), comm_size));

    // allocate pinned host buffers for staging if using GPU and not GPU-aware MPI
    if(gpu::GPU_MODE) {
#ifndef USE_GPU_AWARE_MPI
        h_buf_sd = pool_.addPinned<Real>("h_buf_sd",comm_size,ndim);
        h_buf_rv = pool_.addPinned<Real>("h_buf_rv",comm_size,ndim);
#endif
    }
}

/**
 * @brief Destroy the halo helper and release its duplicated MPI communicator.
 */
PhysicsHalo::~PhysicsHalo()
{
    if (comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&comm_);
        comm_ = MPI_COMM_NULL;
    }
}

static void 
exchange(
    int num_nbrs, const int *nbr_ptr, const int *nbr_ranks, int ndim,
    Real *buf_sd_ptr, Real *buf_rv_ptr, 
    std::vector<MPI_Request> &req_sd, std::vector<MPI_Request> &req_rv,
    MPI_Comm comm)
{
    const int tag = 12041;
    for (int ineigh = 0; ineigh < num_nbrs; ineigh++) {
        int istart = nbr_ptr[ineigh];
        int iend   = nbr_ptr[ineigh + 1];
        int count  = iend - istart;

        int neigh_rank = nbr_ranks[ineigh];
        if (count == 0) neigh_rank = MPI_PROC_NULL;   // avoid wasted handshake

        mpi::isend(buf_sd_ptr + istart * ndim, count * ndim,
                   neigh_rank, tag, &req_sd[ineigh],comm);
        mpi::irecv(buf_rv_ptr + istart * ndim, count * ndim,
                   neigh_rank, tag, &req_rv[ineigh],comm);
    }
}

/**
 * @brief Start an asynchronous halo exchange by packing the send buffer and
 *        posting matching non-blocking sends and receives.
 * @param data Local data array, shape (ndof, ndim).
 */
void PhysicsHalo::
async_send(View<const Real, 2> data)
{
    if (num_nbrs == 0) return;

    kernels::halo_pack_buffer(
        nbr_indices,
        buf_sd,
        data,
        gpu::GPU_MODE
    );

    // -------------------------------------------------------------
    // Stage to pinned host memory if not GPU-aware; otherwise pass device pointer
    // directly. Either way, ensure the pack kernel has finished before MPI reads it.
    // -------------------------------------------------------------
    Real *buf_sd_ptr = buf_sd.data_handle();
    Real *buf_rv_ptr = buf_rv.data_handle();

#if !defined(USE_GPU_AWARE_MPI) && defined(USE_GPU)

    if(gpu::GPU_MODE) {
        // get compute_stream
        cudaStream_t compute_stream = (cudaStream_t)(gpu::stream_compute);

        // Stage the packed buffer to pinned host memory. copyAsync is queued on
        // the compute stream after the pack kernel, but it does NOT fence the
        // host — so we must synchronize before MPI reads h_buf_sd, or MPI (eager
        // sends) will transfer stale data. (The Kokkos reference relies on the
        // fencing Kokkos::deep_copy here; gpu::copyAsync does not fence.)
        gpu::copyAsync(
            h_buf_sd.data_handle(),
            buf_sd.data_handle(),
            comm_size * ndim, 1,
            compute_stream
        );
        gpu::sync_compute_stream(); // ensure the device->host copy has completed before MPI reads it
        buf_sd_ptr = h_buf_sd.data_handle();
        buf_rv_ptr = h_buf_rv.data_handle();
    }
#endif


    // -------------------------------------------------------------
    // Post non-blocking sends and receives
    // -------------------------------------------------------------
    exchange(
        num_nbrs, nbr_ptr.data(), nbr_ranks.data(), ndim,
        buf_sd_ptr, buf_rv_ptr,
        req_sd, req_rv,
        comm_
    );
}


/**
 * @brief Finish a previously posted asynchronous halo exchange by waiting for
 *        receives and accumulating remote contributions into the local field.
 * @param data Local data array, shape (ndof, ndim).
 */
void PhysicsHalo::
async_update(View<Real, 2> data)
{
    if (num_nbrs == 0) return;

    // Wait for incoming data
    MPI_Waitall(num_nbrs, req_rv.data(), MPI_STATUSES_IGNORE);

#if !defined(USE_GPU_AWARE_MPI) && defined(USE_GPU)
    // get compute_stream
    cudaStream_t compute_stream = (cudaStream_t)(gpu::stream_compute);

    if(gpu::GPU_MODE) {
        // copy from pinned host memory to device
        gpu::copyAsync(
            buf_rv.data_handle(), 
            h_buf_rv.data_handle(), 
            comm_size * ndim, 0, 
            compute_stream
        );

        // syn is not required as the unpack will use this stream
    }
#endif
        
    // -------------------------------------------------------------
    // Unpack receive buffer in CSR layout: data(local_idx, :) += buf_rv(istart + ipt, :)
    // -------------------------------------------------------------
    kernels::halo_unpack_buffer(
        nbr_indices,
        buf_rv,
        data,
        gpu::GPU_MODE
    );

    // Wait for sends to complete so buffers are safe to reuse on next call
    MPI_Waitall(num_nbrs, req_sd.data(), MPI_STATUSES_IGNORE);
}


/**
 * @brief Execute the full halo exchange synchronously using the paired async
 *        send and update steps.
 * @param data Local data array, shape (ndof, ndim).
 */
void PhysicsHalo::
sync_data(View<Real, 2> data)
{
    async_send(data);
    async_update(data);
}

} // namespace WaveSem3D