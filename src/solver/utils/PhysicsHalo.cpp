#include "solver/utils/PhysicsHalo.hpp"
#include "share/mpi/mpi.hpp"

#include "constants.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/halo.hpp"

#ifdef WSEM_USE_GPU  
#include "share/gpu/utils.cuh"
#endif

#include <cstring>
#include <cstdio>
#include <algorithm>
#include <type_traits>


namespace WaveSem3D {

namespace {
// Tag for the halo exchange itself. Each PhysicsHalo dups its own communicator,
// so one tag suffices to keep separate halo patterns from matching each other.
constexpr int HALO_TAG = 12041;
} // namespace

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

    // Store neighbor ranks on host (only ever consumed by host-side MPI calls).
    nbr_ranks.assign(neighbor_ranks_in,
                     neighbor_ranks_in + num_nbrs);

    // create MPI communicator with neighbors (for simplicity we use MPI_COMM_WORLD and rely on tags to disambiguate different patterns).
    // Done before the filtering below, which already needs to talk to the peers.
    if(comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&comm_); // in case build is called multiple times
    }
    MPI_Comm_dup(MPI_COMM_WORLD, &comm_);

    // -------------------------------------------------------------
    // Which entries of the shared-node list are degrees of freedom of THIS
    // physics on THIS rank.
    // -------------------------------------------------------------
    const int ntot = num_nbrs > 0 ? neighbor_ptr_in[num_nbrs] : 0;
    std::vector<int> keep(ntot);
    for(int index = 0; index < ntot; index++) {
        const int ig = neighbor_indices_in[index];
        // if ig2local_in is null, assume global ids are already local
        const int inode = ig2local_in ? ig2local_in[ig] : ig;
        keep[index] = (inode >= 0);
    }

    // A shared node may carry this physics on only ONE of the two ranks: the
    // lateral edge of a fluid region (an ocean that stops at a coastline), or a
    // fluid-solid interface the partition cuts. The rank that has it then
    // already owns every contribution the other could add, so there is nothing
    // to exchange for it -- but both sides have to agree on that, otherwise they
    // filter different subsets, pack different numbers of values into the same
    // CSR slots and the exchange desyncs. Intersect the two masks.
    //
    // Entry `index` denotes the same node on both ranks: the mesher builds the
    // lists symmetrically (mpi_boundary.cpp checks the per-pair sizes, and
    // xmesh3D's halo consistency check verifies the ordering point by point), so
    // the two mask arrays line up entry for entry.
    if(num_nbrs > 0) {
        std::vector<int> peer_keep(ntot);
        std::vector<MPI_Request> mask_sd(num_nbrs, MPI_REQUEST_NULL);
        std::vector<MPI_Request> mask_rv(num_nbrs, MPI_REQUEST_NULL);
        const int mask_tag = 12043;
        for(int ineigh = 0; ineigh < num_nbrs; ineigh++) {
            const int istart = neighbor_ptr_in[ineigh];
            const int count = neighbor_ptr_in[ineigh + 1] - istart;
            mpi::isend(keep.data() + istart, count, nbr_ranks[ineigh],
                       mask_tag, &mask_sd[ineigh], comm_);
            mpi::irecv(peer_keep.data() + istart, count, nbr_ranks[ineigh],
                       mask_tag, &mask_rv[ineigh], comm_);
        }
        MPI_Waitall(num_nbrs, mask_rv.data(), MPI_STATUSES_IGNORE);
        MPI_Waitall(num_nbrs, mask_sd.data(), MPI_STATUSES_IGNORE);
        for(int index = 0; index < ntot; index++) {
            keep[index] &= peer_keep[index];
        }
    }

    // get filtered neighbor indices and ptr
    nbr_ptr.resize(num_nbrs + 1);
    std::vector<int> filter_indices(ntot);
    comm_size = 0;
    nbr_ptr[0] = 0;
    for (int ineigh = 0; ineigh < num_nbrs; ineigh++) {
        int istart = neighbor_ptr_in[ineigh];
        int iend = neighbor_ptr_in[ineigh + 1];
        for (int index = istart; index < iend; index++) {
            if(!keep[index]) continue;
            int ig = neighbor_indices_in[index];
            filter_indices[comm_size] = ig2local_in ? ig2local_in[ig] : ig;
            comm_size++;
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

    // MPI request slots
    req_sd.assign(num_nbrs, MPI_REQUEST_NULL);
    req_rv.assign(num_nbrs, MPI_REQUEST_NULL);

    // -------------------------------------------------------------
    // Sanity check: each neighbor's filtered send count on this rank must equal
    // the peer's filtered count for the reverse direction. Both sides pack/unpack
    // by the same CSR offsets, so filtering different node subsets would desync
    // the buffers -> deadlock or silent corruption at exchange time. The mask
    // intersection above is what makes the two sides agree; this asserts it,
    // and would also catch a mesher that built the two lists in different
    // orders, which the intersection assumes it does not.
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
#ifndef WSEM_USE_GPU_AWARE_MPI
        h_buf_sd = pool_.addPinned<Real>("h_buf_sd",comm_size,ndim);
        h_buf_rv = pool_.addPinned<Real>("h_buf_rv",comm_size,ndim);
#endif
    }

    // -------------------------------------------------------------
    // Persistent send/recv requests
    //
    // Pick the MPI-visible buffers ONCE: a persistent request binds the address
    // at init time, so this cannot be decided per call as it used to be. That is
    // safe because gpu::GPU_MODE is set by gpu::initialize() before any solver
    // reaches build(), and MemoryPool hands out one stable allocation per name.
    // -------------------------------------------------------------
    mpi_buf_sd_ = buf_sd.data_handle();
    mpi_buf_rv_ = buf_rv.data_handle();
#if !defined(WSEM_USE_GPU_AWARE_MPI) && defined(WSEM_USE_GPU)
    if(gpu::GPU_MODE) {
        mpi_buf_sd_ = h_buf_sd.data_handle();
        mpi_buf_rv_ = h_buf_rv.data_handle();
    }
#endif

    for(int ineigh = 0; ineigh < num_nbrs; ineigh++) {
        const int istart = nbr_ptr[ineigh];
        const int count  = (nbr_ptr[ineigh + 1] - istart) * ndim;

        // same trick as the old exchange(): a neighbour that shares no node for
        // this physics is wired to MPI_PROC_NULL, so Start completes at once
        // instead of paying for a handshake
        const int neigh_rank = (count == 0) ? MPI_PROC_NULL : nbr_ranks[ineigh];

        mpi::send_init(mpi_buf_sd_ + istart * ndim, count,
                       neigh_rank, HALO_TAG, &req_sd[ineigh], comm_);
        mpi::recv_init(mpi_buf_rv_ + istart * ndim, count,
                       neigh_rank, HALO_TAG, &req_rv[ineigh], comm_);
    }
}

/**
 * @brief Destroy the halo helper, releasing its persistent requests and then its
 *        duplicated MPI communicator.
 *
 * Order matters: the persistent requests were created on comm_ and must be freed
 * before it is. Every request is inactive here, since async_update waits on both
 * directions before returning.
 */
PhysicsHalo::~PhysicsHalo()
{
    for (auto &r : req_sd) {
        if (r != MPI_REQUEST_NULL) MPI_Request_free(&r);
    }
    for (auto &r : req_rv) {
        if (r != MPI_REQUEST_NULL) MPI_Request_free(&r);
    }

    if (comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&comm_);
        comm_ = MPI_COMM_NULL;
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
    // Stage to pinned host memory if not GPU-aware; otherwise MPI reads the
    // device buffer directly. Which of the two is bound to the persistent
    // requests was decided in build(); all that remains here is to fill it and
    // to ensure the pack kernel has finished before MPI reads it.
    // -------------------------------------------------------------
#if !defined(WSEM_USE_GPU_AWARE_MPI) && defined(WSEM_USE_GPU)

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
    }
#endif

#ifdef WSEM_USE_GPU
    // Fence the host on the compute stream before MPI touches either buffer,
    // staged or CUDA-aware alike. Send side: the pack kernel (and, staged, the
    // device->host copy) must have finished before MPI reads buf_sd/h_buf_sd.
    // Receive side: the previous exchange's unpack (and, staged, its
    // host->device copy) may still be reading buf_rv/h_buf_rv when the receives
    // are re-armed below. Without this, CUDA-aware runs on more than one GPU
    // exchanged stale halos and diverged.
    if(gpu::GPU_MODE) {
        gpu::sync_compute_stream();
    }
#endif


    // -------------------------------------------------------------
    // Arm the persistent requests built in build(). Receives first, so a
    // neighbour's data has somewhere to land as early as possible.
    // -------------------------------------------------------------
    MPI_Startall(num_nbrs, req_rv.data());
    MPI_Startall(num_nbrs, req_sd.data());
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

#if !defined(WSEM_USE_GPU_AWARE_MPI) && defined(WSEM_USE_GPU)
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