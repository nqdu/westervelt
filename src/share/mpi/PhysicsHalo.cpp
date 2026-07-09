#include "share/mpi/PhysicsHalo.hpp"
#include "share/mpi/mpi.hpp"

#include "gpu/gpu.hpp"
#include "constants.hpp"

#include "kernels/halo.hpp"

#ifdef USE_GPU  
#include "gpu/utils.cuh"
#endif

#include <cstring>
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
    nbr_indices_store_.resize(comm_size);
    nbr_indices = View(nbr_indices_store_.data(), comm_size);
    for(int i = 0; i < comm_size; i++) {
        nbr_indices[i] = filter_indices[i];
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


    // get use_gpu flag from global gpu::GPU_MODE
    using gpu::GPU_MODE;

    // -------------------------------------------------------------
    // Send/receive buffers (packed CSR layout: indexed by neighbor_ptr offsets)
    // -------------------------------------------------------------
    buf_sd_store_.resize(comm_size * ndim);
    buf_rv_store_.resize(comm_size * ndim);
    buf_sd = View(buf_sd_store_.data(), comm_size, ndim);
    buf_rv = View(buf_rv_store_.data(), comm_size, ndim);

    if(GPU_MODE) {
        this -> build_gpu();
    }

}

void PhysicsHalo::
build_gpu()
{
#ifdef USE_GPU

    dev_ptr = std::make_unique<PhysicsHaloDevice>();

    // allocate device buffers (comm_size and ndim are already set in build())
    dev_ptr->nbr_indices = dev_ptr->dm_device.add<int>("nbr_indices",comm_size);
    dev_ptr->buf_sd = dev_ptr->dm_device.add<Real>("buf_sd",comm_size,ndim);
    dev_ptr->buf_rv = dev_ptr->dm_device.add<Real>("buf_rv",comm_size,ndim);

    // allocate pinned host buffers for staging
#ifndef USE_GPU_AWARE_MPI
    dev_ptr->h_buf_sd = dev_ptr->dm_host.add<Real>("h_buf_sd",comm_size,ndim);
    dev_ptr->h_buf_rv = dev_ptr->dm_host.add<Real>("h_buf_rv",comm_size,ndim);
#endif

    // copy neighbor indices to device (host -> device)
    gpuErrchk(gpu::copy(dev_ptr->nbr_indices.data_handle(), nbr_indices.data_handle(), comm_size, 0));

#endif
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
        data
    );


    // -------------------------------------------------------------
    // Post non-blocking sends and receives
    // -------------------------------------------------------------
    exchange(
        num_nbrs, nbr_ptr.data(), nbr_ranks.data(), ndim,
        buf_sd.data_handle(), buf_rv.data_handle(),
        req_sd, req_rv,
        comm_
    );
}

void PhysicsHalo::
async_send_gpu(View<const Real, 2> data)
{
#ifdef USE_GPU

    if(num_nbrs == 0) return;

    kernels::halo_pack_buffer_gpu(
        dev_ptr->nbr_indices,
        dev_ptr->buf_sd,
        data
    );

    // -------------------------------------------------------------
    // Stage to pinned host memory if not GPU-aware; otherwise pass device pointer
    // directly. Either way, ensure the pack kernel has finished before MPI reads it.
    // -------------------------------------------------------------
    Real *buf_sd_ptr = dev_ptr->buf_sd.data_handle();
    Real *buf_rv_ptr = dev_ptr->buf_rv.data_handle();

    // get compute_stream
    cudaStream_t compute_stream = (cudaStream_t)(gpu::stream_compute);

#ifndef USE_GPU_AWARE_MPI
    // deep_copy fences the default execution space for us.
    gpu::copyAsync(
        dev_ptr->h_buf_sd.data_handle(), 
        dev_ptr->buf_sd.data_handle(), 
        comm_size * ndim, 1, 
        compute_stream
    );
    buf_sd_ptr = dev_ptr->h_buf_sd.data_handle();
    buf_rv_ptr = dev_ptr->h_buf_rv.data_handle();
#endif

    // sync compute stream to ensure pack kernel and copyAsync are finished before MPI reads the buffer
    gpuErrchk(gpu::synchronize(compute_stream));
    // -------------------------------------------------------------
    // Post non-blocking sends and receives
    // -------------------------------------------------------------
    exchange(
        num_nbrs, nbr_ptr.data(), nbr_ranks.data(), ndim,
        buf_sd_ptr, buf_rv_ptr,
        req_sd, req_rv,
        comm_
    );

#endif // USE_GPU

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
        
    // -------------------------------------------------------------
    // Unpack receive buffer in CSR layout: data(local_idx, :) += buf_rv(istart + ipt, :)
    // -------------------------------------------------------------
    kernels::halo_unpack_buffer(
        nbr_indices,
        buf_rv,
        data
    );

    // Wait for sends to complete so buffers are safe to reuse on next call
    MPI_Waitall(num_nbrs, req_sd.data(), MPI_STATUSES_IGNORE);
}

void PhysicsHalo::
async_update_gpu(View<Real, 2> data)
{
#ifdef USE_GPU
    if (num_nbrs == 0) return;

    // Wait for incoming data
    MPI_Waitall(num_nbrs, req_rv.data(), MPI_STATUSES_IGNORE);

    // get compute_stream
    cudaStream_t compute_stream = (cudaStream_t)(gpu::stream_compute);

#ifndef USE_GPU_AWARE_MPI
    // copy from pinned host memory to device
    gpu::copyAsync(
        dev_ptr->buf_rv.data_handle(), 
        dev_ptr->h_buf_rv.data_handle(), 
        comm_size * ndim, 0, 
        compute_stream
    );
#endif

    // sync compute stream to ensure copyAsync is finished before unpack kernel reads the buffer
    gpuErrchk(gpu::synchronize(compute_stream));

    // -------------------------------------------------------------
    // Unpack receive buffer in CSR layout: data(local_idx, :) += buf_rv(istart + ipt, :)
    // -------------------------------------------------------------
    kernels::halo_unpack_buffer_gpu(
        dev_ptr->nbr_indices,
        dev_ptr->buf_rv,
        data
    );

    // Wait for sends to complete so buffers are safe to reuse on next call
    MPI_Waitall(num_nbrs, req_sd.data(), MPI_STATUSES_IGNORE);

#endif // USE_GPU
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