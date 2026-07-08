#include "share/mpi/PhysicsHalo.hpp"
#include "share/mpi/mpi.hpp"

#include "constants.hpp"

#include <algorithm>
#include <type_traits>


namespace WaveSem3D {

namespace {

static void halo_pack_buffer(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data
)
{
    int comm_size = nbr_indices.extent(0);
    int ndim = buf_sd.extent(1);
    #pragma omp parallel for shared(nbr_indices, buf_sd, data)
    for(int i = 0; i < comm_size; ++i) {
        const int inode = nbr_indices(i);
        for (int ii = 0; ii < ndim; ++ii) {
            buf_sd(i, ii) = data(inode, ii);
        }
    }
}

static void halo_unpack_buffer(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data
)
{
    int comm_size = nbr_indices.extent(0);
    int ndim = buf_rv.extent(1);

    #pragma omp parallel for shared(nbr_indices, buf_rv, data)
    for(int i = 0; i < comm_size; ++i) {
        const int inode = nbr_indices(i);
        for (int ii = 0; ii < ndim; ++ii) {
            #pragma omp atomic
            data(inode, ii) += buf_rv(i, ii);
        }
    }
}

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
    nbr_indices = new int[comm_size];
    for(int i = 0; i < comm_size; i++) {
        nbr_indices[i] = filter_indices[i];
    }

    // Store neighbor ranks on host (only ever consumed by host-side MPI calls).
    nbr_ranks.assign(neighbor_ranks_in,
                     neighbor_ranks_in + num_nbrs);

    // MPI request slots
    req_sd.assign(num_nbrs, MPI_REQUEST_NULL);
    req_rv.assign(num_nbrs, MPI_REQUEST_NULL);

    // -------------------------------------------------------------
    // Send/receive buffers (packed CSR layout: indexed by neighbor_ptr offsets)
    // -------------------------------------------------------------
    buf_sd = new Real[comm_size * ndim];
    buf_rv = new Real[comm_size * ndim];

#ifndef USE_GPU_AWARE_MPI
    // Pinned host staging buffers. On CPU-only builds, SharedHostPinnedSpace
    // aliases HostSpace, so create_mirror_view returns the original view (no alloc).
    // h_buf_sd = Kokkos::create_mirror_view(Kokkos::SharedHostPinnedSpace{}, buf_sd);
    // h_buf_rv = Kokkos::create_mirror_view(Kokkos::SharedHostPinnedSpace{}, buf_rv);
    h_buf_sd = new Real[comm_size * ndim];
    h_buf_rv = new Real[comm_size * ndim];
#endif

    // create MPI communicator with neighbors (for simplicity we use MPI_COMM_WORLD and rely on tags to disambiguate different patterns)
    if(comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&comm_); // in case build is called multiple times
    }
    MPI_Comm_dup(MPI_COMM_WORLD, &comm_);

    // mark that the halo has been built
    is_build_ = true;
}

/**
 * @brief Destroy the halo helper and release its duplicated MPI communicator.
 */
PhysicsHalo::~PhysicsHalo()
{
    if (comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&comm_);
        comm_ = MPI_COMM_NULL;
        delete[] nbr_indices;
        delete[] buf_sd;
        delete[] buf_rv;
#ifndef USE_GPU_AWARE_MPI
        delete[] h_buf_sd;
        delete[] h_buf_rv;
#endif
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

    // -------------------------------------------------------------
    // Pack send buffer in CSR layout: buf_sd(istart + ipt, :) = data(local_idx, :)
    // -------------------------------------------------------------
    halo_pack_buffer(
        View(nbr_indices, comm_size),
        View(buf_sd, comm_size, ndim),
        data
    );

    // -------------------------------------------------------------
    // Stage to pinned host memory if not GPU-aware; otherwise pass device pointer
    // directly. Either way, ensure the pack kernel has finished before MPI reads it.
    // -------------------------------------------------------------
    Real *buf_sd_ptr = buf_sd;
    Real *buf_rv_ptr = buf_rv;

#ifndef USE_GPU_AWARE_MPI
    // deep_copy fences the default execution space for us.
    memcpy(h_buf_sd, buf_sd, sizeof(Real) * comm_size * ndim);
    buf_sd_ptr = h_buf_sd;
    buf_rv_ptr = h_buf_rv;
#else
    // FIX: GPU-aware path doesn't go through deep_copy, so we must fence
    // explicitly before MPI reads buf_sd on the device.
    Kokkos::fence();
#endif

    // -------------------------------------------------------------
    // Post non-blocking sends and receives
    // -------------------------------------------------------------
    const int tag = 12041;
    for (int ineigh = 0; ineigh < num_nbrs; ineigh++) {
        int istart = nbr_ptr[ineigh];
        int iend   = nbr_ptr[ineigh + 1];
        int count  = iend - istart;

        int neigh_rank = nbr_ranks[ineigh];
        if (count == 0) neigh_rank = MPI_PROC_NULL;   // avoid wasted handshake

        mpi::isend(buf_sd_ptr + istart * ndim, count * ndim,
                   neigh_rank, tag, &req_sd[ineigh],comm_);
        mpi::irecv(buf_rv_ptr + istart * ndim, count * ndim,
                   neigh_rank, tag, &req_rv[ineigh],comm_);
    }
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

#ifndef USE_GPU_AWARE_MPI
    // Move received data from pinned host back to device buffer.
    memcpy(buf_rv, h_buf_rv, sizeof(Real) * comm_size * ndim);
#endif

    // -------------------------------------------------------------
    // Scatter-accumulate received contributions into local data array.
    // Multiple neighbors may contribute to the same local DOF, hence atomic_add.
    // -------------------------------------------------------------
    halo_unpack_buffer(
        View(nbr_indices, comm_size),
        View(buf_rv, comm_size, ndim),
        data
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