#ifndef _WAVESEM_HALOSYNC_H
#define _WAVESEM_HALOSYNC_H

#include "constants.hpp"
#include "MemoryPool.hpp"
#include "share/mpi/mpi.hpp"

#include <memory>

namespace WaveSem3D {

struct PhysicsHalo
{
    int ndim = 1;
    int comm_size = 0; // number of points to communicate, i.e. sum of npts_neighbor
    int num_nbrs = 0; // number of neighboring processes

    // communication data, csr layout for packing/unpacking
    std::vector<int> nbr_ranks; // shape(num_nbrs), nbr_ranks[i] is the rank of neighbor i
    std::vector<int> nbr_ptr; // shape(num_nbrs+1), nbr_ptr[i] is the starting index of neighbor i in nbr_indices

    // Persistent MPI requests, shape(num_nbrs). Created once in build() and
    // armed with MPI_Startall per exchange; the peer, count, buffer and tag are
    // fixed for the life of the halo, which is exactly what MPI_Send_init wants.
    // Freed in the destructor, before comm_.
    std::vector<MPI_Request> req_sd,req_rv;

    // buffers for sending and receiving data, shape(comm_size,ndim)
    View<int,1> nbr_indices;
    View<Real,2> buf_sd,buf_rv; // shape(comm_size,ndim), send and receive buffers

    View<Real,2> h_buf_sd,h_buf_rv; // pinned host buffers for staging if using GPU and not GPU-aware MPI

    void build(
        int ndim_in,
        int num_neighbors_in,
        const int *ig2local_in,
        const int *neighbor_ranks_in,
        const int *neighbor_ptr_in,
        const int *neighbor_indices_in
    );

    void async_send(View<const Real, 2> data);
    void async_update(View<Real, 2> data);
    void sync_data(View<Real, 2> data);

    ~PhysicsHalo();

private:
    MPI_Comm comm_ = MPI_COMM_NULL;

    // The buffers actually handed to MPI: the device buffers, or the pinned
    // staging ones when running on GPU without GPU-aware MPI. Chosen once in
    // build() rather than per call, because a persistent request binds the
    // address at init time. Safe because gpu::GPU_MODE is fixed by
    // gpu::initialize() before any solver calls build().
    Real *mpi_buf_sd_ = nullptr, *mpi_buf_rv_ = nullptr;

    MemoryPool pool_;

};

} // namespace WaveSem3D

#endif