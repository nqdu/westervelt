#ifndef _WAVESEM_HALOSYNC_H
#define _WAVESEM_HALOSYNC_H

#include "constants.hpp"
#include "tensor.hpp"
#include "share/mpi/mpi.hpp"

namespace WaveSem3D {

struct PhysicsHalo
{
    int ndim = 1;
    int comm_size = 0; // number of points to communicate, i.e. sum of npts_neighbor
    int num_nbrs = 0; // number of neighboring processes

    // communication data, csr layout for packing/unpacking
    std::vector<int> nbr_ranks; // shape(num_nbrs), nbr_ranks[i] is the rank of neighbor i
    std::vector<int> nbr_ptr; // shape(num_nbrs+1), nbr_ptr[i] is the starting index of neighbor i in nbr_indices

    // mpi communication data and buffers
    std::vector<MPI_Request> req_sd,req_rv; /// shape(num_nbrs)

    // buffers for sending and receiving data, shape(comm_size,ndim)
    int *nbr_indices; // shape(comm_size)
    Real *buf_sd,*buf_rv; // raw pointer to device buffer, shape(comm_size,ndim)
    Real *h_buf_sd,*h_buf_rv; // raw pointer to host pinned buffer, shape(comm_size,ndim)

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
    bool is_build_ = false;
};

} // namespace WaveSem3D

#endif