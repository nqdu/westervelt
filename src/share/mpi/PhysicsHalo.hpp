#ifndef _WAVESEM_HALOSYNC_H
#define _WAVESEM_HALOSYNC_H

#include "constants.hpp"
#include "tensor.hpp"
#include "share/mpi/mpi.hpp"

#include <memory>

namespace WaveSem3D {

// gpu counterpart of the halo exchange, using pinned host buffers for staging
struct PhysicsHaloDevice {

    bool is_build_ = false;
    Real *buf_sd = nullptr, *buf_rv = nullptr; // raw pointer to device buffer, shape(comm_size,ndim)
    int *nbr_indices = nullptr; // shape(comm_size)
    Real *h_buf_sd = nullptr, *h_buf_rv = nullptr; // raw pointer to host pinned buffer, shape(comm_size,ndim)

    ~PhysicsHaloDevice();
};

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
    std::vector<int> nbr_indices; // shape(comm_size), nbr_indices[i] is the local index of the i-th point to communicate
    std::vector<Real> buf_sd,buf_rv; // shape(comm_size,ndim), send and receive buffers

    // device
    std::unique_ptr<PhysicsHaloDevice> dev_ptr = nullptr;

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

    // gpu functions
    void build_gpu();
    void async_send_gpu(View<const Real, 2> data);
    void async_update_gpu(View<Real, 2> data);

    ~PhysicsHalo();

private:
    MPI_Comm comm_ = MPI_COMM_NULL;
};

} // namespace WaveSem3D

#endif