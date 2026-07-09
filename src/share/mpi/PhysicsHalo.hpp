#ifndef _WAVESEM_HALOSYNC_H
#define _WAVESEM_HALOSYNC_H

#include "constants.hpp"
#include "DataManager.hpp"
#include "share/mpi/mpi.hpp"

#include <memory>

namespace WaveSem3D {

// gpu counterpart of the halo exchange, using pinned host buffers for staging
struct PhysicsHaloDevice {

    View<int,1> nbr_indices;
    View<Real,2> buf_sd,buf_rv; // shape(comm_size,ndim), send and receive buffers
    View<Real,2> h_buf_sd,h_buf_rv; // shape(comm_size,ndim), send and receive buffers on host pinned memory

    DataManager dm_device = DataManager(detail::MemorySpace::Device);
    DataManager dm_host = DataManager(detail::MemorySpace::Pinned);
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
    View<int,1> nbr_indices;
    View<Real,2> buf_sd,buf_rv; // shape(comm_size,ndim), send and receive buffers
    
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

    // storage
    std::vector<int> nbr_indices_store_;
    std::vector<Real> buf_sd_store_, buf_rv_store_;
};

} // namespace WaveSem3D

#endif