#include "halo.hpp"

namespace WaveSem3D {

namespace kernel {

void halo_pack_buffer(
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

void halo_unpack_buffer(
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

#ifndef USE_GPU
// stub implementations for GPU versions of the halo pack/unpack functions when GPU support is not enabled
void halo_pack_buffer_gpu(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data
){}

void halo_unpack_buffer_gpu(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data
){}

#endif // USE_GPU

}// namespace kernel
} // namespace WaveSem3D
