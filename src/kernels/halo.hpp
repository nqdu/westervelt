#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D {

namespace kernels {

void halo_pack_buffer(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data,bool gpu_mode = false
);

void halo_unpack_buffer(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data,bool gpu_mode = false);

} // namespace kernel
} // namespace WaveSem3D
