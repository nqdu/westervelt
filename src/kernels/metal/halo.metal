// Metal counterpart of kernels/gpu/halo.cu (gpu-portability plan 4.10): the
// MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal launchers
// (C++ compiler, -x c++), line for line with the CUDA ones.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// params of halo_pack_buffer_kernel: nbr_indices(1), buf_sd(2), data(2) extents
struct halo_pack_params {
    uint nbr_indices_e0;
    uint buf_sd_e0, buf_sd_e1;
    uint data_e0, data_e1;
};

/// gather the MPI-neighbor nodes of data into the contiguous send buffer buf_sd
[[kernel]] void halo_pack_buffer_kernel(
    device int         *nbr_indices_p [[buffer(0)]],
    device float       *buf_sd_p      [[buffer(1)]],
    device const float *data_p        [[buffer(2)]],
    constant halo_pack_params &p      [[buffer(3)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device int *nbr_indices = nbr_indices_p;
    const uint nbr_indices_e0 = p.nbr_indices_e0;
    device float *buf_sd = buf_sd_p;
    const uint buf_sd_e1 = p.buf_sd_e1;
    device const float *data = data_p;
    const uint data_e1 = p.data_e1;

    int idx = blockIdx_x * blockDim_x + threadIdx_x;
    int comm_size = nbr_indices_e0;
    int ndim = buf_sd_e1;
    if (idx < comm_size * ndim) {
        const int i = idx / ndim;
        const int ii = idx - i * ndim;
        const int inode = nbr_indices[i];
        buf_sd[i * buf_sd_e1 + ii]= data[inode * data_e1 + ii];
    }
}

/// params of halo_unpack_buffer_kernel: nbr_indices(1), buf_rv(2), data(2) extents
struct halo_unpack_params {
    uint nbr_indices_e0;
    uint buf_rv_e0, buf_rv_e1;
    uint data_e0, data_e1;
};

/// scatter-add the received buffer buf_rv back onto data at the neighbor nodes
[[kernel]] void halo_unpack_buffer_kernel(
    device const int   *nbr_indices_p [[buffer(0)]],
    device const float *buf_rv_p      [[buffer(1)]],
    device float       *data_p        [[buffer(2)]],
    constant halo_unpack_params &p    [[buffer(3)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device const int *nbr_indices = nbr_indices_p;
    const uint nbr_indices_e0 = p.nbr_indices_e0;
    device const float *buf_rv = buf_rv_p;
    const uint buf_rv_e1 = p.buf_rv_e1;
    device float *data = data_p;
    const uint data_e1 = p.data_e1;

    int idx = blockIdx_x * blockDim_x + threadIdx_x;
    int comm_size = nbr_indices_e0;
    int ndim = buf_rv_e1;
    if (idx < comm_size * ndim) {
        const int i = idx / ndim;
        const int ii = idx - i * ndim;
        const int inode = nbr_indices[i];
        atomic_add(&data[inode * data_e1 + ii], buf_rv[i * buf_rv_e1 + ii]);
    }
}

#else // the launchers

#include "kernels/metal/common.h"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/** @brief launch halo_pack_buffer_kernel */
void halo_pack_buffer_gpu(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data
)
{
    int comm_size = nbr_indices.extent(0);
    int ndim = buf_sd.extent(1);

    int threads_per_block = 256;
    int num_blocks = (comm_size * ndim + threads_per_block - 1) / threads_per_block;

    // no work: no launch
    if (num_blocks <= 0) return;

    gpu::metal::launch("halo_pack_buffer_kernel", num_blocks, threads_per_block, 0)(
        nbr_indices, buf_sd, data
    );
}

/** @brief launch halo_unpack_buffer_kernel */
void halo_unpack_buffer_gpu(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data
)
{
    int comm_size = nbr_indices.extent(0);
    int ndim = buf_rv.extent(1);

    int threads_per_block = 256;
    int num_blocks = (comm_size * ndim + threads_per_block - 1) / threads_per_block;

    // no work: no launch
    if (num_blocks <= 0) return;

    gpu::metal::launch("halo_unpack_buffer_kernel", num_blocks, threads_per_block, 0)(
        nbr_indices, buf_rv, data
    );
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
