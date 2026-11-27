#ifndef _WSEM_KERNELS_GPU_COMMON_CUH
#define _WSEM_KERNELS_GPU_COMMON_CUH

#include "tensor.hpp"
#include "share/gpu/gpu.hpp"
#include "share/gpu/utils.cuh"

// NOTE: this extends WaveSem3D::gpu (declared in include/gpu.hpp) rather than
// introducing a separate WaveSem3D::kernels::gpu namespace, so that
// unqualified `gpu::` lookups from within WaveSem3D::kernels resolve to the
// same namespace that holds NGLL3PAD and the device GLL mirrors.
namespace WaveSem3D
{
namespace gpu
{

// default block size for the flat "one thread per work item" launches used
// by the kernels that have no per-element shared-memory reuse (bc_impl,
// sources, seismograms, frechet_el, coupling_impl).
constexpr int WAVESEM_BLOCK = 256;

/** @brief number of blocks needed to cover n work items at the given block size */
inline unsigned int grid_size(int n, int block = WAVESEM_BLOCK)
{
    return static_cast<unsigned int>((n + block - 1) / block);
}

} // namespace gpu

} // namespace WaveSem3D

#endif
