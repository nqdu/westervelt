#ifndef _WSEM_GPU_UTILS_H
#define _WSEM_GPU_UTILS_H

// Device-side header: included by the .cu files and by share/gpu/resource.cpp
// (and MemoryPool.cpp, for Thrust), never by any other host file -- those see
// only the vendor-free share/gpu/gpu.hpp.
//
// It holds the vendor include, the stream type, the launch-bounds macro and the
// warp size. Runtime calls go through gpu.hpp (implemented in resource.cpp);
// the few vendor calls elsewhere (quadrature.cu's symbol copies) #ifdef locally.

#include <cstdint>
#include "share/gpu/gpu.hpp"

#ifdef WSEM_GPU_HIP
// the full runtime (kernel launch, device intrinsics) only for device code; a
// host compiler gets the runtime API alone
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <hip/hip_runtime_api.h>
#endif
#else
#include <cuda_runtime.h>
#endif

// __launch_bounds__(max threads per block, min blocks per SM). HIP reads the
// second argument as min WAVES per EU, a different quantity, so there only the
// thread bound is kept (no AMD occupancy tuning before it has been run there).
#ifdef WSEM_GPU_HIP
#define WSEM_LAUNCH_BOUNDS(max_threads, min_blocks) __launch_bounds__(max_threads)
#else
#define WSEM_LAUNCH_BOUNDS(max_threads, min_blocks) __launch_bounds__(max_threads, min_blocks)
#endif

namespace WaveSem3D
{

namespace gpu
{

// the runtime stream type; a stream id of gpu.hpp becomes one by a cast:
//   auto stream = (gpu::gpuStream_t)gpu::stream_compute;
#ifdef WSEM_GPU_HIP
using gpuStream_t = hipStream_t;
#else
using gpuStream_t = cudaStream_t;
#endif

// ---------------------------------------------------------------------------
//  Warp size of the target hardware: WSEM_WARP_SIZE, set by CMake from the
//  target archs. CUDA: 32. HIP: 64 for gfx8/gfx9 (GCN, CDNA), 32 for RDNA
//  (gfx10/11/12; HIP refuses wave64 there). One build has one warp size, so
//  CMake refuses a list mixing the two families, and resource.cpp refuses at
//  start-up a device whose arch was not built.
//
//  The block reductions (reduceAbsMax in utils.cu, the dot kernels in
//  spmat_blas.cu, hydrostatic_residual_kernel in gravity.cu) shuffle over
//  warp_size lanes, use lane = tid % warp_size, warp = tid / warp_size, and keep
//  one shared slot per warp, at most max_block_warps of them.
// ---------------------------------------------------------------------------
#ifndef WSEM_WARP_SIZE
#error "WSEM_WARP_SIZE is undefined: it is set by CMake (32 for CUDA, from WSEM_HIP_ARCH for HIP)"
#endif
constexpr int warp_size = WSEM_WARP_SIZE;
constexpr int max_block_threads = 1024;
constexpr int max_block_warps   = max_block_threads / warp_size;

} // namespace gpu
} // namespace WaveSem3D

#endif
