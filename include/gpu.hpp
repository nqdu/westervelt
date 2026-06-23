#ifndef _WAVESEM_GPU_H
#define _WAVESEM_GPU_H

// Marks functions (e.g. the constitutive models in kernels/constituitive.hpp
// and the contraction helpers in kernels/mxm.hpp) that are shared between the
// serial CPU kernels (src/kernels) and the CUDA kernels (src/kernels/gpu), so
// that the very same header can be __device__-callable when compiled with
// nvcc and a plain inline function otherwise.
#if defined(__CUDACC__)
    #define WAVESEM_INLINE __forceinline__ __host__ __device__
#else
    #define WAVESEM_INLINE inline
#endif

namespace WaveSem3D
{

namespace gpu {

extern bool GPU_MODE;
constexpr int NGLL3PAD = 128; // padded number of GLL points per element (for GPU memory alignment)

extern long COMPUTE_STREAM, COPY_STREAM;

}

}

#endif