#ifndef _WAVESEM_GPU_SPMAT_BLAS_H
#define _WAVESEM_GPU_SPMAT_BLAS_H

#include "numerical.hpp"
#include "tensor.hpp"

// Device-side BLAS-1 kernels used by the Krylov solvers in
// src/share/spmat/spmat.cpp when the operator works on device memory.
//
// These are plain C++ declarations (no CUDA syntax) so the header can be
// included from ordinary .cpp translation units. When USE_GPU is defined the
// definitions live in spmat_blas.cu; otherwise this header provides inline
// no-op stubs so callers can write `if(gpu_mode){ gpu::spmat_xxx(...); }`
// unconditionally (the stubs are never reached because gpu_mode is always
// false in a CPU build).

namespace WaveSem3D
{
namespace kernels
{

#ifdef USE_GPU

// y += a * x
void spmat_axpy(Real a, View<const Real,1> x, View<Real,1> y);

// x *= a
void spmat_scal(Real a, View<Real,1> x);

// y = a * x
void spmat_copy_scaled(Real a, View<const Real,1> x, View<Real,1> y);

// y = x + b * y
void spmat_xpby(View<const Real,1> x, Real b, View<Real,1> y);

// weighted local dot product:  sum_i x_i * y_i * w_i  (w may be empty -> w_i = 1)
double spmat_wdot(View<const Real,1> x, View<const Real,1> y, View<const Real,1> w);

#else // !USE_GPU : no-op host stubs

inline void spmat_axpy(Real, View<const Real,1>, View<Real,1>) {}
inline void spmat_scal(Real, View<Real,1>) {}
inline void spmat_copy_scaled(Real, View<const Real,1>, View<Real,1>) {}
inline void spmat_xpby(View<const Real,1>, Real, View<Real,1>) {}
inline double spmat_wdot(View<const Real,1>, View<const Real,1>, View<const Real,1>) { return 0.0; }

#endif // USE_GPU

} // namespace kernels
} // namespace WaveSem3D

#endif // _WAVESEM_GPU_SPMAT_BLAS_H
