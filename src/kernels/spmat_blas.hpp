#ifndef _WAVESEM_KERNELS_SPMAT_BLAS_HPP
#define _WAVESEM_KERNELS_SPMAT_BLAS_HPP

#include "numerical.hpp"
#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

// BLAS-1 helpers used by the Krylov solvers on SpMatOpBase. Each dispatches to a
// CUDA kernel (in gpu/spmat_blas.cu) when gpu_mode is true, otherwise runs a
// plain host loop.

// y += a * x
void spmat_axpy(Real a, View<const Real,1> x, View<Real,1> y, bool gpu_mode = false);

// x *= a
void spmat_scal(Real a, View<Real,1> x, bool gpu_mode = false);

// y = a * x
void spmat_copy_scaled(Real a, View<const Real,1> x, View<Real,1> y, bool gpu_mode = false);

// y = x + b * y
void spmat_xpby(View<const Real,1> x, Real b, View<Real,1> y, bool gpu_mode = false);

// weighted local dot product:  sum_i x_i * y_i * w_i  (w may be empty -> w_i = 1)
double spmat_wdot(View<const Real,1> x, View<const Real,1> y, View<const Real,1> w,
                  bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif // _WAVESEM_KERNELS_SPMAT_BLAS_HPP
