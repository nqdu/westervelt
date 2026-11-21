// Metal counterpart of kernels/gpu/spmat_blas.cu (gpu-portability plan 4.10).
// Not ported: every launcher aborts. Reason: Krylov operators only (SpMatOpBase refuses on Metal); fp64.

#if defined(__METAL_VERSION__)

// no MSL kernels

#else // the launchers

#include "kernels/metal/common.h"
#include "kernels/spmat_blas.hpp"

namespace WaveSem3D
{
namespace kernels
{

template<typename Tx, typename Ty>
void spmat_axpy_gpu(double a, View<const Tx,1> x, View<Ty,1> y)
{ mpi::abort("spmat_axpy_gpu: not available on the Metal backend (fp64)"); }

void spmat_hadamard_gpu(View<const Real,1> x, View<const Real,1> w, View<Real,1> y)
{ mpi::abort("spmat_hadamard_gpu: not available on the Metal backend (fp64)"); }

void spmat_scal_gpu(Real a, View<Real,1> x)
{ mpi::abort("spmat_scal_gpu: not available on the Metal backend (fp64)"); }

template<typename Tx, typename Ty>
void spmat_copy_scaled_gpu(double a, View<const Tx,1> x, View<Ty,1> y)
{ mpi::abort("spmat_copy_scaled_gpu: not available on the Metal backend (fp64)"); }

void spmat_xpby_gpu(View<const Real,1> x, Real b, View<Real,1> y)
{ mpi::abort("spmat_xpby_gpu: not available on the Metal backend (fp64)"); }

template<typename Tx, typename Ty>
double spmat_wdot_gpu(View<const Tx,1> x, View<const Ty,1> y, View<const Real,1> w)
{ mpi::abort("spmat_wdot_gpu: not available on the Metal backend (fp64)"); return 0; }

// explicit instantiations, as in gpu/spmat_blas.cu
template void spmat_axpy_gpu<double,double>(double, View<const double,1>, View<double,1>);
template void spmat_copy_scaled_gpu<double,double>(double, View<const double,1>, View<double,1>);
template double spmat_wdot_gpu<double,double>(View<const double,1>, View<const double,1>, View<const Real,1>);
#ifndef WSEM_USE_DOUBLE
template void spmat_axpy_gpu<float,float>(double, View<const float,1>, View<float,1>);
template void spmat_copy_scaled_gpu<float,float>(double, View<const float,1>, View<float,1>);
template double spmat_wdot_gpu<float,float>(View<const float,1>, View<const float,1>, View<const Real,1>);
template void spmat_axpy_gpu<float,double>(double, View<const float,1>, View<double,1>);
template void spmat_copy_scaled_gpu<float,double>(double, View<const float,1>, View<double,1>);
template double spmat_wdot_gpu<float,double>(View<const float,1>, View<const double,1>, View<const Real,1>);
template void spmat_axpy_gpu<double,float>(double, View<const double,1>, View<float,1>);
template void spmat_copy_scaled_gpu<double,float>(double, View<const double,1>, View<float,1>);
template double spmat_wdot_gpu<double,float>(View<const double,1>, View<const float,1>, View<const Real,1>);
#endif

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
