// Metal counterpart of kernels/gpu/spmat_blas.cu (gpu-portability plan 4.10).
// These are the BLAS-1 helpers of the Krylov operators (SpMatOpBase, refused on
// Metal), which scale in double: MSL has no double, so they are not ported and
// their launchers abort. The one exception is spmat_axpy_gpu<float,float>, which
// the acoustic adjoint kernel uses to integrate psi (AcousticKernel::observe_step):
// it runs axpy_f32_kernel, a Metal-only kernel without a CUDA twin. The CUDA
// axpy_kernel forms (double)y + a (double)x and rounds once to float; here `a`
// arrives as a float pair a_hi + a_lo (a_hi = (float)a, a_lo = (float)(a - a_hi))
// and y + a x is formed with two explicit fused multiply-adds. Against the exact
// y + a x, the error is at most 1.5 float ulps of max(|y|, |a x|) (CUDA: 1.0;
// measured on random data with cancellation). The explicit fmas leave the Metal
// compiler nothing to contract, which an error-free (TwoSum) form would not
// survive.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// params of axpy_f32_kernel, in launcher order: a_hi, a_lo, n
struct axpy_f32_params {
    float a_hi, a_lo;
    int n;
};

/** @brief y += (a_hi + a_lo) x, grid-stride over n */
[[kernel]] void axpy_f32_kernel(
    device const float *x [[buffer(0)]],
    device float       *y [[buffer(1)]],
    constant axpy_f32_params &p [[buffer(2)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]],
    uint gridDim_x   [[threadgroups_per_grid]])
{
    for(int i = blockIdx_x * blockDim_x + threadIdx_x; i < p.n; i += blockDim_x * gridDim_x) {
        const float xi = x[i];
        y[i] = fma(p.a_hi, xi, fma(p.a_lo, xi, y[i]));
    }
}

#else // the launchers

#include <cstdint>
#include <type_traits>

#include "kernels/metal/common.h"
#include "kernels/spmat_blas.hpp"

namespace WaveSem3D
{
namespace kernels
{

// launch_config() of gpu/spmat_blas.cu: 256 threads, at most 65535 blocks
constexpr int AXPY_MAX_BLOCKS = 65535;

template<typename Tx, typename Ty>
void spmat_axpy_gpu(double a, View<const Tx,1> x, View<Ty,1> y)
{
    if constexpr (std::is_same_v<Tx, float> && std::is_same_v<Ty, float>) {
        const int64_t n = x.extent(0);
        if(n == 0) return;
        if(n > INT32_MAX) mpi::abort("spmat_axpy_gpu: more than 2^31-1 entries on the Metal backend");
        const int threads = 256;
        int64_t nb = (n + threads - 1) / threads;
        if(nb > AXPY_MAX_BLOCKS) nb = AXPY_MAX_BLOCKS;   // the grid-stride loop does the rest
        const float a_hi = static_cast<float>(a);
        const float a_lo = static_cast<float>(a - static_cast<double>(a_hi));
        gpu::metal::launch("axpy_f32_kernel", static_cast<int>(nb), threads, 0)(
            x.data_handle(), y.data_handle(), a_hi, a_lo, static_cast<int>(n));
    }
    else {
        mpi::abort("spmat_axpy_gpu: only float -> float is available on the Metal backend (fp64)");
    }
}

void spmat_hadamard_gpu(View<const Real,1> x, View<const Real,1> w, View<Real,1> y)
{ mpi::abort("spmat_hadamard_gpu: not available on the Metal backend (fp64)"); }

void spmat_scal_gpu(Real a, View<Real,1> x)
{ mpi::abort("spmat_scal_gpu: not available on the Metal backend (fp64)"); }

template<typename Tx, typename Ty>
void spmat_copy_scaled_gpu(double a, View<const Tx,1> x, View<Ty,1> y)
{ mpi::abort("spmat_copy_scaled_gpu: not available on the Metal backend (fp64)"); }

void spmat_xpby_gpu(View<const Real,1> x, Real b, View<Real,1> y)
{ mpi::abort("spmat_xpby_gpu: not available on the Metal backend (fp64)"); }

void spmat_gather_gpu(View<const Real,1> x, View<const int,1> nodes, View<Real,1> y)
{ mpi::abort("spmat_gather_gpu: not available on the Metal backend (fp64)"); }

void spmat_shift_nodes_gpu(View<const int,1> nodes, double a, double b, View<Real,1> x)
{ mpi::abort("spmat_shift_nodes_gpu: not available on the Metal backend (fp64)"); }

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
