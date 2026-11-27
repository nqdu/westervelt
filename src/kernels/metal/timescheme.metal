// Metal counterpart of kernels/gpu/timescheme.cu (gpu-portability plan 4.10):
// the MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal
// launchers (C++ compiler, -x c++), line for line with the CUDA ones.
// Ported: the explicit schemes (Newmark, LDDRK). The implicit ones
// (newmark_implicit_*, crank_nicolson_advance) run only in TASI and the heat
// solver, which refuse gpu_mode on Metal at init: their launchers abort.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// params of newmark_update_kernel_0: dt, dtover2, n
struct newmark_update_0_params {
    float dt, dtover2;
    int n;
};

/// Newmark predictor half-step: v += dtover2*a; u += dt*v
[[kernel]] void newmark_update_kernel_0(
    device float       *u [[buffer(0)]],
    device float       *v [[buffer(1)]],
    device const float *a [[buffer(2)]],
    constant newmark_update_0_params &p [[buffer(3)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if(i < p.n) {
        v[i] += p.dtover2 * a[i];
        u[i] += p.dt * v[i];
    }
}

/// params of newmark_update_kernel_1: dtover2, n
struct newmark_update_1_params {
    float dtover2;
    int n;
};

/// Newmark corrector half-step: v += dtover2*a
[[kernel]] void newmark_update_kernel_1(
    device float       *v [[buffer(0)]],
    device const float *a [[buffer(1)]],
    constant newmark_update_1_params &p [[buffer(2)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if(i < p.n) {
        v[i] += p.dtover2 * a[i];
    }
}

/// params of RK_update_kernel_1: dt, alpha, n
struct RK_update_1_params {
    float dt, alpha;
    int n;
};

/// LDDRK residual update: y_rk = alpha*y_rk + dt*y_rhs
[[kernel]] void RK_update_kernel_1(
    device float *y_rk  [[buffer(0)]],
    device float *y_rhs [[buffer(1)]],
    constant RK_update_1_params &p [[buffer(2)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if(i < p.n) {
        y_rk[i] = p.alpha * y_rk[i] + p.dt * y_rhs[i];
    }
}

/// params of RK_update_kernel_2: dt, beta, n
struct RK_update_2_params {
    float dt, beta;
    int n;
};

/// LDDRK solution update: y += beta*y_rk
[[kernel]] void RK_update_kernel_2(
    device float *y    [[buffer(0)]],
    device float *y_rk [[buffer(1)]],
    constant RK_update_2_params &p [[buffer(2)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if(i < p.n) {
        y[i] += p.beta * y_rk[i];
    }
}

#else // the launchers

#include "kernels/metal/common.h"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/** @brief one Newmark-beta half-step (see gpu/timescheme.cu) */
void newmark_update_gpu(
    int istage,
    Real dt,
    View<Real,1> u,
    View<Real,1> v,
    View<const Real,1> a
)
{
    int n = static_cast<int>(u.size());

    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;

    // no work: no launch
    if (numBlocks <= 0) return;

    Real dtover2 = dt * (Real)0.5;
    if(istage == 0) {
        gpu::metal::launch("newmark_update_kernel_0", numBlocks, blockSize, 0)(
            dt, dtover2, u.data_handle(), v.data_handle(), a.data_handle(), n);
    }
    else {
        gpu::metal::launch("newmark_update_kernel_1", numBlocks, blockSize, 0)(
            dtover2, v.data_handle(), a.data_handle(), n);
    }
}

// implicit schemes: TASI / heat only, refused on Metal at init
void newmark_implicit_predict_gpu(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a
)
{ mpi::abort("newmark_implicit_predict_gpu: not available on the Metal backend"); }

void newmark_implicit_correct_gpu(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a
)
{ mpi::abort("newmark_implicit_correct_gpu: not available on the Metal backend"); }

void newmark_implicit_history_gpu(
    Real a0, Real a1, Real a2, Real a3, Real a4, Real a5,
    View<const Real,1> u, View<const Real,1> v, View<const Real,1> a,
    View<Real,1> hat, View<Real,1> bar
)
{ mpi::abort("newmark_implicit_history_gpu: not available on the Metal backend"); }

void newmark_implicit_advance_gpu(
    Real a0, Real a1, Real a2, Real a3, Real a4, Real a5,
    View<const Real,1> u_new,
    View<Real,1> u, View<Real,1> v, View<Real,1> a
)
{ mpi::abort("newmark_implicit_advance_gpu: not available on the Metal backend"); }

void crank_nicolson_advance_gpu(
    Real b0, View<const Real,1> y_new,
    View<Real,1> y, View<Real,1> ydot
)
{ mpi::abort("crank_nicolson_advance_gpu: not available on the Metal backend"); }

/** @brief one low-storage Runge-Kutta (LDDRK) update line (see gpu/timescheme.cu) */
void RK_update_gpu(
    int iphase,
    Real dt,
    View<Real,1> y,
    View<Real,1> y_rk,
    View<Real,1> y_rhs,
    Real alpha,
    Real beta
)
{
    int n = static_cast<int>(y.size());

    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;

    // no work: no launch
    if (numBlocks <= 0) return;

    if(iphase == 1) {
        gpu::metal::launch("RK_update_kernel_1", numBlocks, blockSize, 0)(
            dt, y_rk.data_handle(), y_rhs.data_handle(), alpha, n);
    }
    else {
        gpu::metal::launch("RK_update_kernel_2", numBlocks, blockSize, 0)(
            dt, y.data_handle(), y_rk.data_handle(), beta, n);
    }
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
