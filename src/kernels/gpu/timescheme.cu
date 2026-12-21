#include "numerical.hpp"
#include "tensor.hpp"
#include "share/gpu/gpu.hpp"
#include "share/gpu/utils.cuh"

namespace WaveSem3D
{

namespace kernels {

namespace {

/** @brief Newmark predictor half-step: v += dtover2*a; u += dt*v */
__global__ void newmark_update_kernel_0(
    Real dt,Real dtover2,
    Real *__restrict u, 
    Real *__restrict v, 
    const Real *__restrict a,
    int n
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) {
        v[i] += dtover2 * a[i];
        u[i] += dt * v[i];
    }
}

/** @brief Newmark corrector half-step: v += dtover2*a */
__global__ void newmark_update_kernel_1(
    Real dtover2,
    Real *__restrict v, 
    const Real *__restrict a,
    int n
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) {
        v[i] += dtover2 * a[i];
    }
}

/** @brief implicit-Newmark predictor: u += dt*v + cu*a (using old v), then v += cv*a */
__global__ void newmark_implicit_predict_kernel(
    Real dt, Real cu, Real cv,
    Real *__restrict u, Real *__restrict v, const Real *__restrict a, int n
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) {
        Real a_i = a[i];
        u[i] += dt * v[i] + cu * a_i; // uses old v[i]
        v[i] += cv * a_i;
    }
}

/** @brief implicit-Newmark corrector: u += cu*a; v += cv*a, using the re-solved acceleration */
__global__ void newmark_implicit_correct_kernel(
    Real cu, Real cv,
    Real *__restrict u, Real *__restrict v, const Real *__restrict a, int n
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) {
        Real a_i = a[i];
        u[i] += cu * a_i;
        v[i] += cv * a_i;
    }
}

/** @brief LDDRK residual update: y_rk = alpha*y_rk + dt*y_rhs */
__global__ void RK_update_kernel_1(
    Real dt,
    Real *__restrict y_rk,
    Real *__restrict y_rhs,
    Real alpha,
    int n
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) {
        y_rk[i] = alpha * y_rk[i] + dt * y_rhs[i];
    }
}

/** @brief LDDRK solution update: y += beta*y_rk */
__global__ void RK_update_kernel_2(
    Real dt,
    Real *__restrict y,
    Real *__restrict y_rk,
    Real beta,
    int n
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) {
        y[i] += beta * y_rk[i];
    }
}

} // namespace <anonymous>

/**
 * @brief apply one Newmark-beta half-step to velocity/displacement (host/OpenMP)
 *
 * Stage 0 (predictor): v += dt/2 * a; u += dt * v; then a is reset to 0 so the
 * force calculation for the next stage can accumulate into a clean array.
 * Stage 1 (corrector): v += dt/2 * a, using the acceleration recomputed from
 * the updated displacement.
 *
 * @param istage 0 for the predictor half-step, 1 for the corrector half-step
 * @param dt time step (may be negative for backward/adjoint time stepping)
 * @param u displacement, shape(n), updated in place at stage 0
 * @param v velocity, shape(n), updated in place at both stages
 * @param a acceleration, shape(n); read at both stages, zeroed at stage 0
 */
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

    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (numBlocks <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    Real dtover2 = dt * (Real)0.5;
    if(istage == 0) {
        newmark_update_kernel_0<<<numBlocks, blockSize, 0, stream>>>(
            dt, dtover2, u.data_handle(), v.data_handle(), a.data_handle(), n);
    }
    else {
        newmark_update_kernel_1<<<numBlocks, blockSize, 0, stream>>>(
            dtover2, v.data_handle(), a.data_handle(), n);
    }
}

/// @brief implicit Newmark predictor (device); see kernels/timescheme.hpp for semantics
void newmark_implicit_predict_gpu(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a
)
{
    int n = static_cast<int>(u.size());
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;

    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (numBlocks <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    const Real cu = dt * dt * ((Real)0.5 - beta);
    const Real cv = dt * ((Real)1.0 - gamma);

    newmark_implicit_predict_kernel<<<numBlocks, blockSize, 0, stream>>>(
        dt, cu, cv, u.data_handle(), v.data_handle(), a.data_handle(), n);
}

/// @brief implicit Newmark corrector (device); see kernels/timescheme.hpp for semantics
void newmark_implicit_correct_gpu(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a
)
{
    int n = static_cast<int>(u.size());
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;

    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (numBlocks <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    const Real cu = beta * dt * dt;
    const Real cv = gamma * dt;

    newmark_implicit_correct_kernel<<<numBlocks, blockSize, 0, stream>>>(
        cu, cv, u.data_handle(), v.data_handle(), a.data_handle(), n);
}

/**
 * @brief apply one low-storage Runge-Kutta (LDDRK) update line, selected by phase (host/OpenMP)
 *
 * Implements one line of the 2N-storage update:
 *   iphase == 1:  y_rk = alpha * y_rk + dt * y_rhs   (residual update)
 *   otherwise:    y    = y + beta * y_rk           (solution update)
 * A full RK stage calls this once with iphase=1 (after y_rhs has been recomputed
 * at the intermediate stage time) and once with iphase=2.
 *
 * @param iphase 1 to update y_rk from y_rhs, otherwise update y from y_rk
 * @param dt time step (may be negative for backward/adjoint time stepping)
 * @param y RK solution vector, shape(n), updated in place when iphase != 1
 * @param y_rk RK residual/work vector, shape(n), updated in place when iphase == 1
 * @param y_rhs right-hand-side (time derivative) evaluated at the current stage, shape(n)
 * @param alpha stage coefficient alpha[istage]
 * @param beta stage coefficient beta[istage]
 */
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

    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (numBlocks <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    if(iphase == 1) {
        RK_update_kernel_1<<<numBlocks, blockSize, 0, stream>>>(
            dt, y_rk.data_handle(), y_rhs.data_handle(), alpha, n);
    }
    else {
        RK_update_kernel_2<<<numBlocks, blockSize, 0, stream>>>(
            dt, y.data_handle(), y_rk.data_handle(), beta, n);
    }
}

} // namespace kernels

} // namespace WaveSem3D