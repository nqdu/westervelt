#include "kernels/timescheme.hpp"

namespace WaveSem3D
{

namespace kernels {

/**
 * @brief device (GPU) counterpart of newmark_update(); see it for semantics
 *
 * When compiled without USE_GPU this is a no-op host stub, so callers can invoke
 * it unconditionally; the real device kernel is provided by the .cu build.
 */
void newmark_update_gpu(
    int istage,
    Real dt,
    View<Real,1> u,
    View<Real,1> v,
    View<Real,1> a
)
#ifndef USE_GPU
{}
#else
;
#endif


/// @brief device counterpart of newmark_implicit_predict(); no-op stub without USE_GPU
void newmark_implicit_predict_gpu(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a
)
#ifndef USE_GPU
{}
#else
;
#endif

/// @brief device counterpart of newmark_implicit_correct(); no-op stub without USE_GPU
void newmark_implicit_correct_gpu(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a
)
#ifndef USE_GPU
{}
#else
;
#endif

/**
 * @brief device (GPU) counterpart of RK_update(); see it for semantics
 *
 * When compiled without USE_GPU this is a no-op host stub, so callers can invoke
 * it unconditionally; the real device kernel is provided by the .cu build.
 */
void RK_update_gpu(
    int iphase,
    Real dt,
    View<Real,1> y,
    View<Real,1> y_rk,
    View<Real,1> dy,
    Real alpha,
    Real beta
)
#ifndef USE_GPU
{}
#else
;
#endif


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
void newmark_update(
    int istage,
    Real dt,
    View<Real,1> u,
    View<Real,1> v,
    View<Real,1> a,bool gpu_mode
)
{
    if(gpu_mode) {
        newmark_update_gpu(istage, dt, u, v, a);
        return;
    }
    Real dtover2 = dt * (Real)0.5;
    size_t n = u.size();
    if(istage == 0) {
        Real *__restrict a_ptr = a.data_handle();
        Real *__restrict v_ptr = v.data_handle();
        Real *__restrict u_ptr = u.data_handle();
        for(size_t i = 0; i < n; i++){
            v_ptr[i] += dtover2 * a_ptr[i];
            u_ptr[i] += dt * v_ptr[i];
            a_ptr[i] = (Real)0.0; // reset acceleration for the next stage
        }
    }
    else {
        const Real *__restrict a_ptr = a.data_handle();
        Real *__restrict v_ptr = v.data_handle();
        for(size_t i = 0; i < n; i++){
            v_ptr[i] += dtover2 * a_ptr[i];
        }
    }
}

/**
 * @brief apply one low-storage Runge-Kutta (LDDRK) update line, selected by phase (host/OpenMP)
 *
 * Implements one line of the 2N-storage update:
 *   iphase == 1:  y_rk = alpha * y_rk + dt * dy   (residual update)
 *   otherwise:    y    = y + beta * y_rk           (solution update)
 * A full RK stage calls this once with iphase=1 (after dy has been recomputed
 * at the intermediate stage time) and once with iphase=2.
 *
 * @param iphase 1 to update y_rk from dy, otherwise update y from y_rk
 * @param dt time step (may be negative for backward/adjoint time stepping)
 * @param y RK solution vector, shape(n), updated in place when iphase != 1
 * @param y_rk RK residual/work vector, shape(n), updated in place when iphase == 1
 * @param dy right-hand-side (time derivative) evaluated at the current stage, shape(n)
 * @param alpha stage coefficient alpha[istage]
 * @param beta stage coefficient beta[istage]
 */
void RK_update(
    int iphase,
    Real dt,
    View<Real,1> y,
    View<Real,1> y_rk,
    View<Real,1> dy,
    Real alpha,
    Real beta,bool gpu_mode
)
{
    if(gpu_mode) {
        RK_update_gpu(iphase, dt, y, y_rk, dy, alpha, beta);
        return;
    }

    size_t n = y.size();
    if(iphase == 1) {
        for(size_t i = 0; i < n; i++){
            y_rk(i) = alpha * y_rk(i) + dt * dy(i);
        }
    }
    else {
        for(size_t i = 0; i < n; i++){
            y(i) += beta * y_rk(i);
        }
    }
}

/// @brief implicit Newmark predictor (host/OpenMP); see header for semantics
void newmark_implicit_predict(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a,bool gpu_mode
)
{
    if(gpu_mode) {
        newmark_implicit_predict_gpu(dt, beta, gamma, u, v, a);
        return;
    }

    const size_t n = u.size();
    const Real cu = dt * dt * ((Real)0.5 - beta); // a-coefficient in u predictor
    const Real cv = dt * ((Real)1.0 - gamma);     // a-coefficient in v predictor
    for(size_t i = 0; i < n; i++){
        u(i) += dt * v(i) + cu * a(i); // uses old v(i)
        v(i) += cv * a(i);
    }
}

/// @brief implicit Newmark corrector (host/OpenMP); see header for semantics
void newmark_implicit_correct(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a,bool gpu_mode
)
{
    if(gpu_mode) {
        newmark_implicit_correct_gpu(dt, beta, gamma, u, v, a);
        return;
    }

    const size_t n = u.size();
    const Real cu = beta * dt * dt;
    const Real cv = gamma * dt;
    for(size_t i = 0; i < n; i++){
        u(i) += cu * a(i);
        v(i) += cv * a(i);
    }
}

} // namespace kernels
    
} // namespace WaveSem3D
