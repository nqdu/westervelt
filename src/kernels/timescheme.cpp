#include "kernels/timescheme.hpp"

namespace WaveSem3D
{

namespace kernels {

// Device counterparts of the routines below; the real kernels live in gpu/timescheme.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.

/**
 * @brief device (GPU) counterpart of newmark_update(); see it for semantics
 *
 * When compiled without WSEM_USE_GPU this is a no-op host stub, so callers can invoke
 * it unconditionally; the real device kernel is provided by the .cu build.
 */
void newmark_update_gpu(
    int istage,
    Real dt,
    View<Real,1> u,
    View<Real,1> v,
    View<const Real,1> a
)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif


/// @brief device counterpart of newmark_implicit_predict(); no-op stub without WSEM_USE_GPU
void newmark_implicit_predict_gpu(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a
)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/// @brief device counterpart of newmark_implicit_correct(); no-op stub without WSEM_USE_GPU
void newmark_implicit_correct_gpu(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a
)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/// @brief device counterpart of newmark_implicit_history(); no-op stub without WSEM_USE_GPU
void newmark_implicit_history_gpu(
    Real a0, Real a1, Real a2, Real a3, Real a4, Real a5,
    View<const Real,1> u, View<const Real,1> v, View<const Real,1> a,
    View<Real,1> hat, View<Real,1> bar
)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/// @brief device counterpart of newmark_implicit_advance(); no-op stub without WSEM_USE_GPU
void newmark_implicit_advance_gpu(
    Real a0, Real a1, Real a2, Real a3, Real a4, Real a5,
    View<const Real,1> u_new,
    View<Real,1> u, View<Real,1> v, View<Real,1> a
)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/// @brief device counterpart of crank_nicolson_advance(); no-op stub without WSEM_USE_GPU
void crank_nicolson_advance_gpu(
    Real b0, View<const Real,1> y_new,
    View<Real,1> y, View<Real,1> ydot
)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/**
 * @brief device (GPU) counterpart of RK_update(); see it for semantics
 *
 * When compiled without WSEM_USE_GPU this is a no-op host stub, so callers can invoke
 * it unconditionally; the real device kernel is provided by the .cu build.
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
#ifndef WSEM_USE_GPU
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
    View<const Real,1> a,bool gpu_mode
)
{
    if(gpu_mode) {
        newmark_update_gpu(istage, dt, u, v, a);
        return;
    }
    Real dtover2 = dt * (Real)0.5;
    size_t n = u.size();
    if(istage == 0) {
        const Real *__restrict a_ptr = a.data_handle();
        Real *__restrict v_ptr = v.data_handle();
        Real *__restrict u_ptr = u.data_handle();
        for(size_t i = 0; i < n; i++){
            v_ptr[i] += dtover2 * a_ptr[i];
            u_ptr[i] += dt * v_ptr[i];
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
void RK_update(
    int iphase,
    Real dt,
    View<Real,1> y,
    View<Real,1> y_rk,
    View<Real,1> y_rhs,
    Real alpha,
    Real beta,bool gpu_mode
)
{
    if(gpu_mode) {
        RK_update_gpu(iphase, dt, y, y_rk, y_rhs, alpha, beta);
        return;
    }

    size_t n = y.size();
    if(iphase == 1) {
        for(size_t i = 0; i < n; i++){
            y_rk(i) = alpha * y_rk(i) + dt * y_rhs(i);
        }
    }
    else {
        for(size_t i = 0; i < n; i++){
            y(i) += beta * y_rk(i);
        }
    }
}

/**
 * @brief implicit Newmark predictor: extrapolate u and v from the OLD acceleration.
 *
 * First half of an implicit Newmark-beta step (NewmarkTimeImplicit, for the upcoming
 * heat/implicit solvers -- not used by the explicit wave solvers). Produces the
 * predictors u~ = u + dt v + dt^2(1/2 - beta) a and v~ = v + dt(1 - gamma) a, which
 * the caller uses to assemble the effective load before solving for a_{n+1}.
 *
 * @param dt       time step; may be negative for backward/adjoint stepping
 * @param beta     Newmark beta (1/4 = average acceleration, unconditionally stable)
 * @param gamma    Newmark gamma (1/2 for second-order accuracy, no numerical damping)
 * @param u        displacement, shape(n); updated in place with the OLD v, so the two
 *                 predictor lines must stay in this order
 * @param v        velocity, shape(n); updated in place
 * @param a        acceleration at the START of the step, shape(n); read only
 * @param gpu_mode run on the device; all Views must then be device memory
 */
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

/**
 * @brief implicit Newmark corrector: fold the NEW acceleration into u and v.
 *
 * Second half of the implicit Newmark step, applied once the linear solve has produced
 * a_{n+1}: u += beta dt^2 a, v += gamma dt a.
 *
 * @param dt       time step; must be the same one the predictor used
 * @param beta     Newmark beta, matching the predictor
 * @param gamma    Newmark gamma, matching the predictor
 * @param u        displacement, shape(n); updated in place
 * @param v        velocity, shape(n); updated in place
 * @param a        the NEWLY solved acceleration a_{n+1}, shape(n); read only
 * @param gpu_mode run on the device; all Views must then be device memory
 */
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

/**
 * @brief the two Newmark history combinations of heat.pdf (30); see the header
 *
 * @param gpu_mode run on the device; all Views must then be device memory
 */
void newmark_implicit_history(
    Real a0, Real a1, Real a2, Real a3, Real a4, Real a5,
    View<const Real,1> u, View<const Real,1> v, View<const Real,1> a,
    View<Real,1> hat, View<Real,1> bar, bool gpu_mode
)
{
    if(gpu_mode) {
        newmark_implicit_history_gpu(a0, a1, a2, a3, a4, a5, u, v, a, hat, bar);
        return;
    }

    const size_t n = u.size();
    for(size_t i = 0; i < n; i++){
        const Real ui = u(i), vi = v(i), ai = a(i);
        hat(i) = a0 * ui + a2 * vi + a3 * ai;
        bar(i) = a1 * ui + a4 * vi + a5 * ai;
    }
}

/**
 * @brief displacement-form implicit Newmark update, heat.pdf (26); see the header
 *
 * @param gpu_mode run on the device; all Views must then be device memory
 */
void newmark_implicit_advance(
    Real a0, Real a1, Real a2, Real a3, Real a4, Real a5,
    View<const Real,1> u_new,
    View<Real,1> u, View<Real,1> v, View<Real,1> a, bool gpu_mode
)
{
    if(gpu_mode) {
        newmark_implicit_advance_gpu(a0, a1, a2, a3, a4, a5, u_new, u, v, a);
        return;
    }

    const size_t n = u.size();
    for(size_t i = 0; i < n; i++){
        // both rates read the OLD v and a, so neither may be written first
        const Real du = u_new(i) - u(i);
        const Real vi = v(i), ai = a(i);
        u(i) = u_new(i);
        a(i) = a0 * du - a2 * vi - a3 * ai;
        v(i) = a1 * du - a4 * vi - a5 * ai;
    }
}

/**
 * @brief Crank-Nicolson rate update, heat.pdf (28); see the header
 *
 * @param gpu_mode run on the device; all Views must then be device memory
 */
void crank_nicolson_advance(
    Real b0, View<const Real,1> y_new,
    View<Real,1> y, View<Real,1> ydot, bool gpu_mode
)
{
    if(gpu_mode) {
        crank_nicolson_advance_gpu(b0, y_new, y, ydot);
        return;
    }

    const size_t n = y.size();
    for(size_t i = 0; i < n; i++){
        const Real yn = y_new(i);
        ydot(i) = b0 * (yn - y(i)) - ydot(i);
        y(i) = yn;
    }
}

} // namespace kernels
    
} // namespace WaveSem3D
