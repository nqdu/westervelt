#ifndef _WAVESEM_KERNELS_TIMESCHEME_H
#define _WAVESEM_KERNELS_TIMESCHEME_H

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{

namespace kernels {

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
    View<const Real,1> a,bool gpu_mode = false
);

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
    Real beta,bool gpu_mode = false
);

/**
 * @brief implicit Newmark predictor (host/OpenMP): u,v <- predicted state
 *
 * Given the current state (u_n, v_n, a_n) this overwrites u and v with the
 * Newmark predictors, leaving a unchanged (still a_n, used as the CG/GMRES
 * initial guess and consumed here before the solve):
 *   u <- u + dt*v + dt^2*(1/2 - beta)*a
 *   v <- v + dt*(1 - gamma)*a
 * u is updated first so it reads the old v.
 *
 * @param dt    time step (may be negative for backward/adjoint stepping)
 * @param beta  Newmark beta parameter
 * @param gamma Newmark gamma parameter
 * @param u displacement, shape(n), overwritten with the predictor
 * @param v velocity, shape(n), overwritten with the predictor
 * @param a acceleration a_n, shape(n), read only
 */
void newmark_implicit_predict(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a,bool gpu_mode = false
);

/**
 * @brief implicit Newmark corrector (host/OpenMP): apply the solved a_{n+1}
 *
 * With a now holding the solved acceleration a_{n+1} and u,v holding the
 * predictors, this applies the corrector step:
 *   u <- u + beta*dt^2 * a
 *   v <- v + gamma*dt  * a
 *
 * @param dt    time step
 * @param beta  Newmark beta parameter
 * @param gamma Newmark gamma parameter
 * @param u predictor displacement, shape(n), updated in place
 * @param v predictor velocity, shape(n), updated in place
 * @param a solved acceleration a_{n+1}, shape(n), read only
 */
void newmark_implicit_correct(
    Real dt, Real beta, Real gamma,
    View<Real,1> u, View<Real,1> v, View<const Real,1> a,bool gpu_mode = false
);

} // namespace kernels

} // namespace WaveSem3D

#endif // _WAVESEM_KERNELS_TIMESCHEME_H
