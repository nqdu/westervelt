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

/**
 * @brief the two Newmark history combinations of heat.pdf (30) (host/OpenMP)
 *
 * The DISPLACEMENT form of implicit Newmark solves for u_{n+1} rather than
 * a_{n+1} (see NewmarkTimeImplicit), and its effective load is built from two
 * fixed combinations of the state at t_n:
 *
 *   hat = a0*u + a2*v + a3*a      (multiplies the mass, acceleration level)
 *   bar = a1*u + a4*v + a5*a      (multiplies the damping-like coupling terms,
 *                                  velocity level)
 *
 * Both are formed in one pass because every caller needs both and they read the
 * same three arrays.
 *
 * @param a0..a5 integration constants of heat.pdf (27)
 * @param u,v,a  state at t_n, shape(n), read only
 * @param hat    OVERWRITTEN, shape(n)
 * @param bar    OVERWRITTEN, shape(n)
 */
void newmark_implicit_history(
    Real a0, Real a1, Real a2, Real a3, Real a4, Real a5,
    View<const Real,1> u, View<const Real,1> v, View<const Real,1> a,
    View<Real,1> hat, View<Real,1> bar, bool gpu_mode = false
);

/**
 * @brief displacement-form implicit Newmark update, heat.pdf (26) (host/OpenMP)
 *
 * Given the solved u_{n+1}, recover the new acceleration and velocity and then
 * install the new displacement:
 *   a_{n+1} = a0*(u_new - u) - a2*v - a3*a
 *   v_{n+1} = a1*(u_new - u) - a4*v - a5*a
 *   u_{n+1} = u_new
 * Both rates are computed from the OLD v,a before either is overwritten.
 *
 * @param a0..a5 integration constants of heat.pdf (27)
 * @param u_new  the solved u_{n+1}, shape(n), read only
 * @param u,v,a  state at t_n, shape(n), advanced in place to t_{n+1}
 */
void newmark_implicit_advance(
    Real a0, Real a1, Real a2, Real a3, Real a4, Real a5,
    View<const Real,1> u_new,
    View<Real,1> u, View<Real,1> v, View<Real,1> a, bool gpu_mode = false
);

/**
 * @brief Crank-Nicolson rate update, heat.pdf (28) (host/OpenMP)
 *
 *   ydot_{n+1} = b0*(y_new - y_n) - ydot_n
 *   y_{n+1}    = y_new
 * The rate is computed from the old y before y is overwritten.
 *
 * @param b0    2/dt, the Crank-Nicolson constant of heat.pdf (28)
 * @param y_new the solved y_{n+1}, shape(n), read only
 * @param y     state, shape(n), advanced in place
 * @param ydot  rate, shape(n), advanced in place
 */
void crank_nicolson_advance(
    Real b0, View<const Real,1> y_new,
    View<Real,1> y, View<Real,1> ydot, bool gpu_mode = false
);

} // namespace kernels

} // namespace WaveSem3D

#endif // _WAVESEM_KERNELS_TIMESCHEME_H
