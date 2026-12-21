#ifndef _WSEM_TIME_SCHEME_H
#define _WSEM_TIME_SCHEME_H

#include "numerical.hpp"
#include "MemoryPool.hpp"
#include "solver/spmat/spmat.hpp"
#include <vector>

namespace WaveSem3D
{

struct  NewmarkTimeScheme {
    size_t n; // size of vectors for u,v,a
    View<Real,1> u,v,a; // displacement, velocity, acceleration, shape(n)

    void update(int istage, Real dt);

    NewmarkTimeScheme() = default;

    NewmarkTimeScheme(size_t n_);

    void init(size_t n_);

protected:
    MemoryPool pool_; // host/device/pinned bundle
};

// Implicit Newmark-beta scheme, for a state this object owns or for the caller's.
//
// OWNED STATE -- update(). Each step solves
//   A a_{n+1} = rhs ,   A = M + beta*dt^2*K  (+ gamma*dt*C if damped)
// for the new acceleration via the Krylov solvers on SpMatOpBase, then applies
// the predictor/corrector to u and v, all on this object's own u/v/a.
//
// CALLER'S STATE -- set_params(), predict(), correct(). The caller solves for its
// acceleration itself, between the two calls. No storage is used, so one instance
// can drive several state vectors, which is how TASISolver advances the solid and
// the acoustic potential, solved for together, from a single scheme object.
//
// Either way the caller (the physics solver) owns the operator A and assembles
// the load, since those depend on M/K/f.
struct NewmarkTimeImplicit {
    size_t n = 0;             // size of vectors for u,v,a (owned state only)
    View<Real,1> u,v,a;       // displacement, velocity, acceleration, shape(n)
    Real beta = 0, gamma = 0; // Newmark parameters

    // set by set_params(), for the caller's state only: the step, q = beta*dt^2 of
    // heat.pdf (41) and a0 = 1/q, which turns the correction
    // u_{n+1} - u* = q a_{n+1} into the acceleration
    Real dt = 0, q = 0, a0 = 0;

    /**
     * @brief set beta, gamma and the step; allocates nothing
     *
     * beta = 1/4, gamma = 1/2 (average acceleration) is unconditionally stable
     * for linear dynamics, which is the usual reason to be here.
     */
    void set_params(Real beta_, Real gamma_, Real dt_);

    /**
     * @brief the displacement increment of the predictor, (40):
     *        du = dt*v + dt^2*(1/2 - beta)*a, from the rates at t_n
     *
     * For a caller that needs u* - u_n: subtracting the two would lose digits.
     */
    void increment(View<const Real,1> v_in, View<const Real,1> a_in,
                   View<Real,1> du) const;

    /** @brief overwrite a caller-owned u, v with their predictors (40), from a_n */
    void predict(View<Real,1> u_io, View<Real,1> v_io, View<const Real,1> a_in) const;

    /** @brief add the new acceleration to the predictors, (41) and (45) */
    void correct(View<Real,1> u_io, View<Real,1> v_io, View<const Real,1> a_new) const;

    /**
     * @brief advance one implicit Newmark step, solving for a_{n+1} with spmat.
     *
     * Prefers CG when A.is_symmetric() (the SPD, undamped case) and falls back
     * to restarted GMRES otherwise. The current a is used as the initial guess.
     *
     * @param A       effective operator, A = M + beta*dt^2*K (must match rhs)
     * @param rhs     effective load for a_{n+1}, shape(n), assembled by the caller
     * @param dt      time step (may be negative for backward/adjoint stepping)
     * @param rtol    relative residual tolerance for the linear solve
     * @param maxiter maximum linear-solver iterations
     * @return number of linear-solver iterations performed
     */
    int update(SpMatOpBase &A, View<const Real,1> rhs, Real dt,
               Real rtol = 1e-8, int maxiter = 1000);

    NewmarkTimeImplicit() = default;

    NewmarkTimeImplicit(size_t n_, Real beta_, Real gamma_);

    void init(size_t n_, Real beta_, Real gamma_);

protected:
    MemoryPool pool_; // host/device/pinned bundle
};

// Crank-Nicolson (trapezoidal) scheme for a first-order (parabolic) system such
// as the heat equation  M du/dt = -K u + f.  One step solves the effective
// linear system
//   A y_{n+1} = rhs ,   A = M + (dt/2) K
// for the new state via the Krylov solvers on SpMatOpBase, warm-started from the
// current y (= y_n). The caller (the physics solver, e.g. the heat solver) owns
// the operator A and assembles
//   rhs = (M - (dt/2) K) y_n + (dt/2)(f_n + f_{n+1}),
// since those depend on M/K/f.
struct CrankNicolsonScheme {
    size_t n = 0;        // size of the state vector (owned form only)
    View<Real,1> y;      // state (e.g. temperature), shape(n)

    // b0 = 2/dt, set by set_params(): what a coupled solver that owns its state
    // multiplies its capacity matrix by, A = b0*C + K
    Real b0 = 0;

    /** @brief set the derived constant b0 = 2/dt; allocates nothing */
    void set_params(Real dt);

    /**
     * @brief advance one Crank-Nicolson step, solving A y_{n+1} = rhs with spmat.
     *
     * Prefers CG when A.is_symmetric() (the SPD case, symmetric M and K) and
     * falls back to restarted GMRES otherwise. The current y (= y_n) is used as
     * the initial guess and is overwritten in place with y_{n+1}.
     *
     * @param A       effective operator, A = M + (dt/2) K (must match rhs)
     * @param rhs     effective load for y_{n+1}, shape(n), assembled by the caller
     * @param rtol    relative residual tolerance for the linear solve
     * @param maxiter maximum linear-solver iterations
     * @return number of linear-solver iterations performed
     */
    int update(SpMatOpBase &A, View<const Real,1> rhs,
               Real rtol = 1e-8, int maxiter = 1000);

    CrankNicolsonScheme() = default;

    CrankNicolsonScheme(size_t n_);

    void init(size_t n_);

protected:
    MemoryPool pool_; // host/device/pinned bundle
};

struct RKTimeScheme {
    // rk coefficients
    int nstages;
    std::vector<Real> alpha,beta,gamma; //beta/gamma/c parameters in Xie et al (2014)

    size_t n; // size of vectors for y and y_rhs
    View<Real,1> y, y_rk, y_rhs; // auxiliary variables for RK time stepping, shape

    void get_coefs();

    RKTimeScheme() = default;
    RKTimeScheme(size_t n_);
    void init(size_t n_);

    void update(int istage, int iphase,Real dt);


protected:
    MemoryPool pool_; // host/device/pinned bundle
};
    
} // namespace WaveSem3D


#endif 