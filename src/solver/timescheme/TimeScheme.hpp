#ifndef _WAVESEM_TIME_SCHEME_H
#define _WAVESEM_TIME_SCHEME_H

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

// Implicit Newmark-beta scheme, in either of its two equivalent forms.
//
// ACCELERATION FORM -- update(). Each step solves
//   A a_{n+1} = rhs ,   A = M + beta*dt^2*K  (+ gamma*dt*C if damped)
// for the new acceleration via the Krylov solvers on SpMatOpBase, then applies
// the predictor/corrector to u and v, all on this object's own u/v/a.
//
// DISPLACEMENT FORM -- set_params(), history(), advance(). Each step solves
//   A u_{n+1} = F ,     A = a0*M + K
// for the new DISPLACEMENT, which is what heat.pdf (29) needs: the three fields
// of a coupled system are tied together through u, chi and theta themselves, not
// through their accelerations. This form owns no storage -- the caller's fields
// are passed in -- so one instance can drive several state vectors, which is how
// TASISolver advances the solid and the acoustic potential from a single
// scheme object.
//
// Either way the caller (the physics solver) owns the operator A and assembles
// the load, since those depend on M/K/f.
struct NewmarkTimeImplicit {
    size_t n = 0;             // size of vectors for u,v,a (acceleration form only)
    View<Real,1> u,v,a;       // displacement, velocity, acceleration, shape(n)
    Real beta = 0, gamma = 0; // Newmark parameters

    // Integration constants of heat.pdf (27), set by set_params(). Used by the
    // displacement form only; they are what the caller multiplies its mass and
    // coupling matrices by when it assembles A and the effective load.
    Real a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;

    /**
     * @brief set beta, gamma and the derived constants a0..a5 of heat.pdf (27)
     *
     * Allocates nothing: the displacement form works on the caller's arrays.
     * beta = 1/4, gamma = 1/2 (average acceleration) is unconditionally stable
     * for linear dynamics, which is the usual reason to be here.
     */
    void set_params(Real beta_, Real gamma_, Real dt);

    /**
     * @brief form the two history combinations heat.pdf (30) is built from
     *
     * hat = a0*u + a2*v + a3*a and bar = a1*u + a4*v + a5*a, for a state the
     * caller owns. Thin wrapper over kernels::newmark_implicit_history() that
     * supplies the constants, so no caller has to spell a0..a5 out again.
     */
    void history(View<const Real,1> u_in, View<const Real,1> v_in,
                 View<const Real,1> a_in,
                 View<Real,1> hat, View<Real,1> bar) const;

    /**
     * @brief advance a caller-owned state to t_{n+1} given the solved u_{n+1}
     *
     * Applies heat.pdf (26): the new acceleration and velocity are recovered
     * from the increment and the OLD rates, then the displacement is installed.
     */
    void advance(View<const Real,1> u_new,
                 View<Real,1> u_io, View<Real,1> v_io, View<Real,1> a_io) const;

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

    // The constant of heat.pdf (28), b0 = 2/dt, set by set_params(). Like
    // NewmarkTimeImplicit's a0..a5 it is what the caller multiplies its capacity
    // matrix by when it assembles A = b0*C + K for a coupled system.
    Real b0 = 0;

    /** @brief set the derived constant b0 = 2/dt; allocates nothing */
    void set_params(Real dt);

    /**
     * @brief advance a caller-owned state to t_{n+1} given the solved y_{n+1}
     *
     * Applies heat.pdf (28): ydot_{n+1} = b0*(y_new - y_n) - ydot_n, then
     * installs y_new. Used when the state lives elsewhere -- in a coupled solve
     * the temperature is one block of a monolithic vector -- rather than in this
     * object's own y.
     */
    void advance(View<const Real,1> y_new,
                 View<Real,1> y_io, View<Real,1> ydot_io) const;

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