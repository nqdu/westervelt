#ifndef _WAVESEM_TIME_SCHEME_H
#define _WAVESEM_TIME_SCHEME_H

#include "numerical.hpp"
#include "DataManager.hpp"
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
    DataManager dm_; // set to host/device depending on gpu_mode_
};

// Implicit Newmark-beta scheme. Each step solves the effective linear system
//   A a_{n+1} = rhs ,   A = M + beta*dt^2*K  (+ gamma*dt*C if damped)
// for the new acceleration via the Krylov solvers on SpMatOpBase, then applies
// the Newmark predictor/corrector to update u and v. The caller (the physics
// solver) owns the operator A and assembles rhs, since those depend on M/K/f.
struct NewmarkTimeImplicit {
    size_t n;                 // size of vectors for u,v,a
    View<Real,1> u,v,a;       // displacement, velocity, acceleration, shape(n)
    Real beta, gamma;         // Newmark parameters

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
    DataManager dm_; // set to host/device depending on gpu_mode_
};

struct RKTimeScheme {
    // rk coefficients
    int nstages;
    std::vector<Real> alpha,beta,gamma; //beta/gamma/c parameters in Xie et al (2014)

    size_t n; // size of vectors for y and dy
    View<Real,1> y, y_rk, dy; // auxiliary variables for RK time stepping, shape

    void get_coefs();

    RKTimeScheme() = default;
    RKTimeScheme(size_t n_);
    void init(size_t n_);

    void update(int istage, int iphase,Real dt);


protected:
    DataManager dm_; // set to host/device depending on gpu_mode_
};
    
} // namespace WaveSem3D


#endif 