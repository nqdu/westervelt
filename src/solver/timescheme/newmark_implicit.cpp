#include "solver/timescheme/TimeScheme.hpp"
#include "share/gpu/gpu.hpp"

#include "kernels/timescheme.hpp"

#include <algorithm>

namespace WaveSem3D {

/**
 * @brief allocate the implicit-Newmark u/v/a arrays (zeroed) and store beta/gamma
 * @param n_     size of the degree-of-freedom vector (u, v, a all have shape(n_))
 * @param beta_  Newmark beta parameter
 * @param gamma_ Newmark gamma parameter
 */
void NewmarkTimeImplicit::init(size_t n_, Real beta_, Real gamma_) {
    n = n_;
    beta = beta_;
    gamma = gamma_;

    // allocate u/v/a arrays
    u = pool_.addDevice<Real>("NewmarkImplicit/u",n);
    v = pool_.addDevice<Real>("NewmarkImplicit/v",n);
    a = pool_.addDevice<Real>("NewmarkImplicit/a",n);

    // set 0
    detail::fill(u,0);
    detail::fill(v,0);
    detail::fill(a,0);
}

/**
 * @brief construct and allocate a NewmarkTimeImplicit of size n_
 */
NewmarkTimeImplicit::NewmarkTimeImplicit(size_t n_, Real beta_, Real gamma_) {
    this -> init(n_, beta_, gamma_);
}

/**
 * @brief advance one implicit Newmark step; see the header for the algorithm.
 *
 * Steps: (1) overwrite u,v with the Newmark predictors (a still holds a_n and is
 * used as the CG/GMRES initial guess), (2) solve A a_{n+1} = rhs in place into a,
 * (3) apply the corrector to u,v with the solved a_{n+1}.
 */
int NewmarkTimeImplicit::update(SpMatOpBase &A, View<const Real,1> rhs, Real dt,
                                Real rtol, int maxiter) {
    // 1) predictor: u,v <- predicted state (a left unchanged as the initial guess)
    kernels::newmark_implicit_predict(dt, beta, gamma, u, v, a, gpu::GPU_MODE);

    // 2) solve A a_{n+1} = rhs, warm-started from a_n. CG for SPD (undamped),
    //    GMRES otherwise.
    int iters;
    if(A.is_symmetric()) iters = A.cg(rhs, a, rtol, maxiter);
    else                 iters = A.gmres(rhs, a, rtol, maxiter);

    // 3) corrector: apply the solved acceleration a_{n+1}
    kernels::newmark_implicit_correct(dt, beta, gamma, u, v, a, gpu::GPU_MODE);

    return iters;
}

/**
 * @brief set beta, gamma and the derived constants a0..a5 of heat.pdf (27)
 *
 * Storage is untouched: the displacement form operates on the caller's arrays,
 * so an object used only that way never allocates u/v/a at all.
 */
void NewmarkTimeImplicit::set_params(Real beta_, Real gamma_, Real dt) {
    beta = beta_;
    gamma = gamma_;

    a0 = 1.0 / (beta * dt * dt);
    a1 = gamma / (beta * dt);
    a2 = 1.0 / (beta * dt);
    a3 = (1.0 - 2.0 * beta) / (2.0 * beta);
    a4 = gamma / beta - 1.0;
    a5 = dt / 2.0 * (gamma / beta - 2.0);
}

/**
 * @brief form the two history combinations of heat.pdf (30); see the header
 */
void NewmarkTimeImplicit::history(View<const Real,1> u_in, View<const Real,1> v_in,
                                  View<const Real,1> a_in,
                                  View<Real,1> hat, View<Real,1> bar) const {
    kernels::newmark_implicit_history(a0, a1, a2, a3, a4, a5,
                                      u_in, v_in, a_in, hat, bar, gpu::GPU_MODE);
}

/**
 * @brief advance a caller-owned state given the solved u_{n+1}; see the header
 */
void NewmarkTimeImplicit::advance(View<const Real,1> u_new,
                                  View<Real,1> u_io, View<Real,1> v_io,
                                  View<Real,1> a_io) const {
    kernels::newmark_implicit_advance(a0, a1, a2, a3, a4, a5,
                                      u_new, u_io, v_io, a_io, gpu::GPU_MODE);
}

} // namespace WaveSem3D
