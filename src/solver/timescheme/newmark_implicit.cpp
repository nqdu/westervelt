#include "solver/timescheme/TimeScheme.hpp"
#include "share/gpu/gpu.hpp"

#include "kernels/spmat_blas.hpp"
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
 * @brief set beta, gamma and the constants of a caller-owned state; see the header
 */
void NewmarkTimeImplicit::set_params(Real beta_, Real gamma_, Real dt_) {
    beta = beta_;
    gamma = gamma_;
    dt = dt_;
    q = beta * dt * dt;
    a0 = 1.0 / (beta * dt * dt);
}

void NewmarkTimeImplicit::increment(View<const Real,1> v_in, View<const Real,1> a_in,
                                    View<Real,1> du) const {
    kernels::spmat_copy_scaled(dt, v_in, du, gpu::GPU_MODE);
    kernels::spmat_axpy(dt * dt * (Real(0.5) - beta), a_in, du, gpu::GPU_MODE);
}

void NewmarkTimeImplicit::predict(View<Real,1> u_io, View<Real,1> v_io,
                                  View<const Real,1> a_in) const {
    kernels::newmark_implicit_predict(dt, beta, gamma, u_io, v_io, a_in, gpu::GPU_MODE);
}

void NewmarkTimeImplicit::correct(View<Real,1> u_io, View<Real,1> v_io,
                                  View<const Real,1> a_new) const {
    kernels::newmark_implicit_correct(dt, beta, gamma, u_io, v_io, a_new, gpu::GPU_MODE);
}

} // namespace WaveSem3D
