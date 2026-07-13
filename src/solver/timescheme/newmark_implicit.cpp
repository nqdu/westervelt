#include "solver/timescheme/TimeScheme.hpp"
#include "gpu/gpu.hpp"

#ifdef USE_GPU
#include "gpu/utils.cuh"
#endif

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

    auto kind = gpu::GPU_MODE ? detail::MemorySpace::Device : detail::MemorySpace::Host;
    dm_ = DataManager(kind);

    // allocate u/v/a arrays
    u = dm_.add<Real>("NewmarkImplicit/u",n);
    v = dm_.add<Real>("NewmarkImplicit/v",n);
    a = dm_.add<Real>("NewmarkImplicit/a",n);

    // set 0
    detail::memset(u,0);
    detail::memset(v,0);
    detail::memset(a,0);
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
    kernels::newmark_implicit_predict(dt, beta, gamma, u, v, a);

    // 2) solve A a_{n+1} = rhs, warm-started from a_n. CG for SPD (undamped),
    //    GMRES otherwise.
    int iters;
    if(A.is_symmetric()) iters = A.cg(rhs, a, rtol, maxiter);
    else                 iters = A.gmres(rhs, a, rtol, maxiter);

    // 3) corrector: apply the solved acceleration a_{n+1}
    kernels::newmark_implicit_correct(dt, beta, gamma, u, v, a);

    return iters;
}

} // namespace WaveSem3D
