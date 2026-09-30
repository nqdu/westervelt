#include "solver/timescheme/TimeScheme.hpp"
#include "share/gpu/gpu.hpp"

#include "kernels/timescheme.hpp"

namespace WaveSem3D {

/**
 * @brief allocate the Crank-Nicolson state vector (zeroed)
 * @param n_ size of the state vector (y has shape(n_))
 */
void CrankNicolsonScheme::init(size_t n_) {
    n = n_;

    // allocate the state vector
    y = pool_.addDevice<Real>("CrankNicolson/y", n);

    // set 0
    detail::fill(y, 0);
}

/**
 * @brief construct and allocate a CrankNicolsonScheme of size n_
 */
CrankNicolsonScheme::CrankNicolsonScheme(size_t n_) {
    this->init(n_);
}

/**
 * @brief advance one Crank-Nicolson step; see the header for the algorithm.
 *
 * Solves A y_{n+1} = rhs in place into y, warm-started from y_n. CG for SPD
 * (symmetric M and K), restarted GMRES otherwise. A and rhs are assembled by
 * the caller and already encode dt (A = M + dt/2 K, rhs = (M - dt/2 K) y_n + ...).
 */
int CrankNicolsonScheme::update(SpMatOpBase &A, View<const Real,1> rhs,
                                Real rtol, int maxiter) {
    if(A.is_symmetric()) return A.cg(rhs, y, rtol, maxiter);
    else                 return A.gmres(rhs, y, rtol, maxiter);
}

/**
 * @brief set the derived constant b0 = 2/dt of heat.pdf (28)
 *
 * Storage is untouched, matching NewmarkTimeImplicit::set_params(): a coupled
 * solver keeps the temperature in its own monolithic vector and only borrows the
 * scheme's constants and update rule.
 */
void CrankNicolsonScheme::set_params(Real dt) {
    b0 = 2.0 / dt;
}

/**
 * @brief advance a caller-owned state given the solved y_{n+1}; see the header
 */
void CrankNicolsonScheme::advance(View<const Real,1> y_new,
                                  View<Real,1> y_io, View<Real,1> ydot_io) const {
    kernels::crank_nicolson_advance(b0, y_new, y_io, ydot_io, gpu::GPU_MODE);
}

} // namespace WaveSem3D
