#include "solver/timescheme/TimeScheme.hpp"
#include "share/gpu/gpu.hpp"

namespace WaveSem3D {

/**
 * @brief allocate the Crank-Nicolson state vector (zeroed)
 * @param n_ size of the state vector (y has shape(n_))
 */
void CrankNicolsonScheme::init(size_t n_) {
    n = n_;

    auto kind = gpu::GPU_MODE ? detail::MemorySpace::Device : detail::MemorySpace::Host;
    dm_ = DataManager(kind);

    // allocate the state vector
    y = dm_.add<Real>("CrankNicolson/y", n);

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

} // namespace WaveSem3D
