#include "solver/timescheme/TimeScheme.hpp"

#include "share/gpu/gpu.hpp"

#include "kernels/timescheme.hpp"

#include <algorithm>

namespace WaveSem3D {

/**
 * @brief allocate displacement/velocity/acceleration arrays and zero them out
 * @param n_ size of the degree-of-freedom vector (u, v, a all have shape(n_))
 */
void NewmarkTimeScheme::init(size_t n_) {
    n = n_;

    auto kind = gpu::GPU_MODE ? detail::MemorySpace::Device : detail::MemorySpace::Host;
    dm_ = DataManager(kind);

    // allocate u/v/a arrays
    u = dm_.add<Real>("Newmark/u",n);
    v = dm_.add<Real>("Newmark/v",n);
    a = dm_.add<Real>("Newmark/a",n);

    // set 0
    detail::fill(u,0);
    detail::fill(v,0);
    detail::fill(a,0);
;}

/**
 * @brief construct and allocate a NewmarkTimeScheme of size n_
 * @param n_ size of the degree-of-freedom vector, forwarded to init()
 */
NewmarkTimeScheme::NewmarkTimeScheme(size_t n_) {
    this -> init(n_);
}

/**
 * @brief advance the Newmark scheme by one half-step (predictor or corrector)
 * @param istage 0 for the predictor half-step, 1 for the corrector half-step
 * @param dt time step (may be negative for backward/adjoint time stepping)
 */
void NewmarkTimeScheme::update(int istage, Real dt) {
    kernels::newmark_update(istage, dt, u, v, a, gpu::GPU_MODE);
}

} // namespace WaveSem3D
