#include "solver/timescheme/TimeScheme.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"

#ifdef USE_GPU
#include "gpu/gpu.hpp"
#include "gpu/utils.cuh"
#endif

#include "kernels/timescheme.hpp"

#include <yaml-cpp/yaml.h>
#include <algorithm>

namespace WaveSem3D {

/**
 * @brief load the LDDRK coefficients (nstages, alpha, beta, gamma) from the
 *        config yaml file
 *
 * Reads simulation.time_scheme and, if it is "RK", simulation.RK.{stages,
 * alpha,beta,gamma} into this->nstages/alpha/beta/gamma. Aborts rank 0 (via
 * mpi::abort_rank) if time_scheme is not "RK".
 */
void RKTimeScheme::
get_coefs() {
    // get rk coefficients from yaml file
    YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);
    const auto &simu_node = config["simulation"];
    std::string time_scheme = simu_node["time_scheme"].as<std::string>();
    if (time_scheme == "RK") {
        const auto &rk_node = simu_node["RK"];
        nstages = rk_node["stages"].as<int>();
        alpha.resize(nstages);
        beta.resize(nstages);
        gamma.resize(nstages);
        for(int i = 0; i < nstages; i ++) {
            alpha[i] = rk_node["alpha"][i].as<Real>();
            beta[i] = rk_node["beta"][i].as<Real>();
            gamma[i] = rk_node["gamma"][i].as<Real>();
        }
    }
    else {
        mpi::abort_rank(0, "RKTimeScheme::get_coefs: time_scheme is not RK, cannot get RK coefficients!");
    }
}

/**
 * @brief allocate the RK solution/residual arrays and zero them out
 * @param n_ size of the degree-of-freedom vector (y, y_rk, dy all have shape(n_))
 */
void RKTimeScheme::
init(size_t n_) {
    n = n_;

    // allocate memory
    auto kind = gpu::GPU_MODE ? detail::MemorySpace::Device : detail::MemorySpace::Host;
    dm_ = DataManager(kind);
    y = dm_.add<Real>("RK/y",n);
    y_rk = dm_.add<Real>("RK/y_rk",n);
    dy = dm_.add<Real>("RK/dy",n);

    // set 0
    detail::memset(y,0);
    detail::memset(y_rk,0);
    detail::memset(dy,0);
}

/**
 * @brief construct and allocate an RKTimeScheme of size n_
 * @param n_ size of the degree-of-freedom vector, forwarded to init()
 */
RKTimeScheme::RKTimeScheme(size_t n_) {
    this -> init(n_);
}

/**
 * @brief advance one phase of LDDRK stage `istage` using its alpha/beta coefficients
 *
 * Looks up alpha[istage]/beta[istage] and forwards to RK_update_phase(), which
 * updates y or y_rk in place depending on iphase (1 = residual update from dy,
 * 2 = solution update from y_rk). The caller (e.g. ElasticSolver::iterate_time_rk)
 * invokes this twice per stage, with iphase=1 then iphase=2.
 *
 * @param istage current RK stage index (0..nstages-1); selects alpha/beta
 * @param iphase 1 for the residual update, 2 for the solution update
 * @param dt time step (may be negative for backward/adjoint time stepping)
 */
void RKTimeScheme::update(int istage, int iphase, Real dt) {
    // This function can be called in-place, i.e., y and dy are updated at each stage
    const Real alpha = this -> alpha[istage];
    const Real beta = this -> beta[istage];

    // implementation here
    kernels::RK_update(iphase, dt, y, y_rk, dy,alpha, beta);

}

} // namespace WaveSem3D
