#include "solver/acoustic/AcousticSolver.hpp"
#include "solver/acoustic/seismogram_internal.hpp"
#include "share/mpi/mpi.hpp"
#include "kernels/utils.hpp"
#include "share/gpu/gpu.hpp"

#include <fmt/core.h>

#include <chrono>
#include <stdexcept>

namespace WaveSem3D {

void AcousticSolver::exchange_send()
{
    if(halo_ptr == nullptr) {
        return;
    }
    if(ndof <= 0) {
        return;
    }

    View<Real,2> ddchi_vec(ddchi.data_handle(), ndof, 1);
    halo_ptr->async_send(ddchi_vec);
}

void AcousticSolver::exchange_recv()
{
    if(halo_ptr == nullptr) {
        return;
    }
    if(ndof <= 0) {
        return;
    }

    View<Real,2> ddchi_vec(ddchi.data_handle(), ndof, 1);
    halo_ptr->async_update(ddchi_vec);
}

void AcousticSolver::iterate_time(int it, bool interp_seismograms)
{
    Real dt = param.dt;
    Real t = param.t0 + it * dt;
    const char SIMU_TYPE = param.SIMU_TYPE;
    const bool backward = (SIMU_TYPE == 'B');
    if(backward) {
        dt = -dt;
        t = param.t0 + (param.nt - it) * dt;
    }

    // read subsampled wavefield from disk for backward simulation
    if(param.SAVE_FWD && SIMU_TYPE == 'B') {
        if((it + 1) % param.NT_SAMP == 0) {
            this->read_subsample_field(it);
        }
        return;
    }

    // copy PML field back to wavefield for force computation
    if(param.SAVE_ABS_FIELD && backward) {
        this->trans_abs_inner_field(it, true);
    }

    // load boundary conditions for this time step
    bc_ptr->read();

    // first stage of newmark
    nk_ptr->update(0, dt);

    // apply fixed and dirichlet boundary conditions to the potential
    View<Real,2> chi_vec(chi.data_handle(), ndof, 1);
    View<Real,2> dchi_vec(dchi.data_handle(), ndof, 1);
    View<Real,2> ddchi_vec(ddchi.data_handle(), ndof, 1);
    bc_ptr->apply_dirichlet(it, chi_vec, conn, 0);
    bc_ptr->apply_fixed(it, chi_vec, conn);

    // compute internal forces at MPI boundaries and add source terms
    this->compute_forces(t, true);

    // apply neumann boundary conditions
    bc_ptr->apply_neumann(it, ddchi_vec, conn);

    // apply discontinuity boundary conditions
    bc_ptr->apply_discontinuity_force(it, mat_fluid_->d_xrho, ddchi_vec, conn);

    // send data for halo exchange
    this->exchange_send();

    // compute internal forces at inner elements
    this->compute_forces(t, false);

    // receive data for halo exchange
    this->exchange_recv();

    // apply inverse mass matrix
    this->invert_mass_matrix();

    // fixed and dirichlet boundary conditions for the second derivative
    bc_ptr->apply_dirichlet(it, ddchi_vec, conn, 2);
    bc_ptr->apply_fixed(it, ddchi_vec, conn);

    // second stage of newmark
    nk_ptr->update(1, dt);

    // apply fixed and dirichlet boundary conditions to the first derivative
    bc_ptr->apply_dirichlet(it, dchi_vec, conn, 1);
    bc_ptr->apply_fixed(it, dchi_vec, conn);

    // update seismograms
    if(interp_seismograms && SIMU_TYPE == 'F') {
        this->compute_seismograms(it);
    }

    // cache PML field for backward reconstruction
    if(param.SAVE_ABS_FIELD && SIMU_TYPE == 'F') {
        this->trans_abs_inner_field(it, false);
    }

    // write subsampled wavefield to disk
    if(param.SAVE_FWD && ((it + 1) % param.NT_SAMP == 0) && SIMU_TYPE == 'F') {
        this->write_subsample_field(it);
    }
}

void AcousticSolver::forward_simulation()
{
    if(mesh_ == nullptr || nk_ptr == nullptr) {
        throw std::runtime_error("AcousticSolver::forward_simulation requires initialized mesh and time scheme");
    }
    if(mesh_->ENABLE_PML) {
        throw std::runtime_error(
            "AcousticSolver::forward_simulation does not support ENABLE_PML yet; disable PML for acoustic runs"
        );
    }

    const int nt = param.nt;
    const int myrank = mpi::rank();
    auto start = std::chrono::steady_clock::now();

    for(int it = 0; it < nt; ++it) {
        this->iterate_time(it, true);

        if(acoustic::detail::should_write_seismogram_chunk(it, param.nt, param.NT_SEISMO)) {
            this->write_seismograms(it);
        }

        if(param.SAVE_SNAPSHOT && (((it + 1) % param.NT_SNAP == 0) || it == nt - 1)) {
            this->write_snapshot(it);
        }

        if(it == 4 || (it + 1) % param.NT_CHECK == 0 || it == nt - 1) {
            auto end = std::chrono::steady_clock::now();
            if(myrank == 0) {
                float time_elapsed = std::chrono::duration<float>(end - start).count();
                time_elapsed /= static_cast<float>(it + 1);
                const Real progress = (nt > 1) ? (it * 100.0 / (nt - 1)) : 100.0;
                fmt::print("\nfinished {} out of {}: {}%\n", it + 1, nt, progress);
                fmt::print("average running time for each step is {} seconds\n", time_elapsed);
            }

            const Real maxnorm = this->check_stability();
            if(myrank == 0) {
                fmt::print("max norm pressure = {}\n", maxnorm);
            }
        }
    }
}

} // namespace WaveSem3D
