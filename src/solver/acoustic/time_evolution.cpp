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
    View<Real,2> ddchi_vec(ddchi.data_handle(), ndof, 1);
    halo_ptr->async_send(ddchi_vec);
}

void AcousticSolver::exchange_recv()
{
    View<Real,2> ddchi_vec(ddchi.data_handle(), ndof, 1);
    halo_ptr->async_update(ddchi_vec);
}

void AcousticSolver::newmark_update(int iphase)
{
    if(iphase == 0) {
        // first stage of newmark
        nk_ptr->update(0,param.dt);

        // apply dirichlet boundary conditions to displ
        View<Real,2> chi_2d(chi.data_handle(), ndof, 1);
        bc_ptr->apply_dirichlet(chi_2d, conn, 0);
    } 
    else {
        // second stage of newmark
        nk_ptr->update(1,param.dt);

        // apply dirichlet boundary conditions to veloc
        View<Real,2> dchi_2d(dchi.data_handle(), ndof, 1);
        bc_ptr->apply_dirichlet(dchi_2d, conn, 1);
    }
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
            this -> read_subsample_field(it);

            // compute strain for backward simulation, since we don't compute forces in PML for backward simulation, we need to compute strain here to update the memory variables in PML
            this -> compute_displ();
        }

        // for backward simulation, we need to read the wavefield from disk and overwrite the current wavefield, so we don't need to compute forces and update the wavefield
        return; 
    }

    // copy PML field back to wavefield for force computation
    if(param.SAVE_ABS_FIELD && backward) {
        this->trans_abs_inner_field(it, true);
    }

    // load boundary conditions for this time step
    bc_ptr->read();

    // first stage of newmark
    this -> newmark_update(0);

    // compute internal forces at MPI boundaries and add source terms
    this-> compute_forces(t, true);

    // send data for halo exchange
    this->exchange_send();

    // compute internal forces at inner elements
    this->compute_forces(t, false);

    // receive data for halo exchange
    this->exchange_recv();

    // apply inverse mass matrix
    this->invert_mass_matrix();

    // second stage of newmark
    this -> newmark_update(1);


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

/**
 * @brief forward simulation function, including time iteration and seismogram computation
 */
void AcousticSolver::forward_simulation()
{
    const int nt = param.nt;
    const int myrank = mpi::rank();
    auto start = std::chrono::steady_clock::now();

    for(int it = 0; it < nt; ++it) {
        this -> iterate_time(it, true);

        // write seismograms
        if(it == nt-1 || (it + 1) % param.NT_SEISMO == 0) {
            this -> write_seismograms(it);
        }

        // save snapshot
        if(param.SAVE_SNAPSHOT && ((it + 1)% param.NT_SNAP == 0 || it == nt-1)) {
            this -> write_snapshot(it);
        }

        if(it == 4 || (it + 1) % param.NT_CHECK == 0 || it == nt - 1) {
            auto end = std::chrono::steady_clock::now();
            if(myrank == 0) {
                float time_elapsed = std::chrono::duration<float>(end - start).count();
                time_elapsed /= static_cast<float>(it + 1);
                const Real progress = (nt > 1) ? (it * 100.0 / (nt - 1)) : 100.0;
                fmt::print("\nfinished {} out of {}: {:.2f}%\n", it + 1, nt, progress);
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
