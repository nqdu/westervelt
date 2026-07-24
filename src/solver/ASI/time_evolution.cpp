#include "solver/ASI/ASI.hpp"

#include "kernels/coupling_impl.hpp"

#include <fmt/core.h>
#include <chrono>

namespace WaveSem3D
{

void ASISolver::iterate_time(int it,bool interp_seismograms)
{
    // some parameters
    const auto &param = acsol->param;
    Real dt = param.dt, t = param.t0 + it * dt;
    const bool backward = param.SIMU_TYPE == 'B';
    if(backward) {
        dt = -dt;
        t = param.t0 + (param.nt - it) * dt;
    }
    const char SIMU_TYPE = param.SIMU_TYPE;

    // get coupling surfaces
    auto &coupl = mesh_->coupling_surfaces.at("acoustic_elastic");

    // read subsampled wavefield from disk for backward simulation
    if(param.SAVE_FWD && SIMU_TYPE == 'B') {
        if((it + 1) % param.NT_SAMP == 0) {

            // read subsampled wavefield for both fluid and solid solvers
            acsol -> read_subsample_field(it);
            elsol -> read_subsample_field(it);

            // compute strain for backward simulation, since we don't compute forces in PML for backward simulation, we need to compute strain here to update the memory variables in PML
            elsol -> compute_strain();
            acsol-> compute_displ();
        }

        // for backward simulation, we need to read the wavefield from disk and overwrite the current wavefield, so we don't need to compute forces and update the wavefield
        return; 
    }

    // read bcs
    acsol->bc_ptr->read();
    elsol->bc_ptr->read();

    // newmark update
    acsol->newmark_update(0);
    elsol->newmark_update(0);

    // compute internal forces on fluid
    acsol-> compute_forces(t,true);

    // add coupling terms if required 
    // not implemented yet, but we can add it here if needed
    // Both coupling terms contract with the SAME stretched normal R*n so that C and
    // C^T are exact transposes (energy-conserving coupling). CPML.pdf 3.26 commits the
    // solid term to the elastic-side R, so el2ac (acoustic surface integral
    // u_i R_ij n_j) must also use the elastic side -> face_ielem2/gll_nodes2 and
    // coefs_coupl_el. The solid displacement u is read via the shared node (ig2local_el).
    kernels::add_coupling_forces_el2ac(
        param.SIMU_TYPE,
        coupl.d_face_ielem2, coupl.d_gll_nodes2,
        coupl.d_norm, coupl.d_jacoSFw,
        mesh_->d_conn, elsol->dof_lookup, acsol->dof_lookup,
        mesh_->ENABLE_PML,
        d_g2abs_map,
        mat_db_->d_Rsum, mat_db_->d_Rtrans,
        elsol->displ, face2pml,coefs_coupl_el,
        pml_coupl_xi, pml_displ, acsol->ddchi,
        gpu::GPU_MODE
    );

    // send data for halo exchange
    acsol->exchange_send();

    // compute internal forces on solid
    elsol-> compute_forces(t,true);

    // compute internal forces on fluid for inner elements
    acsol-> compute_forces(t,false);

    // receive data for halo exchange
    acsol->exchange_recv();

    // update fluid forces
    acsol->invert_mass_matrix();

    // ac2el traction term sigma_ij R_jk n_k = p R_ik n_k carries the FLUID pressure p,
    // so its stretched normal R uses the acoustic side -> face_ielem1/gll_nodes1 and the
    // fluid recurrence coefs. The solid force is written via the shared node (ig2local_el).
    kernels::add_coupling_forces_ac2el(
        param.SIMU_TYPE,
        coupl.d_face_ielem1, coupl.d_gll_nodes1,
        coupl.d_norm, coupl.d_jacoSFw,
        mesh_->d_conn, elsol->dof_lookup, acsol->dof_lookup,
        mesh_->ENABLE_PML,
        d_g2abs_map,
        mat_db_->d_Rsum, mat_db_->d_Rtrans,
        acsol->ddchi, face2pml,coefs_coupl_ac,
        pml_coupl_zeta,pml_ddchi,elsol->accel,
        gpu::GPU_MODE
    );


    // update solid forces
    elsol->exchange_send();
    elsol->compute_forces(t,false);
    elsol->exchange_recv();

    // apply inverse mass matrix for solid
    elsol->invert_mass_matrix();

    // newmark update for both fluid and solid solvers
    acsol->newmark_update(1);
    elsol->newmark_update(1);

    // update seismograms
    if(interp_seismograms && SIMU_TYPE == 'F') {
        acsol -> compute_seismograms(it);
        elsol -> compute_seismograms(it);
    }

    // write subsampled wavefield to disk
    if(param.SAVE_FWD && ((it + 1) % param.NT_SAMP == 0) && SIMU_TYPE == 'F') {
        acsol -> write_subsample_field(it);
        elsol -> write_subsample_field(it);
    }

}

void ASISolver::forward_simulation()
{
    const auto &param = acsol->param;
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

            const Real maxnorm_u = elsol->check_stability();
            const Real maxnorm_p = acsol->check_stability();
            if(myrank == 0) {
                fmt::print("max norm displacement = {}\n", maxnorm_u);
                fmt::print("max norm pressure = {}\n", maxnorm_p);
            }
        }
    }
}

} // namespace WaveSem3D
