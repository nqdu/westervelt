#include "solver/ASI/ASI.hpp"

#include "kernels/coupling_impl.hpp"

#include <fmt/base.h>
#include <chrono>

namespace WaveSem3D
{

/**
 * @brief advance the coupling memory variables xi/zeta by one LDDRK stage
 *
 * The counterpart of AcousticSolver/ElasticSolver::rk_update(istage,1,dt) for the
 * interface unknowns. There is no phase-0 half: the coupling kernels assign their
 * rhs slots outright (one face maps to one iface1, so nothing accumulates), and
 * xi/zeta carry no boundary data, so nothing has to be zeroed or re-imposed here.
 * Must be called after both coupling kernels have written y_rhs for this stage.
 *
 * @param istage current LDDRK stage index
 * @param dt time step (negative for backward/adjoint stepping)
 */
void ASISolver::rk_update(int istage,Real dt)
{
    if(rk_ptr->n == 0) return;

    // 2N-storage recurrence: residual register first, then the solution
    rk_ptr->update(istage,1,dt);
    rk_ptr->update(istage,2,dt);
}

/**
 * @brief advance one coupled fluid-solid step, with either Newmark or LDDRK
 *
 * Both sub-solvers and the interface memory variables march on the same scheme
 * and, under LDDRK, on the same stage nodes: each stage evaluates the whole
 * coupled right hand side (fluid forces, el2ac flux, solid forces, ac2el
 * traction) before any of the three state vectors is advanced.
 */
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

    // restore the forward state of both fluid and solid solvers for a backward
    // simulation. if the wavefields are read back from disk as a whole, there is
    // nothing left to solve for this step
    if(backward) {
        const bool restored_ac = acsol -> read_state(it);
        const bool restored_el = elsol -> read_state(it);
        if(restored_ac || restored_el) {
            return;
        }
    }

    // timescheme
    const bool is_rk = (param.TIME_SCHEME == TimeSchemeOption::RK);
    int nstages = 1;
    if(is_rk) {
        nstages = rk_ptr->nstages;
    }

    // Time labelling: sample `it` of the seismograms is t0 + it*dt. Newmark reaches
    // that convention by cancelling two offsets -- it samples the source at t while
    // its predictor has already advanced the state to t + dt, then records the
    // result as sample it. So the state entering this step is labelled t - dt, and
    // rk, which is internally consistent, has to say so explicitly: basing its stage
    // nodes on t instead would put its samples one whole step ahead of newmark's.
    const Real t_rk = t - dt;

    for(int istage = 0; istage < nstages; istage ++) {
        // newmark takes the whole step at t; rk evaluates stage istage at its own node
        Real t_stage = is_rk ? t_rk + rk_ptr->gamma[istage] * dt : t;

        // read bcs
        acsol->bc_ptr->read();
        elsol->bc_ptr->read();

        // newmark: first phase advances chi/displ. rk: clear the accumulated rhs slots
        if(is_rk) {
            acsol->rk_update(istage,0,dt);
            elsol->rk_update(istage,0,dt);
        }
        else {
            acsol->newmark_update(0);
            elsol->newmark_update(0);
        }

        // compute internal forces on fluid
        acsol-> compute_forces(t_stage,true);

        // Reconstruct the owning element's field on each physical face. At
        // injection intersections the shared global node stores only one trace;
        // the inside element also needs its prescribed displacement/acceleration.
        const auto &solid_jump = elsol->bc_ptr->discontinuity_bc;
        const auto &fluid_jump = acsol->bc_ptr->discontinuity_bc;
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
            solid_jump.elem_lookup, solid_jump.conn, solid_jump.u,
            mesh_->elem_offset[static_cast<int>(MaterialType::SOLID)],
            mesh_->ENABLE_PML,
            d_g2abs_map,
            mat_db_->d_Rsum, mat_db_->d_Rtrans,
            elsol->displ, face2pml,coefs_coupl_el,
            pml_coupl_xi, pml_coupl_xi_rhs, pml_displ, acsol->ddchi,
            is_rk, gpu::GPU_MODE
        );

        // send data for halo exchange
        acsol->exchange_send();

        // compute internal forces on solid
        elsol-> compute_forces(t_stage,true);

        // compute internal forces on fluid for inner elements
        acsol-> compute_forces(t_stage,false);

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
            fluid_jump.elem_lookup, fluid_jump.conn, fluid_jump.a,
            mesh_->elem_offset[static_cast<int>(MaterialType::FLUID)],
            mesh_->ENABLE_PML,
            d_g2abs_map,
            mat_db_->d_Rsum, mat_db_->d_Rtrans,
            acsol->ddchi, face2pml,coefs_coupl_ac,
            pml_coupl_zeta, pml_coupl_zeta_rhs, pml_ddchi, elsol->accel,
            is_rk, gpu::GPU_MODE
        );


        // update solid forces
        elsol->exchange_send();
        elsol->compute_forces(t_stage,false);
        elsol->exchange_recv();

        // apply inverse mass matrix for solid
        elsol->invert_mass_matrix();

        // newmark: second phase advances dchi/veloc. rk: advance all three state
        // vectors, the interface one first while displ/ddchi still hold the stage values
        if(is_rk) {
            this -> rk_update(istage,dt);
            acsol->rk_update(istage,1,dt);
            elsol->rk_update(istage,1,dt);
        }
        else {
            acsol->newmark_update(1);
            elsol->newmark_update(1);
        }
    }

    // damp both wavefields inside the sponge layer, if there is one. this is a
    // per-step multiplicative mask, so it belongs outside the stage loop: applying
    // it per rk stage would compound it nstages times per step
    acsol->apply_sponge_taper();
    elsol->apply_sponge_taper();

    // update seismograms
    if(interp_seismograms && SIMU_TYPE == 'F') {
        acsol -> compute_seismograms(it);
        elsol -> compute_seismograms(it);
    }

    // save the forward state required by the backward/adjoint run
    if(SIMU_TYPE == 'F') {
        acsol -> write_state(it);
        elsol -> write_state(it);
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
