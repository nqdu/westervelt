#include "solver/ASI/ASI.hpp"

#include "kernels/coupling_impl.hpp"

#include <fmt/base.h>
#include <chrono>

namespace WaveSem3D
{

/**
 * @brief advance the coupling memory variables xi/zeta by one LDDRK stage
 *
 * The counterpart of AcousticSolver/ElasticSolver::rk_update(istage,0,dt) for the
 * interface unknowns: it takes them to the next stage node with the rhs the coupling
 * kernels wrote at the previous evaluation. There is no phase-1 half: the coupling
 * kernels assign their rhs slots outright (one face maps to one iface1, so nothing
 * accumulates), and xi/zeta carry no boundary data, so nothing has to be zeroed or
 * re-imposed here.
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
 * @brief the contiguous blocks of the interface restart state, in a fixed order
 *
 * See ElasticSolver::checkpoint_blocks(). Under RK xi/zeta live in this solver's own y,
 * under Newmark they are separate, along with the previous-step sources.
 */
std::vector<std::pair<Real*,size_t>> ASISolver::checkpoint_blocks_() const
{
    std::vector<std::pair<Real*,size_t>> blocks;
    auto add = [&](const auto &v) {
        if(v.size() > 0) blocks.emplace_back(v.data_handle(), v.size());
    };

    if(rk_ptr) {
        add(rk_ptr->y);
        add(rk_ptr->y_rk);
        add(rk_ptr->y_rhs);
        return blocks;
    }

    add(pml_coupl_xi);
    add(pml_coupl_zeta);
    add(pml_ddchi);
    add(pml_displ);

    return blocks;
}

void ASISolver::open_checkpoint_()
{
    const SolverConfig &param = *param_;
    if(param.SAVE_STATE != CheckpointOption::CKPOINTING) return;

    size_t item = 0;
    for(const auto &[ptr, len] : this->checkpoint_blocks_()) item += len;

    const std::string file = param.FWD_TMP_DIR + "forward_asi.bin";
    wfio_ptr = std::make_unique<WavefieldIO>();
    // WavefieldIO keeps floor(nstep/NT_SAMP) records and a short last segment still needs one
    const int nstep_ckpt = (param.nt + param.NT_SAMP - 1) / param.NT_SAMP * param.NT_SAMP;
    wfio_ptr->open((int64_t)item, file.data(), nstep_ckpt, param.NT_SAMP,
                   (SIMU_TYPE == 'F') ? 'w' : 'r',
                   1,   // decimated
                   'B');
}

void ASISolver::write_checkpoint_()
{
    size_t offset = 0;
    Real *buf_ptr = wfio_ptr->buffer().data_handle();

    for(const auto &[ptr, len] : this->checkpoint_blocks_()) {
        detail::deep_copy(View(buf_ptr + offset, len), View(ptr, len));
        offset += len;
    }

    wfio_ptr->write();
}

void ASISolver::read_checkpoint_()
{
    wfio_ptr->read();

    size_t offset = 0;
    Real *buf_ptr = wfio_ptr->buffer().data_handle();

    for(const auto &[ptr, len] : this->checkpoint_blocks_()) {
        detail::deep_copy(View(ptr, len), View(buf_ptr + offset, len));
        offset += len;
    }
}

/**
 * @brief run step `it` of the coupled simulation, as SIMU_TYPE and param.SAVE_STATE ask for
 *
 * See AcousticSolver::iterate_time(). The sub-solvers cannot replay on their own, since
 * the coupling lives here, so the segment loop of a CKPOINTING run is here too.
 */
void ASISolver::iterate_time(int it,bool interp_seismograms)
{
    // some parameters
    const SolverConfig &param = *param_;
    const bool backward = SIMU_TYPE == 'C' && param.SAVE_STATE == CheckpointOption::BACKWARD;

    if(SIMU_TYPE == 'C' && !backward) {
        this -> reconstruct_step_(it);
        return;
    }

    if(backward) {
        acsol -> read_state(it);
        elsol -> read_state(it);
    }

    // a checkpoint is the state BEFORE the segment that starts at this step
    if(SIMU_TYPE == 'F' && param.SAVE_STATE == CheckpointOption::CKPOINTING &&
       it % param.NT_SAMP == 0) {
        acsol -> write_checkpoint();
        elsol -> write_checkpoint();
        this -> write_checkpoint_();
    }

    this -> advance_step(it);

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

/**
 * @brief SIMU_TYPE 'C' for SUBSAMPLE (read) and CKPOINTING (replay on entering a segment)
 */
void ASISolver::reconstruct_step_(int it)
{
    const SolverConfig &param = *param_;
    if(param.SAVE_STATE == CheckpointOption::SUBSAMPLE) {
        acsol -> read_state(it);
        elsol -> read_state(it);
        return;
    }

    // reverse-walk step it stands for forward step f. Segment k runs forward steps
    // k*NT_SAMP .. min((k+1)*NT_SAMP,nt)-1 from the state saved before its first step,
    // so it is replayed on reaching its last step, and f is row f % NT_SAMP of it
    const int f = param.nt - 1 - it;
    if(f == param.nt - 1 || (f + 1) % param.NT_SAMP == 0) {
        acsol -> read_checkpoint();
        elsol -> read_checkpoint();
        this -> read_checkpoint_();
        // segment 0 starts at window 0, which later segments have replaced
        if(f < param.NT_SAMP) {
            acsol -> stf_window(0);
            elsol -> stf_window(0);
        }
        for(int s = f / param.NT_SAMP * param.NT_SAMP; s <= f; ++s) {
            this -> advance_step(s);
            acsol -> store_ckpt_row(s % param.NT_SAMP);
            elsol -> store_ckpt_row(s % param.NT_SAMP);
        }
    }
    acsol -> load_ckpt_row(f % param.NT_SAMP);
    elsol -> load_ckpt_row(f % param.NT_SAMP);
}

/**
 * @brief advance one coupled fluid-solid step, with either Newmark or LDDRK
 *
 * Both sub-solvers and the interface memory variables march on the same scheme
 * and, under LDDRK, on the same stage nodes: each stage advances all three state
 * vectors with the previous evaluation's rhs, then evaluates the whole coupled
 * right hand side (fluid forces, el2ac flux, solid forces, ac2el traction) at the
 * node they reached.
 */
void ASISolver::advance_step(int it)
{
    // step it: forward at sample it_begin + it; a backward walk steps forward state
    // f = nt-1-it back to f-1 with -dt, so its forces are at sample f-1
    const bool backward = SIMU_TYPE == 'C' && param_->SAVE_STATE == CheckpointOption::BACKWARD;
    const Real dt = backward ? -dt_ : dt_;
    const Real t = t0_ + (param_->it_begin + (backward ? param_->nt - 2 - it : it)) * dt_;

    // the source windows of the next NT_STF steps; the first is loaded by initialize()
    if(it % param_->NT_STF == 0 && it >= param_->NT_STF) {
        acsol -> stf_window(it);
        elsol -> stf_window(it);
    }
    const SolverConfig &param = *param_;

    // get coupling surfaces
    auto &coupl = mesh_->coupling_surfaces.at("acoustic_elastic");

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
        // newmark takes the whole step at t; rk evaluates the forces at the node its
        // stage reaches, gamma[istage+1] (gamma[nstages] = 1, the end of the step)
        Real t_stage = t;
        if(is_rk && istage + 1 < nstages) {
            t_stage = t_rk + rk_ptr->gamma[istage + 1] * dt;
        }

        // the boundary rows of this stage: newmark's step at t, rk's node t_stage
        acsol->bc_ptr->read();
        elsol->bc_ptr->read();

        // newmark: first phase advances chi/displ. rk: advance all three state
        // vectors to t_stage, impose the boundary rows and clear the force slots
        if(is_rk) {
            this -> rk_update(istage,dt);
            acsol->rk_update(istage,0,dt);
            elsol->rk_update(istage,0,dt);
        }
        else {
            acsol->newmark_update(0,dt);
            elsol->newmark_update(0,dt);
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
            SIMU_TYPE,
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
            SIMU_TYPE,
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

        // newmark: second phase advances dchi/veloc. rk: complete both rhs at t_stage
        if(is_rk) {
            acsol->rk_update(istage,1,dt);
            elsol->rk_update(istage,1,dt);
        }
        else {
            acsol->newmark_update(1,dt);
            elsol->newmark_update(1,dt);
        }
    }

    // damp both wavefields inside the sponge layer, if there is one. this is a
    // per-step multiplicative mask, so it belongs outside the stage loop: applying
    // it per rk stage would compound it nstages times per step
    acsol->apply_sponge_taper();
    elsol->apply_sponge_taper();
}

void ASISolver::forward_simulation()
{
    const SolverConfig &param = *param_;
    const int nt = param.nt;
    const int myrank = mpi::rank();
    auto start = std::chrono::steady_clock::now();

    // a job of a split run (simulation.it_begin > 0) continues from the state the
    // job before it dumped
    if(SIMU_TYPE == 'F' && param_->it_begin > 0) {
        this -> read_restart();
    }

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

    // dump the final state for the next job of a split run
    if(SIMU_TYPE == 'F' && param_->LONGTIME_CKPT) {
        this -> write_restart();
    }
}

} // namespace WaveSem3D
