#include "solver/GASI/GASI.hpp"

#include "kernels/coupling_impl.hpp"
#include "kernels/gravity.hpp"
#include "kernels/spmat_blas.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/base.h>

#include <chrono>
#include <vector>

namespace WaveSem3D
{

/**
 * @brief assemble the quasi-static perturbation load and solve K_phi phi.
 *
 * Source (Elasto_Gravity.pdf Eq. 97/104):
 *   r_phi = -4 pi G int [ rho s + (grad(chi) + w) ] . grad(psi) dV,
 * with rho s on the solid batch and grad(chi) + w on the fluid batch. The
 * potential is solved with a warm start from the previous step and its gradient
 * (grad_phi_) is what the solid gravity force consumes. fluid_q_ is the
 * element-wise q = grad(chi) + w, kept for the fluid gravity forces.
 */
void GASISolver::solve_dynamic_potential()
{
    using namespace constants;

    const auto rho = gravsol->rho_elements();
    const auto &fb = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)];
    const auto &sb = mesh_->material_batches[static_cast<int>(MaterialType::SOLID)];
    const int fo = fb.start_index;
    const int so = sb.start_index;

    // fluid displacement is s = rho^-1 (grad(chi) + w); grad(chi) = rho * displ.
    // fluid_q_ is the fluid source, and the fluid gravity forces below reuse it.
    kernels::gasi_fluid_source(rho, acsol->displ, acsol->conn, w, fluid_q_,
                               fo, acsol->nspec, gpu::GPU_MODE);

    // Assembled in two phases, the MPI-boundary elements first, so the interior
    // is integrated while the exchange is in flight. Only the fluid and solid
    // batches carry a source: the vacuum contributes nothing to Eq. 97.
    detail::fill(gravsol->rhs, 0.0, gpu::stream_compute);
    for(int iphase = 0; iphase < 2; iphase ++) {
        int f_start = 0, f_n = fb.cnt_reg_mpi + fb.cnt_pml_mpi;
        int s_start = 0, s_n = sb.cnt_reg_mpi + sb.cnt_pml_mpi;
        if(iphase == 1) {
            f_start = f_n;
            f_n = fb.cnt_reg_inner + fb.cnt_pml_inner;
            s_start = s_n;
            s_n = sb.cnt_reg_inner + sb.cnt_pml_inner;
        }

        kernels::assemble_poisson_grad_source(
            fluid_q_, gravsol->four_pi_G(), mesh_->d_conn, mesh_->d_jacodet,
            mesh_->d_jacomat, mesh_->d_is_inf_elem, gravsol->rhs,
            fo + f_start, f_n, fo, gpu::GPU_MODE);
        kernels::assemble_poisson_solid_source(
            rho, elsol->displ, elsol->conn, gravsol->four_pi_G(), mesh_->d_conn,
            mesh_->d_jacodet, mesh_->d_jacomat, mesh_->d_is_inf_elem, gravsol->rhs,
            so + s_start, s_n, so, gpu::GPU_MODE);

        if(iphase == 0) gravsol->rhs_send();
    }
    gravsol->rhs_recv();

    gravsol->solve(gravsol->phi, gravsol->rhs, true);
    kernels::compute_scalar_gradient(
        gravsol->phi, mesh_->d_conn, mesh_->d_jacomat, mesh_->d_is_inf_elem,
        grad_phi_, 0, mesh_->nelmnts, gpu::GPU_MODE);
}

/**
 * @brief run step `it` of the coupled simulation, as SIMU_TYPE and param.SAVE_STATE ask for
 *
 * See AcousticSolver::iterate_time(). The sub-solvers cannot replay on their own, since
 * the coupling lives here, so the segment loop of a CKPOINTING run is here too.
 */
void GASISolver::iterate_time(int it, bool interp_seismograms)
{
    const SolverConfig &param = *param_;
    const bool backward = SIMU_TYPE == 'C' && param.SAVE_STATE == CheckpointOption::BACKWARD;

    if(param.TIME_SCHEME != TimeSchemeOption::NEWMARK) {
        mpi::abort("GASISolver: only the Newmark scheme is implemented so far.\n");
    }

    if(SIMU_TYPE == 'C' && !backward) {
        this->reconstruct_step_(it);
        return;
    }

    if(backward) {
        acsol->read_state(it);
        elsol->read_state(it);
    }

    // a checkpoint is the state BEFORE the segment that starts at this step
    if(SIMU_TYPE == 'F' && param.SAVE_STATE == CheckpointOption::CKPOINTING &&
       it % param.NT_SAMP == 0) {
        acsol->write_checkpoint();
        elsol->write_checkpoint();
        this->write_checkpoint_();
    }

    this->advance_step(it);

    if(interp_seismograms && SIMU_TYPE == 'F') {
        acsol->compute_seismograms(it);
        elsol->compute_seismograms(it);
    }
    if(SIMU_TYPE == 'F') {
        acsol->write_state(it);
        elsol->write_state(it);
        this->write_state(it);
    }
}

/**
 * @brief SIMU_TYPE 'C' for SUBSAMPLE (read) and CKPOINTING (replay on entering a segment)
 *
 * w is this solver's own state and is not in acsol/elsol's records, so it has to be
 * restored alongside them or the replay would keep whatever w happened to be in memory.
 */
void GASISolver::reconstruct_step_(int it)
{
    const SolverConfig &param = *param_;
    if(param.SAVE_STATE == CheckpointOption::SUBSAMPLE) {
        this->read_state(it);
        acsol->read_state(it);
        elsol->read_state(it);
        return;
    }

    // reverse-walk step it stands for forward step f. Segment k runs forward steps
    // k*NT_SAMP .. min((k+1)*NT_SAMP,nt)-1 from the state saved before its first step,
    // so it is replayed on reaching its last step, and f is row f % NT_SAMP of it
    const int f = param.nt - 1 - it;
    if(f == param.nt - 1 || (f + 1) % param.NT_SAMP == 0) {
        acsol->read_checkpoint();
        elsol->read_checkpoint();
        this->read_checkpoint_();
        // segment 0 starts at window 0, which later segments have replaced
        if(f < param.NT_SAMP) {
            acsol->stf_window(0);
            elsol->stf_window(0);
        }
        for(int s = f / param.NT_SAMP * param.NT_SAMP; s <= f; ++s) {
            this->advance_step(s);
            acsol->store_ckpt_row(s % param.NT_SAMP);
            elsol->store_ckpt_row(s % param.NT_SAMP);
        }
    }
    acsol->load_ckpt_row(f % param.NT_SAMP);
    elsol->load_ckpt_row(f % param.NT_SAMP);
}

/**
 * @brief advance one coupled step (Newmark beta=0, gamma=1/2).
 *
 * Mirrors ASISolver's mechanical step (fluid chi + solid s + fluid-solid
 * interface) and inserts the gravity pieces of Elasto_Gravity.pdf section 7.3:
 * solve the perturbation potential after the fluid acceleration, then add the
 * solid prestress/gravity loads before the solid mass solve, followed by the
 * mass-lumped Coriolis block inverse.
 */
void GASISolver::advance_step(int it)
{
    // step it: forward at sample it_begin + it; a backward walk steps forward state
    // f = nt-1-it back to f-1 with -dt, so its forces are at sample f-1
    const bool backward = SIMU_TYPE == 'C' && param_->SAVE_STATE == CheckpointOption::BACKWARD;
    const Real dt = backward ? -dt_ : dt_;
    const Real t = t0_ + (param_->it_begin + (backward ? param_->nt - 2 - it : it)) * dt_;

    // the source windows of the next NT_STF steps; the first is loaded by initialize()
    if(it % param_->NT_STF == 0 && it >= param_->NT_STF) {
        acsol->stf_window(it);
        elsol->stf_window(it);
    }
    using namespace constants;

    auto &coupl = mesh_->coupling_surfaces.at("acoustic_elastic");

    // empty PML placeholders: the globe meshes carry no absorbing layer, so the
    // coupling kernels run their ENABLE_PML == false branch
    const View<const int,1>  empty_i;
    const View<const Real,3> empty_cr3;
    const View<Real,4>       empty_w4;
    const View<Real,3>       empty_w3;
    const View<Real,2>       empty_w2;

    acsol->bc_ptr->read();
    elsol->bc_ptr->read();

    // step 1: predict chi, s and the auxiliary field w (Newmark predictor, which
    // folds the old acceleration's half-kick into w_dot and advances w)
    acsol->newmark_update(0,dt);
    elsol->newmark_update(0,dt);
    if(gravsol->enabled()) {
        w_nk->update(0, dt);
    }

    // fluid internal forces and the solid->fluid interface flux
    acsol->compute_forces(t,true);
    kernels::add_coupling_forces_el2ac(
        SIMU_TYPE,
        coupl.d_face_ielem2, coupl.d_gll_nodes2, coupl.d_norm, coupl.d_jacoSFw,
        mesh_->d_conn, elsol->dof_lookup, acsol->dof_lookup,
        {}, {}, {}, 0,
        mesh_->ENABLE_PML, empty_i, empty_cr3, empty_cr3,
        elsol->displ, empty_i, empty_w4,
        empty_w4, empty_w4, empty_w3, acsol->ddchi,
        false, gpu::GPU_MODE);

    // The u-half of the fluid scalar equation (Eq. 95). It has to be added
    // before exchange_send() so its contribution on MPI-shared fluid dofs is
    // assembled with the rest of the acoustic force.
    if(gravsol->enabled()) {
        const int fo = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)].start_index;
        kernels::add_fluid_chi_u_force(
            w, gravsol->rho_elements(), acsol->conn,
            mesh_->d_jacodet, mesh_->d_jacomat,
            acsol->ddchi, 0, acsol->nspec, fo, gpu::GPU_MODE);
    }

    acsol->exchange_send();
    elsol->compute_forces(t,true);
    acsol->compute_forces(t,false);
    acsol->exchange_recv();

    // step 2: chi_ddot, chi_dot (invert_mass_matrix forms chi_ddot)
    acsol->invert_mass_matrix();

    // step 3: quasi-static perturbation potential phi
    if(gravsol->enabled()) {
        this->solve_dynamic_potential();
    }

    // step 3b: auxiliary-field gravity force (Eq. 96), mass-lumped update of w
    // with the mass-lumped 3x3 Coriolis inverse (Eq. 115/136)
    if(gravsol->enabled()) {
        detail::fill(w_rhs, 0.0, gpu::stream_compute);
        const auto &fb = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)];
        const int fo = fb.start_index;

        // w_rhs is an assembled SEM force: a dof shared between ranks holds only
        // this rank's partial sum until the halo adds the neighbours' in.
        //
        // Assembled in two phases like every other force in this loop: the
        // elements touching an MPI boundary first, then the exchange is posted
        // and the interior elements are integrated while it is in flight. The
        // acoustic batch is laid out [reg_mpi][pml_mpi][reg_inner][pml_inner],
        // so the split is one contiguous cut, and element 0 of the acoustic
        // numbering is mesh element fb.start_index.
        const int n_mpi   = fb.cnt_reg_mpi + fb.cnt_pml_mpi;
        const int n_inner = fb.cnt_reg_inner + fb.cnt_pml_inner;
        View<const Real,2> w_rhs_c(w_rhs.data_handle(), acsol->ndof, NDIM);

        // Eq. (96) keeps its own fluid-side n.GammaF interface trace, with the
        // opposite sign to the solid one (the fluid outward normal is +n). It
        // is a face loop rather than an element loop, so it goes in before the
        // phase split: a coupling face can carry MPI-shared dofs, and those
        // must hold their full local sum before async_send packs them. Inner
        // elements have no shared dofs by construction, so nothing this adds
        // can land in the phase-1 region.
        kernels::add_interface_gravity_force_ac2ac(
            coupl.d_face_ielem1, coupl.d_gll_nodes1, coupl.d_norm, coupl.d_jacoSFw,
            acsol->conn, fluid_q_, gravsol->gravity(), mesh_->d_conn,
            w_rhs, fo, coupl.nfaces, gpu::GPU_MODE);

        for(int iphase = 0; iphase < 2; iphase ++) {
            const int istart = (iphase == 0) ? 0     : n_mpi;
            const int nused  = (iphase == 0) ? n_mpi : n_inner;
            if(nused > 0) {
                kernels::add_aux_fluid_gravity_force(
                    fluid_q_, gravsol->rho_elements(), gravsol->gravity(),
                    gravsol->gravity_gradient(), grad_phi_,
                    acsol->conn, mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat,
                    w_rhs, istart, nused, fo, gpu::GPU_MODE);

                // explicit Coriolis pair -C_uchi chi_dot - C_uu u_dot of
                // Eq. (115), acting on the PREDICTOR velocities;
                // apply_coriolis_block_inverse below supplies only the
                // implicit (M + dt/2 C)^-1 half.
                kernels::add_aux_coriolis_force(
                    acsol->dchi, w_dot, gravsol->omega(), acsol->conn,
                    mesh_->d_jacodet, mesh_->d_jacomat, mesh_->d_is_inf_elem,
                    w_rhs, istart, nused, fo, gpu::GPU_MODE);
            }
            if(iphase == 0) w_halo_->async_send(w_rhs_c);
        }
        w_halo_->async_update(w_rhs);

        // w_ddot = w_rhs * w_massinv, elementwise over the flattened (ndof,NDIM)
        const int64_t wn = (int64_t)acsol->ndof * NDIM;
        kernels::spmat_hadamard(View<const Real,1>(w_rhs.data_handle(), wn),
                                View<const Real,1>(w_massinv.data_handle(), wn),
                                View<Real,1>(w_ddot.data_handle(), wn),
                                gpu::GPU_MODE);
        kernels::apply_coriolis_block_inverse(w_ddot, gravsol->omega(), dt, gpu::GPU_MODE);

        // Newmark corrector: w_dot += dt/2 * w_ddot (the old half-kick is
        // already in w_dot from the predictor)
        w_nk->update(1, dt);
    }

    // fluid->solid interface traction
    kernels::add_coupling_forces_ac2el(
        SIMU_TYPE,
        coupl.d_face_ielem1, coupl.d_gll_nodes1, coupl.d_norm, coupl.d_jacoSFw,
        mesh_->d_conn, elsol->dof_lookup, acsol->dof_lookup,
        {}, {}, {}, 0,
        mesh_->ENABLE_PML, empty_i, empty_cr3, empty_cr3,
        acsol->ddchi, empty_i, empty_w4,
        empty_w3, empty_w3, empty_w2, elsol->accel,
        false, gpu::GPU_MODE);

    // Solid gravity: prestress GammaS + Gamma_p,S + rho s.H - rho grad(phi).
    // Every one of these terms contributes to elsol->accel, and the halo exchange
    // is what sums those contributions on MPI-shared nodes, so whatever touches a
    // shared node has to happen BEFORE exchange_send(). Applying it after
    // exchange_recv() drops the neighbours' share on every shared solid node,
    // which is invisible at NP=1. Interior elements have no shared nodes, so they
    // are integrated while the exchange is in flight, like compute_forces(t,false).
    //
    // The solid batch is laid out [reg_mpi][pml_mpi][reg_inner][pml_inner], so the
    // split is one contiguous cut.
    const auto &sb = mesh_->material_batches[static_cast<int>(MaterialType::SOLID)];
    const int solid_offset = sb.start_index;
    const int s_mpi   = sb.cnt_reg_mpi + sb.cnt_pml_mpi;
    const int s_inner = sb.cnt_reg_inner + sb.cnt_pml_inner;

    auto add_solid_gravity = [&](int istart, int nused) {
        // Eq. (93): the rho s.H and -rho grad(phi) loads, then the ONE
        // gravity-prestress divergence, Gamma_p,S of Eq. (51)
        kernels::add_gravity_force_el(
            elsol->displ, gravsol->rho_elements(),
            gravsol->gravity_gradient(), grad_phi_,
            elsol->conn, mesh_->d_jacodet, elsol->accel,
            istart, nused, solid_offset, gpu::GPU_MODE);
        kernels::add_prestress_force_el(
            elsol->displ, gravsol->rho_elements(), grad_p0_, gravsol->gravity(),
            elsol->conn, mesh_->d_jacodet, mesh_->d_jacomat, elsol->accel,
            istart, nused, solid_offset, gpu::GPU_MODE);

        // explicit Coriolis -2 rho (Omega x s_dot) on the predictor velocity:
        // the -C_ss s_dot term of Eq. (114). The corrector solves
        // (M + dt/2 C) s_ddot = r, and apply_coriolis_block_inverse below is
        // only the (M + dt/2 C)^-1 factor -- r itself has to carry -C s_dot,
        // which is what this adds.
        kernels::add_coriolis_force_el(
            elsol->veloc, gravsol->rho_elements(), gravsol->omega(),
            elsol->conn, mesh_->d_jacodet, elsol->accel,
            istart, nused, solid_offset, gpu::GPU_MODE);
    };

    if(gravsol->enabled()) {
        // fluid-solid interface gravity traction (Eq. 94). A face loop rather
        // than an element loop, so it goes in before the phase split.
        kernels::add_interface_gravity_force_ac2el(
            coupl.d_face_ielem1, coupl.d_gll_nodes1, coupl.d_norm, coupl.d_jacoSFw,
            mesh_->d_conn, elsol->dof_lookup,
            fluid_q_, gravsol->gravity(), elsol->accel,
            mesh_->material_batches[static_cast<int>(MaterialType::FLUID)].start_index,
            coupl.nfaces, gpu::GPU_MODE);

        add_solid_gravity(0, s_mpi);
    }

    elsol->exchange_send();
    elsol->compute_forces(t,false);
    if(gravsol->enabled()) {
        add_solid_gravity(s_mpi, s_inner);
    }
    elsol->exchange_recv();

    // step 5: solid acceleration, then the mass-lumped Coriolis inverse
    elsol->invert_mass_matrix();
    if(gravsol->enabled()) {
        kernels::apply_coriolis_block_inverse(
            elsol->accel, gravsol->omega(), dt, gpu::GPU_MODE);
    }

    // step 6: correct velocities
    acsol->newmark_update(1,dt);
    elsol->newmark_update(1,dt);

    acsol->apply_sponge_taper();
    elsol->apply_sponge_taper();
}

void GASISolver::forward_simulation()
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
        this->iterate_time(it, true);

        if(it == nt-1 || (it + 1) % param.NT_SEISMO == 0) {
            this->write_seismograms(it);
        }
        if(param.SAVE_SNAPSHOT && ((it + 1) % param.NT_SNAP == 0 || it == nt-1)) {
            this->write_snapshot(it);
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
