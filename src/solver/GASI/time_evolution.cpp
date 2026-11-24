#include "solver/GASI/GASI.hpp"
#include "share/io/IO.hpp"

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
 * Source (Elasto_Gravity.pdf Eqs. 93, 135):
 *   r_phi = -4 pi G int [ rho s + (grad(chi) + u) ] . grad(psi) dV,
 * with rho s on the solid batch and q = grad(chi) + u on the fluid batch. The
 * potential is solved with a warm start from the previous step and its gradient
 * (grad_phi_) is what the solid and auxiliary forces consume. fluid_q_ is the
 * element-wise q_{n+1} = grad(chi) + u, kept for the auxiliary acceleration and
 * the fluid receivers.
 */
void GASISolver::solve_dynamic_potential()
{
    using namespace constants;

    const auto rho = gravsol->rho_elements();
    const auto &fb = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)];
    const auto &sb = mesh_->material_batches[static_cast<int>(MaterialType::SOLID)];
    const int fo = fb.start_index;
    const int so = sb.start_index;

    // fluid displacement is s = rho^-1 (grad(chi) + u); grad(chi) = rho * displ.
    // fluid_q_ is the fluid source, and the auxiliary acceleration reuses it.
    // The adjoint (Eq. 144) has rho_F mu in its place, and elsol->displ is lam:
    // the same assembly then gives K_phi psi~ = C_s_phi^T lam + C_u_phi^T mu with
    // psi~ = 4 pi G psi, whose loads are the forward ones with phi -> psi~.
    if(SIMU_TYPE == 'A') {
        kernels::gasi_fluid_source(rho, w, zero_aux_, fluid_q_,
                                   fo, acsol->nspec, gpu::GPU_MODE);
    }
    else {
        kernels::gasi_fluid_source(rho, acsol->displ, w, fluid_q_,
                                   fo, acsol->nspec, gpu::GPU_MODE);
    }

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
        this->compute_seismograms(it);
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
 * restored alongside them or the replay would keep whatever w happened to be in memory:
 * SUBSAMPLE reads it at the samples, CKPOINTING restores it before the segment and keeps
 * its rows (w_ckpt_) like the sub-solvers keep theirs.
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
        // the boundary files restart at the segment's first step
        acsol->bc_ptr->seek(f / param.NT_SAMP * param.NT_SAMP);
        elsol->bc_ptr->seek(f / param.NT_SAMP * param.NT_SAMP);
        for(int s = f / param.NT_SAMP * param.NT_SAMP; s <= f; ++s) {
            this->advance_step(s);
            acsol->store_ckpt_row(s % param.NT_SAMP);
            elsol->store_ckpt_row(s % param.NT_SAMP);
            if(w_ckpt_.size() > 0) {
                detail::deep_copy(View(w_ckpt_.data_handle() + (s % param.NT_SAMP) * w.size(), w.size()),
                                  View(w.data_handle(), w.size()));
            }
        }
    }
    acsol->load_ckpt_row(f % param.NT_SAMP);
    elsol->load_ckpt_row(f % param.NT_SAMP);
    if(w_ckpt_.size() > 0) {
        detail::deep_copy(View(w.data_handle(), w.size()),
                          View(w_ckpt_.data_handle() + (f % param.NT_SAMP) * w.size(), w.size()));
    }
}

/**
 * @brief advance one coupled step (Newmark beta=0, gamma=1/2).
 *
 * Elasto_Gravity.pdf section 8.2, Eqs. (139)-(142), on ASISolver's mechanical
 * step: predict s, chi, u; chi_ddot_{n+1} from the new positions (with the
 * gravity terms of Eq. 91); phi_{n+1}; the node-local u acceleration with the
 * CORRECTED chi_dot_{n+1}; the solid acceleration with its gravity loads and the
 * Sigma_FS traction chi_ddot n - rho_F (n.s) g; the mass-lumped Coriolis
 * inverse; then the velocity correctors.
 */
void GASISolver::advance_step(int it)
{
    if(SIMU_TYPE == 'A') {
        this->advance_adjoint_step_(it);
        return;
    }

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

    auto &coupl = mesh_->coupling_surfaces.at(IO::FLUID_SOLID);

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

    // The gravity part of the fluid scalar equation (Eq. 91): the u half of
    // int rho^-1 q.grad(psi) and -int kappa^-1 (q.g) psi. It has to be added
    // before exchange_send() so its contribution on MPI-shared fluid dofs is
    // assembled with the rest of the acoustic force.
    if(gravsol->enabled()) {
        const int fo = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)].start_index;
        kernels::add_fluid_scalar_gravity_force(
            acsol->chi, w, gravsol->rho_elements(), kg_, acsol->conn,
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

    // step 3b: node-local acceleration of the element-local auxiliary field
    // (Eqs. 92, 141-143). dchi still holds the predictor here, so the kernel
    // forms the corrected chi_dot_{n+1} = dchi + dt/2 chi_ddot_{n+1} itself.
    // No assembly: u has no spatial derivative in its own equation.
    if(gravsol->enabled()) {
        const int fo = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)].start_index;
        kernels::gasi_aux_acceleration(
            acsol->dchi, acsol->ddchi, Real(0.5) * dt, w_dot, fluid_q_, kg_, A_,
            gravsol->rho_elements(), gravsol->gravity(), grad_phi_,
            acsol->conn, mesh_->d_conn, mesh_->d_jacomat,
            gravsol->omega(), dt, w_ddot, fo, acsol->nspec, gpu::GPU_MODE);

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
        // Eq. (90): the rho s.H and -rho grad(phi) loads, then the ONE
        // gravity-prestress divergence, Gamma_p,S of Eq. (51)
        kernels::add_gravity_force_el(
            elsol->displ, gravsol->rho_elements(),
            gravsol->gravity_gradient(), grad_phi_,
            elsol->conn, mesh_->d_jacodet, elsol->accel,
            istart, nused, solid_offset, gpu::GPU_MODE);
        kernels::add_prestress_force_el(
            elsol->displ, gravsol->rho_elements(), grad_p0_, gravsol->gravity(),
            elsol->conn, mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat, elsol->accel,
            istart, nused, solid_offset, gpu::GPU_MODE);

        // explicit Coriolis -2 rho (Omega x s_dot) on the predictor velocity:
        // the -C_ss v* term of Eq. (141). The corrector solves
        // (M + dt/2 C) s_ddot = r, and apply_coriolis_block_inverse below is
        // only the (M + dt/2 C)^-1 factor -- r itself has to carry -C s_dot,
        // which is what this adds.
        kernels::add_coriolis_force_el(
            elsol->veloc, gravsol->rho_elements(), gravsol->omega(),
            elsol->conn, mesh_->d_jacodet, elsol->accel,
            istart, nused, solid_offset, gpu::GPU_MODE);
    };

    if(gravsol->enabled()) {
        // the gravity half of the Sigma_FS traction, -rho_F (n.s) g of Eq. (90).
        // A face loop rather than an element loop, so it goes in before the
        // phase split.
        kernels::add_interface_gravity_force_ac2el(
            coupl.d_face_ielem1, coupl.d_gll_nodes1, coupl.d_norm, coupl.d_jacoSFw,
            mesh_->d_conn, elsol->dof_lookup, elsol->displ,
            gravsol->rho_elements(), gravsol->gravity(), elsol->accel,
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

/**
 * @brief one step of the reversed continuous adjoint, Elasto_Gravity.pdf
 *        Eqs. (144)-(146), with the forward Newmark (beta = 0, gamma = 1/2)
 *
 * The fields of this 'A' solver are the code's adjoint ones, the negatives of
 * the PDF's multipliers (the sign of AcousticKernel / ElasticKernel, set by the
 * adjoint sources misfit.py writes): elsol->displ = lam, acsol->chi = eta,
 * w = mu. Every block is the transpose of the forward one above
 * (tests/unit_tests/gravity_poisson.cpp, GasiAdjoint), in the order
 *
 *   1. predict lam, eta, mu;
 *   2. psi~ from rho lam and rho_F mu (144);
 *   3. lam_ddot: elastic stiffness, the eta n traction (ASI's adjoint ac2el),
 *      the transposed prestress b_S, rho s.H (symmetric), -rho grad(psi~), the
 *      transposed Sigma_FS gravity rho_F (g.lam) n, Coriolis with -Omega (145);
 *   4. mu_ddot node-local (145) and the u part of the pressure receivers; then
 *      the mu_dot corrector, since (146) needs the corrected mu_dot;
 *   5. eta_ddot: acoustic stiffness and adjoint source, -n.lam_ddot (ASI's
 *      adjoint el2ac), the gravity transposes and the chi part of the pressure
 *      receivers (146);
 *   6. correct lam_dot and eta_dot.
 *
 * Without gravity it is exactly ASISolver's adjoint step. Newmark only, no PML
 * (the globe meshes have none), CPU only with gravity.
 */
void GASISolver::advance_adjoint_step_(int it)
{
    using namespace constants;
    const Real dt = dt_;
    const Real t = t0_ + (param_->it_begin + it) * dt_;
    const bool grav = gravsol->enabled();

    if(it % param_->NT_STF == 0 && it >= param_->NT_STF) {
        acsol->stf_window(it);
        elsol->stf_window(it);
    }

    auto &coupl = mesh_->coupling_surfaces.at(IO::FLUID_SOLID);
    const View<const int,1>  empty_i;
    const View<const Real,3> empty_cr3;
    const View<Real,4>       empty_w4;
    const View<Real,3>       empty_w3;
    const View<Real,2>       empty_w2;
    const int fo = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)].start_index;
    const auto rho = gravsol->rho_elements();

    acsol->bc_ptr->read();
    elsol->bc_ptr->read();

    // 1. predictors
    acsol->newmark_update(0,dt);
    elsol->newmark_update(0,dt);
    if(grav) w_nk->update(0, dt);

    // 2. the adjoint potential psi~ = 4 pi G psi, into grad_phi_
    if(grav) this->solve_dynamic_potential();

    // this step's pressure residuals r, for the q.g receiver loads
    View<const Real,1> r_now(adj_r_step_.data(), adj_r_step_.size());
    if(grav) {
        for(size_t ir = 0; ir < adj_r_step_.size(); ++ir) adj_r_step_[ir] = h_adj_r_(ir, it);
    }

    // 3. the solid: C_chi_s^T eta is ASI's adjoint ac2el with p = eta
    elsol->compute_forces(t,true);
    kernels::add_coupling_forces_ac2el(
        SIMU_TYPE,
        coupl.d_face_ielem2, coupl.d_gll_nodes2, coupl.d_norm, coupl.d_jacoSFw,
        mesh_->d_conn, elsol->dof_lookup, acsol->dof_lookup,
        {}, {}, {}, 0,
        mesh_->ENABLE_PML, empty_i, empty_cr3, empty_cr3,
        acsol->chi, empty_i, empty_w4,
        empty_w3, empty_w3, empty_w2, elsol->accel,
        false, gpu::GPU_MODE);

    const auto &sb = mesh_->material_batches[static_cast<int>(MaterialType::SOLID)];
    const int solid_offset = sb.start_index;
    const int s_mpi   = sb.cnt_reg_mpi + sb.cnt_pml_mpi;
    const int s_inner = sb.cnt_reg_inner + sb.cnt_pml_inner;
    const Real *Om = gravsol->omega();
    const Real Om_adj[3] = {-Om[0], -Om[1], -Om[2]};

    auto add_solid_gravity = [&](int istart, int nused) {
        // rho s.H is symmetric; -rho grad(psi~) is C_phi_s^T psi
        kernels::add_gravity_force_el(
            elsol->displ, rho, gravsol->gravity_gradient(), grad_phi_,
            elsol->conn, mesh_->d_jacodet, elsol->accel,
            istart, nused, solid_offset, gpu::GPU_MODE);
        kernels::add_prestress_force_el_adjoint(
            elsol->displ, rho, grad_p0_, gravsol->gravity(),
            elsol->conn, mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat, elsol->accel,
            istart, nused, solid_offset, gpu::GPU_MODE);
        // -C_ss^T v* = the forward load with -Omega
        kernels::add_coriolis_force_el(
            elsol->veloc, rho, Om_adj, elsol->conn, mesh_->d_jacodet, elsol->accel,
            istart, nused, solid_offset, gpu::GPU_MODE);
    };

    if(grav) {
        kernels::add_interface_gravity_force_ac2el_adjoint(
            coupl.d_face_ielem1, coupl.d_gll_nodes1, coupl.d_norm, coupl.d_jacoSFw,
            mesh_->d_conn, elsol->dof_lookup, elsol->displ, rho, gravsol->gravity(),
            elsol->accel, coupl.nfaces, gpu::GPU_MODE);
        add_solid_gravity(0, s_mpi);
    }
    elsol->exchange_send();
    elsol->compute_forces(t,false);
    if(grav) add_solid_gravity(s_mpi, s_inner);
    elsol->exchange_recv();
    elsol->invert_mass_matrix();
    if(grav) kernels::apply_coriolis_block_inverse(elsol->accel, Om_adj, dt, gpu::GPU_MODE);

    // 4. mu_ddot, node-local, then mu_dot
    if(grav) {
        kernels::gasi_aux_adjoint_acceleration(
            acsol->chi, w_dot, w, kg_, A_, rho, gravsol->gravity(), grad_phi_,
            acsol->conn, mesh_->d_conn, mesh_->d_jacomat, Om, dt, w_ddot,
            fo, acsol->nspec, gpu::GPU_MODE);
        kernels::gasi_adjoint_pressure_load(
            r_now, acsol->recv_elemnts, acsol->recv_terms, gravsol->gravity(),
            acsol->conn, mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat, Om, dt,
            View<Real,1>(), w_ddot, fo, gpu::GPU_MODE);
        w_nk->update(1, dt);
    }

    // 5. the scalar: C_s_chi^T lam_ddot is ASI's adjoint el2ac with the solid
    // acceleration; the gravity transposes read the corrected mu_dot
    acsol->compute_forces(t,true);
    kernels::add_coupling_forces_el2ac(
        SIMU_TYPE,
        coupl.d_face_ielem1, coupl.d_gll_nodes1, coupl.d_norm, coupl.d_jacoSFw,
        mesh_->d_conn, elsol->dof_lookup, acsol->dof_lookup,
        {}, {}, {}, 0,
        mesh_->ENABLE_PML, empty_i, empty_cr3, empty_cr3,
        elsol->accel, empty_i, empty_w4,
        empty_w4, empty_w4, empty_w3, acsol->ddchi,
        false, gpu::GPU_MODE);
    if(grav) {
        kernels::add_fluid_scalar_gravity_force_adjoint(
            acsol->chi, w, w_dot, w_ddot, rho, kg_, A_, gravsol->gravity(), grad_phi_, Om,
            acsol->conn, mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat,
            acsol->ddchi, 0, acsol->nspec, fo, gpu::GPU_MODE);
        kernels::gasi_adjoint_pressure_load(
            r_now, acsol->recv_elemnts, acsol->recv_terms, gravsol->gravity(),
            acsol->conn, mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat, Om, dt,
            acsol->ddchi, View<Real,3>(), fo, gpu::GPU_MODE);
    }
    acsol->exchange_send();
    acsol->compute_forces(t,false);
    acsol->exchange_recv();
    acsol->invert_mass_matrix();

    // 6. correctors
    acsol->newmark_update(1,dt);
    elsol->newmark_update(1,dt);

    acsol->apply_sponge_taper();
    elsol->apply_sponge_taper();
}

void GASISolver::run()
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
    if(SIMU_TYPE == 'F' && param_->SAVE_RESTART) {
        this -> write_restart();
    }
}

} // namespace WaveSem3D
