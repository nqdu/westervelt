#include "solver/TASI/TASI.hpp"

#include "kernels/spmat_blas.hpp"
#include "kernels/thermoelastic.hpp"
#include "kernels/utils.hpp"
#include "solver/heat/HeatSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/base.h>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace WaveSem3D
{

namespace {

// a field of the state as one flat vector, component-fastest for the solid: the
// layout of its block in the monolithic vector
template<std::size_t rank>
View<Real,1> flat(const View<Real,rank> &v)
{
    return View<Real,1>(v.data_handle(), v.size());
}

} // namespace

/** @brief the mesh's fluid-solid coupling surface, or null when there is none */
const CouplingFaces *TASISolver::coupling_faces_() const
{
    const auto it = mesh_->coupling_surfaces.find(TASICouplingData::coupling_surface());
    return (acsol && it != mesh_->coupling_surfaces.end() && it->second.nfaces > 0)
        ? &it->second : nullptr;
}

/**
 * @brief write the unknowns' prescribed values into the constrained dofs of `v`
 *
 * Called between the prediction and the update, when the state holds the predictors.
 * The unknown of a mechanical dof is its correction U^{n+1} - U*, so its value is
 * g - U*, with g = 0 at fixed dofs and the Dirichlet value g(t_{n+1}) at Dirichlet
 * dofs. The forward temperature is solved for its increment, so its value is
 * g - Theta^n; the adjoint's thermal unknown is a rate, 0. An 'A' run has fixed dofs only,
 * where every field and every predictor is zero, so all its values are 0 and the
 * same formulas hold for its unknowns. Fixed and Dirichlet dofs are disjoint
 * (BCManager::fixed_bc_nodes holds no Dirichlet node outside an adjoint run), so the
 * order does not matter.
 *
 * On the right-hand side this is exactly what the solve needs, because
 * SpMatOpTASI makes those rows identity rows: x_c = rhs_c. On the solution
 * it only cleans up the GMRES residual left at those dofs.
 */
void TASISolver::apply_constraints_(View<Real,1> v)
{
    using constants::NDIM;
    const auto &A = *spmat_ptr_;

    auto correction = [&](BCManager &bc, View<const int,2> conn, View<Real,1> pred,
                          int64_t offset, int ncomp) {
        const int64_t n = (int64_t)pred.size();
        View<Real,1> w(bar_.data_handle() + offset, n);
        View<Real,2> w2(w.data_handle(), n / ncomp, ncomp);
        detail::deep_copy(w, pred, gpu::stream_compute);
        bc.apply_fixed(w2, conn);
        bc.apply_dirichlet(w2, conn, 0);
        kernels::spmat_axpy(-1.0, pred, w, gpu::GPU_MODE);
        bc.apply_identity(w2, View<Real,2>(v.data_handle() + offset, n / ncomp, ncomp));
    };

    if(elsol->bc_ptr) correction(*elsol->bc_ptr, elsol->conn, flat(elsol->displ), 0, NDIM);
    if(acsol && acsol->bc_ptr) {
        correction(*acsol->bc_ptr, acsol->conn, acsol->chi, A.offset_x(), 1);
    }
    if(htsol->bc() && SIMU_TYPE != 'A') {
        correction(*htsol->bc(), htsol->conn, htsol->theta, A.offset_t(), 1);
    }
    else if(htsol->bc()) {
        View<Real,2> vt(v.data_handle() + A.offset_t(), A.size_t(), 1);
        htsol->bc()->apply_fixed(vt, htsol->conn);
        htsol->bc()->apply_dirichlet(vt, htsol->conn, 0);
    }
}

/**
 * @brief impose the fixed and Dirichlet values on the sub-solvers' own state
 *
 * Every array of the state, not only the unknowns the solve produces: the rates
 * are recovered from the solved field by the Newmark and Crank-Nicolson updates,
 * so without this a constrained dof could carry a nonzero velocity or
 * acceleration. Each field takes the Dirichlet data of its own derivative order,
 * as the explicit solvers do -- u/chi/theta order 0, v/dchi order 1, a/ddchi
 * order 2 -- and fixed dofs are zeroed in all of them. The forward thermal row
 * carries no temperature rate (zdot_ is not one, and is only read by the free
 * rows), the adjoint's E. is zeroed with E.
 */
void TASISolver::apply_state_constraints_()
{
    using constants::NDIM;

    if(elsol->bc_ptr) {
        auto &bc = *elsol->bc_ptr;
        const auto &conn = elsol->conn;
        bc.apply_fixed(elsol->displ, conn);  bc.apply_dirichlet(elsol->displ, conn, 0);
        bc.apply_fixed(elsol->veloc, conn);  bc.apply_dirichlet(elsol->veloc, conn, 1);
        bc.apply_fixed(elsol->accel, conn);  bc.apply_dirichlet(elsol->accel, conn, 2);
    }
    if(acsol && acsol->bc_ptr) {
        auto &bc = *acsol->bc_ptr;
        const auto &conn = acsol->conn;
        const int64_t n = acsol->ndof;
        View<Real,2> chi  (acsol->chi.data_handle(),   n, 1);
        View<Real,2> dchi (acsol->dchi.data_handle(),  n, 1);
        View<Real,2> ddchi(acsol->ddchi.data_handle(), n, 1);
        bc.apply_fixed(chi, conn);    bc.apply_dirichlet(chi, conn, 0);
        bc.apply_fixed(dchi, conn);   bc.apply_dirichlet(dchi, conn, 1);
        bc.apply_fixed(ddchi, conn);  bc.apply_dirichlet(ddchi, conn, 2);
    }
    if(htsol->bc()) {
        auto &bc = *htsol->bc();
        const auto &conn = htsol->conn;
        const int64_t n = htsol->ndof;
        View<Real,2> theta(htsol->theta.data_handle(), n, 1);
        bc.apply_fixed(theta, conn);  bc.apply_dirichlet(theta, conn, 0);
        // the adjoint's thermal rate; an 'A' run has no Dirichlet data, its
        // Dirichlet surfaces are fixed ones (BCManager)
        if(SIMU_TYPE == 'A') {
            bc.apply_fixed(View<Real,2>(eta_dot_.data_handle(), n, 1), conn);
        }
    }
}

/**
 * @brief the right-hand side (44) of the step, into rhs_
 *
 * The unknowns are the corrections q A_u, q A_chi and the increment Theta^{n+1} -
 * Theta^n, and the thermal row is multiplied by b0 = 2/dt with its stored rate
 * Z. = F - K Theta (see zdot_):
 *
 *     u:     F_u - Ks U* + Cs Theta^n
 *     chi:   F_chi + Q^T U* - Kf X* - Bf Theta^n
 *     theta: F_theta + Z.^n - Kth Theta^n + b0 D A_chi^n - b0 Hs (U* - U^n)
 *
 * Hs = T0 Cs^T, D = T0 Bf^T. The Theta^n terms are the operator's temperature
 * column applied to Theta^n, moved to this side; its b0 C^ Theta^n cancels against
 * the time derivative and is never formed. Solving for Theta^{n+1} itself put that
 * term on this side, so the solver's tolerance, relative to it, let an error of the
 * size of the temperature, not of its change, into every step, and it added up.
 * On entry displ and chi hold the predictors U*, X*, accel and ddchi still the
 * accelerations at t_n, and the solid block of hat_ the increment U* - U^n.
 *
 * Two kinds of term meet here and they must not be mixed up:
 *
 *  - Element and face integrals -- the external loads, Q^T U*, the D and Hs terms --
 *    leave each rank holding a PARTIAL sum at every shared dof, so they are
 *    accumulated into rhs_ and assembled once at the end.
 *  - The stiffness products (apply_stiffness() assembles its output), the lumped
 *    mass term and Z.^n are already assembled, so they are added AFTER that
 *    exchange. Adding them before would multiply them by the number of sharing ranks.
 *
 * The element integrals run in two batches, MPI boundary then interior, so the
 * exchange of the first overlaps the assembly of the second.
 *
 * @param t time the external loads are sampled at
 */
void TASISolver::assemble_rhs_(Real t)
{
    using namespace constants;
    const auto &A = *spmat_ptr_;
    const int64_t nu = A.size_u(), nx = A.size_x(), nt = A.size_t();
    const bool gpu = gpu::GPU_MODE;
    const Real b0 = cn_.b0;

    detail::fill(rhs_, 0.0, gpu::stream_compute);

    Real *r = rhs_.data_handle(), *bar = bar_.data_handle();
    View<Real,2> ru2(r, nu / NDIM, NDIM);
    View<Real,1> rx (r + A.offset_x(), nx);
    View<Real,1> rt (r + A.offset_t(), nt);

    // ---- external loads at t_{n+1} -----------------------------------------
    elsol->add_external_loads(t, ru2);
    htsol->add_external_loads(t, rt);
    if(acsol) acsol->add_external_loads(t, rx);

    // ---- Ks U* and Kf X* into bar_; they use the halos, so before rhs_'s exchange
    block_u_->apply_stiffness(flat(elsol->displ), View<Real,1>(bar, nu));
    if(acsol) block_x_->apply_stiffness(acsol->chi, View<Real,1>(bar + A.offset_x(), nx));

    // each field's own connectivity
    const View<const int,2> conn_el = elsol->conn;
    const View<const int,2> conn_ac = acsol ? View<const int,2>(acsol->conn) : View<const int,2>{};
    const View<const Real,2> du(hat_.data_handle(), nu / NDIM, NDIM);

    // material arrays for the coupling kernels; device mirrors
    const View<const Real,2> alpha_T = mat_heat_->d_xalpha_T;
    const View<const Real,2> kappa_s = mat_solid_->d_xkappa;
    const CouplingFaces *faces = this->coupling_faces_();

    for(int batch = 0; batch < 2; ++batch) {
        const int s0 = (batch == 0) ? 0 : nspec_el_mpi_;
        const int sn = (batch == 0) ? nspec_el_mpi_ : nspec_el_ - nspec_el_mpi_;

        // F_theta -= b0 Hs (U* - U^n) = b0 T0 Cs^T (U* - U^n); F_u += Cs Theta^n
        if(sn > 0) {
            kernels::add_strain_rate_heat_solid(
                du, conn_el, htsol->conn,
                mesh_->d_jacodet, mesh_->d_jacomat, kappa_s, alpha_T,
                -b0 * T0_, s0, sn, offset_el_, rt, gpu);
            kernels::add_thermal_stress_force(
                htsol->theta, htsol->conn, conn_el,
                mesh_->d_jacodet, mesh_->d_jacomat, kappa_s, alpha_T,
                Real(1), s0, sn, offset_el_, ru2, gpu);
        }

        // F_theta -= Kth Theta^n (the kernel carries the minus)
        accumulate_heat_stiffness(*mesh_, *mat_db_, htsol->enable_phys.data(),
                                  htsol->theta, rt, batch, gpu);

        // F_theta += b0 D A_chi^n = b0 T0 Bf^T A_chi^n; F_chi -= Bf Theta^n
        if(acsol) {
            const int f0 = (batch == 0) ? 0 : nspec_ac_mpi_;
            const int fn = (batch == 0) ? nspec_ac_mpi_ : nspec_ac_ - nspec_ac_mpi_;
            if(fn > 0) {
                kernels::add_thermo_acoustic_coupling_transpose(
                    acsol->ddchi, conn_ac, htsol->conn, mesh_->d_jacodet, alpha_T,
                    b0 * T0_, f0, fn, offset_ac_, rt, gpu);
                // F_chi -= Bf Theta^n
                kernels::add_thermo_acoustic_coupling(
                    htsol->theta, htsol->conn, conn_ac, mesh_->d_jacodet, alpha_T,
                    Real(-1), f0, fn, offset_ac_, rx, gpu);
            }
        }

        if(batch != 0) continue;

        // F_chi += Q^T U*, each field through its own side: X on side 1, the
        // fluid element, U on side 2, the solid one
        if(faces != nullptr) {
            kernels::add_interface_normal_gather(
                elsol->displ, faces->d_face_ielem1, faces->d_gll_nodes1,
                faces->d_face_ielem2, faces->d_gll_nodes2, faces->d_norm, faces->d_jacoSFw,
                conn_ac, offset_ac_, conn_el, offset_el_,
                View<const Real,2>{}, {}, 0, Real(1), rx, gpu);
        }

        // ---- start the exchange of everything assembled so far -------------
        if(elsol->halo_ptr) elsol->halo_ptr->async_send(ru2);
        if(acsol && acsol->halo_ptr) {
            acsol->halo_ptr->async_send(View<Real,2>(r + A.offset_x(), nx, 1));
        }
        if(htsol->halo()) {
            htsol->halo()->async_send(View<Real,2>(r + A.offset_t(), nt, 1));
        }
    }

    // ---- finish it ----------------------------------------------------------
    if(elsol->halo_ptr) elsol->halo_ptr->async_update(ru2);
    if(acsol && acsol->halo_ptr) {
        acsol->halo_ptr->async_update(View<Real,2>(r + A.offset_x(), nx, 1));
    }
    if(htsol->halo()) {
        htsol->halo()->async_update(View<Real,2>(r + A.offset_t(), nt, 1));
    }

    // ---- and now the already-assembled terms --------------------------------
    kernels::spmat_axpy(-1.0, View<const Real,1>(bar, nu + nx), View<Real,1>(r, nu + nx), gpu);

    // Z.^n
    kernels::spmat_axpy(1.0, zdot_, rt, gpu);
}

/**
 * @brief zdot_ = F_theta(t) - K_theta theta, assembled
 *
 * The rate of the heat storage Z after the step that ended at t, from the thermal
 * equation collocated there: Z. + K Theta = F (38). The same assembly as
 * HeatSolver::compute_forces, two batches with the exchange in between. The
 * values at constrained dofs are never read (their rows are identity rows).
 */
void TASISolver::thermal_rate_(Real t)
{
    View<Real,2> z2(zdot_.data_handle(), htsol->ndof, 1);
    detail::fill(zdot_, 0.0, gpu::stream_compute);
    accumulate_heat_stiffness(*mesh_, *mat_db_, htsol->enable_phys.data(),
                              htsol->theta, zdot_, 0, gpu::GPU_MODE);
    htsol->add_external_loads(t, zdot_);
    if(htsol->halo()) htsol->halo()->async_send(z2);
    accumulate_heat_stiffness(*mesh_, *mat_db_, htsol->enable_phys.data(),
                              htsol->theta, zdot_, 1, gpu::GPU_MODE);
    if(htsol->halo()) htsol->halo()->async_update(z2);
}

/**
 * @brief the right-hand side (91) of the adjoint step, into rhs_
 *
 * Reversed time, and the fields marched are minus the document's, so that the adjoint
 * sources keep the files' conventions. The unknowns are q Lambda.., M and E./b0, the
 * left-hand side the transposed operator (SpMatOpTASI, transpose):
 *
 *     u:     g_U     - Ks Lambda*
 *     chi:   a0 (Z* - r)
 *     theta: g_Theta + Cs^T Lambda* - Kth E*
 *
 * g_U, r and g_Theta are the sub-solvers' 'A' loads, r the pressure residual itself.
 * On entry displ, theta and z_ hold the predictors Lambda*, E* = E + E./b0 and Z*.
 * Same assembly rules as assemble_rhs_(); Z is a moment vector, already assembled.
 */
void TASISolver::assemble_adjoint_rhs_(Real t)
{
    using namespace constants;
    const auto &A = *spmat_ptr_;
    const int64_t nu = A.size_u(), nx = A.size_x(), nt = A.size_t();
    const bool gpu = gpu::GPU_MODE;

    detail::fill(rhs_, 0.0, gpu::stream_compute);

    Real *r = rhs_.data_handle(), *bar = bar_.data_handle();
    View<Real,2> ru2(r, nu / NDIM, NDIM);
    View<Real,1> rx (r + A.offset_x(), nx);
    View<Real,1> rt (r + A.offset_t(), nt);

    // ---- adjoint sources at this step --------------------------------------
    elsol->add_external_loads(t, ru2);
    htsol->add_external_loads(t, rt);
    if(acsol) {
        acsol->add_external_loads(t, rx);
        kernels::spmat_scal(-nk_.a0, rx, gpu);
    }

    // ---- Ks Lambda* and Kth E* into bar_, before rhs_'s exchange -------------
    block_u_->apply_stiffness(flat(elsol->displ), View<Real,1>(bar, nu));
    block_t_->apply_stiffness(htsol->theta, View<Real,1>(bar + A.offset_t(), nt));

    for(int batch = 0; batch < 2; ++batch) {
        const int s0 = (batch == 0) ? 0 : nspec_el_mpi_;
        const int sn = (batch == 0) ? nspec_el_mpi_ : nspec_el_ - nspec_el_mpi_;

        // F_theta += Cs^T Lambda*
        if(sn > 0) {
            kernels::add_strain_rate_heat_solid(
                elsol->displ, elsol->conn, htsol->conn,
                mesh_->d_jacodet, mesh_->d_jacomat, mat_solid_->d_xkappa, mat_heat_->d_xalpha_T,
                Real(1), s0, sn, offset_el_, rt, gpu);
        }

        if(batch != 0) continue;

        if(elsol->halo_ptr) elsol->halo_ptr->async_send(ru2);
        if(acsol && acsol->halo_ptr) {
            acsol->halo_ptr->async_send(View<Real,2>(r + A.offset_x(), nx, 1));
        }
        if(htsol->halo()) {
            htsol->halo()->async_send(View<Real,2>(r + A.offset_t(), nt, 1));
        }
    }

    if(elsol->halo_ptr) elsol->halo_ptr->async_update(ru2);
    if(acsol && acsol->halo_ptr) {
        acsol->halo_ptr->async_update(View<Real,2>(r + A.offset_x(), nx, 1));
    }
    if(htsol->halo()) {
        htsol->halo()->async_update(View<Real,2>(r + A.offset_t(), nt, 1));
    }

    // ---- the assembled terms -------------------------------------------------
    kernels::spmat_axpy(-1.0, View<const Real,1>(bar, nu), View<Real,1>(r, nu), gpu);
    kernels::spmat_axpy(-1.0, View<const Real,1>(bar + A.offset_t(), nt), rt, gpu);
    if(acsol) kernels::spmat_axpy(nk_.a0, z_, rx, gpu);
}

/**
 * @brief z_ddot_ = -Q^T Lambda.. - Kf M (85), assembled, from the solved fields
 */
void TASISolver::moment_acceleration_()
{
    const bool gpu = gpu::GPU_MODE;
    detail::fill(z_ddot_, 0.0, gpu::stream_compute);
    if(const CouplingFaces *faces = this->coupling_faces_()) {
        kernels::add_interface_normal_gather(
            elsol->accel, faces->d_face_ielem1, faces->d_gll_nodes1,
            faces->d_face_ielem2, faces->d_gll_nodes2, faces->d_norm, faces->d_jacoSFw,
            acsol->conn, offset_ac_, elsol->conn, offset_el_,
            View<const Real,2>{}, {}, 0, Real(-1), z_ddot_, gpu);
    }
    if(acsol->halo_ptr) {
        acsol->halo_ptr->sync_data(View<Real,2>(z_ddot_.data_handle(), acsol->ndof, 1));
    }
    View<Real,1> km(bar_.data_handle() + spmat_ptr_->offset_x(), acsol->ndof);
    block_x_->apply_stiffness(acsol->chi, km);
    kernels::spmat_axpy(-1.0, km, z_ddot_, gpu);
}


void TASISolver::iterate_time(int it, bool interp_seismograms)
{
    const SolverConfig &param = *param_;
    if(SIMU_TYPE == 'C') {
        this->reconstruct_step_(it);
        return;
    }
    if(SIMU_TYPE == 'A') {
        this->advance_adjoint_step_(it);
        return;
    }

    // a checkpoint is the state BEFORE the segment that starts at this step
    if(SIMU_TYPE == 'F' && param.SAVE_STATE == CheckpointOption::CKPOINTING &&
       it % param.NT_SAMP == 0) {
        elsol->write_checkpoint();
        if(acsol) acsol->write_checkpoint();
        this->write_checkpoint_();
    }

    this->advance_step_(it);

    if(interp_seismograms && SIMU_TYPE == 'F') {
        this->compute_seismograms(it);
    }
    if(SIMU_TYPE == 'F' && param.SAVE_STATE == CheckpointOption::SUBSAMPLE) {
        elsol->write_state(it);
        if(acsol) acsol->write_state(it);
        this->write_state_(it);
    }
}

/**
 * @brief SIMU_TYPE 'C' for SUBSAMPLE (read) and CKPOINTING (replay on entering a segment)
 *
 * See ElasticSolver::reconstruct_step_(). The sub-solvers cannot replay on their own,
 * since the step is this solver's, so the segment loop is here. The replay reproduces
 * the forward run's solves: each GMRES is warm-started from the state entering its
 * step, which the checkpoint restores, so it takes the same iterations.
 */
void TASISolver::reconstruct_step_(int it)
{
    const SolverConfig &param = *param_;
    if(param.SAVE_STATE == CheckpointOption::SUBSAMPLE) {
        elsol->read_state(it);
        if(acsol) acsol->read_state(it);
        this->read_state_(it);
        return;
    }

    // reverse-walk step it stands for forward step f. Segment k runs forward steps
    // k*NT_SAMP .. min((k+1)*NT_SAMP,nt)-1 from the state saved before its first step,
    // so it is replayed on reaching its last step, and f is row f % NT_SAMP of it
    const int f = param.nt - 1 - it;
    const int64_t nth = htsol->ndof;
    if(f == param.nt - 1 || (f + 1) % param.NT_SAMP == 0) {
        elsol->read_checkpoint();
        if(acsol) acsol->read_checkpoint();
        this->read_checkpoint_();
        // segment 0 starts at window 0, which later segments have replaced
        if(f < param.NT_SAMP) {
            elsol->stf_window(0);
            if(acsol) acsol->stf_window(0);
        }
        // the boundary files restart at the segment's first step
        elsol->bc_ptr->seek(f / param.NT_SAMP * param.NT_SAMP);
        if(acsol) acsol->bc_ptr->seek(f / param.NT_SAMP * param.NT_SAMP);
        if(htsol->bc()) htsol->bc()->seek(f / param.NT_SAMP * param.NT_SAMP);
        for(int s = f / param.NT_SAMP * param.NT_SAMP; s <= f; ++s) {
            this->advance_step_(s);
            const int row = s % param.NT_SAMP;
            elsol->store_ckpt_row(row);
            if(acsol) acsol->store_ckpt_row(row);
            detail::deep_copy(View<Real,1>(theta_ckpt_.data_handle() + row * nth, nth),
                              htsol->theta);
        }
    }
    const int row = f % param.NT_SAMP;
    elsol->load_ckpt_row(row);
    if(acsol) acsol->load_ckpt_row(row);
    detail::deep_copy(htsol->theta, View<Real,1>(theta_ckpt_.data_handle() + row * nth, nth));
}

/**
 * @brief solve the step's system A sol_ = rhs_, every block to rtol of its own size
 *
 * FGMRES on S A S^-1 (S sol_) = S rhs_, s_i = 1/|rhs_i| for the three blocks; see
 * SpMatOpTASI::set_block_scale for why. A block whose right-hand side is below
 * kFloor of the largest (a field the wave has not reached yet) is converged
 * relative to kFloor times the largest instead, rather than to its own
 * vanishing size. sol_ holds the warm start on entry; rhs_ is left as it was.
 */
int TASISolver::solve_()
{
    constexpr double kFloor = 1e-3;
    auto &A = *spmat_ptr_;
    const bool gpu = gpu::GPU_MODE;
    const int64_t off[4] = {0, A.offset_x(), A.offset_t(), A.ncols};

    const View<const Real,1> w = A.weights();
    const bool unit = w.extent(0) != (size_t)A.ncols;
    double nb[3] = {0, 0, 0}, nbg[3];
    for(int b = 0; b < 3; ++b) {
        const int64_t n = off[b + 1] - off[b];
        if(n == 0) continue;
        View<const Real,1> v(rhs_.data_handle() + off[b], n);
        View<const Real,1> wb = unit ? View<const Real,1>(static_cast<const Real*>(nullptr), 0)
                                     : View<const Real,1>(w.data_handle() + off[b], n);
        nb[b] = kernels::spmat_wdot(v, v, wb, gpu);
    }
    mpi::allreduce(nb, nbg, 3, MPI_SUM);
    double nmax = 0;
    for(int b = 0; b < 3; ++b) { nbg[b] = std::sqrt(nbg[b]); nmax = std::max(nmax, nbg[b]); }

    Real sc[3] = {1, 1, 1};
    if(nmax > 0) {
        for(int b = 0; b < 3; ++b) sc[b] = Real(nmax / std::max(nbg[b], kFloor * nmax));
    }
    auto scale = [&](View<Real,1> v, bool inverse) {
        for(int b = 0; b < 3; ++b) {
            const int64_t n = off[b + 1] - off[b];
            if(n == 0 || sc[b] == Real(1)) continue;
            kernels::spmat_scal(inverse ? Real(1) / sc[b] : sc[b],
                                View<Real,1>(v.data_handle() + off[b], n), gpu);
        }
    };

    scale(rhs_, false);
    scale(sol_, false);
    A.set_block_scale(sc[0], sc[1], sc[2]);

    // warm-started from the current state: consecutive steps differ by O(dt),
    // so the previous solution is a much better guess than zero
    const int iters = gmres_preconditioned(A, *prec_ptr_, rhs_, sol_,
                                           gmres_rtol, gmres_maxiter, gmres_restart, false);

    A.set_block_scale(1, 1, 1);
    scale(sol_, true);
    scale(rhs_, true);
    return iters;
}

/**
 * @brief advance the coupled system one step, with nothing recorded or saved
 *
 * Unlike ASISolver::iterate_time there is no stage loop and no traction exchange:
 * the whole coupling lives in SpMatOpTASI, and one GMRES solve produces
 * U_{n+1}, X_{n+1} and Theta_{n+1} together.
 *
 * Time labelling follows the explicit solvers so that seismogram sample `it`
 * means the same thing in every solver: the loads are sampled at
 * t = t0 + it*dt and the resulting state is recorded as sample `it`.
 */
void TASISolver::advance_step_(int it)
{
    const Real dt = dt_;
    const Real t = t0_ + it * dt;

    // the source windows of the next NT_STF steps (the first is loaded by
    // initialize()), and the time-dependent boundary data of this step
    if(it % param_->NT_STF == 0 && it >= param_->NT_STF) {
        elsol->stf_window(it);
        if(acsol) acsol->stf_window(it);
    }
    elsol->bc_ptr->read();
    if(acsol) acsol->bc_ptr->read();
    if(htsol->bc()) htsol->bc()->read();

    const auto &A = *spmat_ptr_;
    const bool gpu = gpu::GPU_MODE;
    Real *s = sol_.data_handle();
    View<Real,1> su(s, A.size_u()), sx(s + A.offset_x(), A.size_x()),
                 st(s + A.offset_t(), A.size_t());
    const View<Real,1> u = flat(elsol->displ), v = flat(elsol->veloc), a = flat(elsol->accel);

    // warm start from the state entering the step, which a checkpoint restores in
    // full, so that a replay repeats the same solves. It needs no constraining: the
    // identity rows pin x_c = rhs_c whatever the initial guess holds there.
    // The temperature increment starts from zero: its right-hand side is the
    // residual of Theta^n, which is what the old warm start Theta^n left too.
    kernels::spmat_copy_scaled(nk_.q, a, su, gpu);
    if(acsol) kernels::spmat_copy_scaled(nk_.q, acsol->ddchi, sx, gpu);
    detail::fill(st, 0.0, gpu::stream_compute);

    // the predictors (40), in place; the thermal row needs the increment U* - U^n,
    // which comes from the rates it is made of, not from a difference
    nk_.increment(v, a, View<Real,1>(hat_.data_handle(), A.size_u()));
    nk_.predict(u, v, a);
    if(acsol) nk_.predict(acsol->chi, acsol->dchi, acsol->ddchi);

    this->assemble_rhs_(t);
    this->apply_constraints_(rhs_);

    gmres_iters_last = this->solve_();
    gmres_iters_total += gmres_iters_last;

    this->apply_constraints_(sol_);

    // ---- the accelerations, then the Newmark updates (41), (45) --------------
    kernels::spmat_copy_scaled(nk_.a0, su, a, gpu);
    nk_.correct(u, v, a);
    if(acsol) {
        kernels::spmat_copy_scaled(nk_.a0, sx, acsol->ddchi, gpu);
        nk_.correct(acsol->chi, acsol->dchi, acsol->ddchi);
    }
    kernels::spmat_axpy(1.0, st, htsol->theta, gpu);

    // the updates recomputed every rate, so constrain the whole state
    this->apply_state_constraints_();

    // Z. of the new state, for the next step's thermal row
    this->thermal_rate_(t);
}

/**
 * @brief one step of the SIMU_TYPE 'A' run, heat.pdf (82)-(92) in reversed time
 *
 * Solves the transposed system for Lambda.., M and E. at the new step, then applies
 * the updates (90): Newmark for Lambda and for the moment vector Z = Mf M + D^T E. + r
 * (which carries the fluid row's time derivatives, so that no third derivative of E
 * and no derivative of r is ever formed), Crank-Nicolson for E. Step it stands for
 * forward sample nt-1-it, and the sub-solvers' 'A' windows hold the reversed adjoint
 * sources, so the loads are sampled at the same t0 + it*dt as the forward step's.
 */
void TASISolver::advance_adjoint_step_(int it)
{
    const Real t = t0_ + it * dt_;

    if(it % param_->NT_STF == 0 && it >= param_->NT_STF) {
        elsol->stf_window(it);
        if(acsol) acsol->stf_window(it);
    }
    elsol->bc_ptr->read();
    if(acsol) acsol->bc_ptr->read();
    if(htsol->bc()) htsol->bc()->read();

    const auto &A = *spmat_ptr_;
    const bool gpu = gpu::GPU_MODE;
    const Real b0 = cn_.b0;
    Real *s = sol_.data_handle();
    View<Real,1> su(s, A.size_u()), sx(s + A.offset_x(), A.size_x()),
                 st(s + A.offset_t(), A.size_t());
    const View<Real,1> u = flat(elsol->displ), v = flat(elsol->veloc), a = flat(elsol->accel);

    // warm start: the unknowns of the previous step
    kernels::spmat_copy_scaled(nk_.q, a, su, gpu);
    if(acsol) detail::deep_copy(sx, acsol->chi, gpu::stream_compute);
    kernels::spmat_copy_scaled(1.0 / b0, eta_dot_, st, gpu);

    // the predictors Lambda*, Z*, E*, in place
    nk_.predict(u, v, a);
    if(acsol) nk_.predict(z_, z_dot_, z_ddot_);
    kernels::spmat_axpy(1.0 / b0, eta_dot_, htsol->theta, gpu);

    this->assemble_adjoint_rhs_(t);
    this->apply_constraints_(rhs_);

    gmres_iters_last = this->solve_();
    gmres_iters_total += gmres_iters_last;

    this->apply_constraints_(sol_);

    kernels::spmat_copy_scaled(nk_.a0, su, a, gpu);
    nk_.correct(u, v, a);
    if(acsol) detail::deep_copy(acsol->chi, sx, gpu::stream_compute);
    kernels::spmat_copy_scaled(b0, st, eta_dot_, gpu);
    kernels::spmat_axpy(1.0, st, htsol->theta, gpu);

    this->apply_state_constraints_();

    if(acsol) {
        this->moment_acceleration_();
        nk_.correct(z_, z_dot_, z_ddot_);
    }

    // the strain of the adjoint field, which the solid kernels read: no force
    // evaluation computes it here (no PML in TASI, so this has no side effect)
    elsol->compute_strain();
}


void TASISolver::run()
{
    const SolverConfig &param = *param_;
    const int nt = param.nt;
    const int myrank = mpi::rank();
    auto start = std::chrono::steady_clock::now();

    if(myrank == 0) {
        fmt::print("\ntime scheme: {} (monolithic TASI, heat.pdf 43), nt = {}, dt = {}\n",
                   param.time_scheme_name(), nt, param.dt);
    }

    for(int it = 0; it < nt; ++it) {
        this->iterate_time(it, true);

        if(it == nt - 1 || (it + 1) % param.NT_SEISMO == 0) {
            this->write_seismograms(it);
        }

        if(param.SAVE_SNAPSHOT && ((it + 1) % param.NT_SNAP == 0 || it == nt - 1)) {
            this->write_snapshot(it);
        }

        if(it == 4 || (it + 1) % param.NT_CHECK == 0 || it == nt - 1) {
            auto end = std::chrono::steady_clock::now();
            const Real maxnorm_u = elsol->check_stability();
            const Real maxnorm_th = htsol->check_stability();
            const Real maxnorm_p = acsol ? acsol->check_stability() : Real(0);
            if(myrank == 0) {
                float time_elapsed = std::chrono::duration<float>(end - start).count();
                time_elapsed /= static_cast<float>(it + 1);
                const Real progress = (nt > 1) ? (it * 100.0 / (nt - 1)) : 100.0;
                fmt::print("\nfinished {} out of {}: {:.2f}%\n", it + 1, nt, progress);
                fmt::print("average running time for each step is {} seconds\n",
                           time_elapsed);
                fmt::print("average GMRES iterations per step is {:.1f}\n",
                           (double)gmres_iters_total / (it + 1));
                fmt::print("max norm displacement = {}\n", maxnorm_u);
                fmt::print("max norm temperature perturbation = {}\n", maxnorm_th);
                if(acsol) fmt::print("max norm pressure = {}\n", maxnorm_p);
            }
        }
    }
}

} // namespace WaveSem3D
