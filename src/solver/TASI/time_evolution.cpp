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

/**
 * @brief copy the sub-solvers' fields into one monolithic vector [U; X; Theta]
 *
 * U is stored component-fastest, which is exactly ElasticSolver::displ's layout,
 * so each block is one contiguous copy rather than a gather.
 */
void TASISolver::gather_state_(View<Real,1> v) const
{
    using constants::NDIM;
    const auto &A = *spmat_ptr_;
    // copy the displacement field first, then the acoustic potential, then the temperature
    auto v_displ = View<Real,2>(v.data_handle(), elsol->ndof, NDIM);
    detail::deep_copy(v_displ, elsol->displ);

    if(acsol) {
        auto v_chi = View<Real,1>(v.data_handle() + A.offset_x(), acsol->ndof);
        detail::deep_copy(v_chi, acsol->chi);
    }

    auto v_theta = View<Real,1>(v.data_handle() + A.offset_t(), htsol->ndof);
    detail::deep_copy(v_theta, htsol->theta);
}

void TASISolver::scatter_state_(View<const Real,1> v)
{
    using constants::NDIM;
    const auto &A = *spmat_ptr_;
    // the reverse of gather_state_: displacement, acoustic potential, temperature
    auto v_displ = View<const Real,2>(v.data_handle(), elsol->ndof, NDIM);
    detail::deep_copy(elsol->displ, v_displ);

    if(acsol) {
        auto v_chi = View<const Real,1>(v.data_handle() + A.offset_x(), acsol->ndof);
        detail::deep_copy(acsol->chi, v_chi);
    }

    auto v_theta = View<const Real,1>(v.data_handle() + A.offset_t(), htsol->ndof);
    detail::deep_copy(htsol->theta, v_theta);
}

/**
 * @brief write the prescribed values into the constrained dofs of `v`
 *
 * 0 at fixed dofs and the Dirichlet value g(t_{n+1}) at Dirichlet dofs, for all
 * three fields. The two sets are disjoint (BCManager::fixed_bc_nodes holds no
 * Dirichlet node outside an adjoint run), so the order does not matter.
 *
 * On the right-hand side this is exactly what the solve needs, because
 * SpMatOpTASI makes those rows identity rows: x_c = rhs_c = g. On the solution
 * it only cleans up the GMRES residual left at those dofs.
 */
void TASISolver::apply_constraints_(View<Real,1> v)
{
    using constants::NDIM;
    const auto &A = *spmat_ptr_;

    if(elsol->bc_ptr) {
        View<Real,2> vu(v.data_handle(), A.size_u() / NDIM, NDIM);
        elsol->bc_ptr->apply_fixed(vu, elsol->conn);
        elsol->bc_ptr->apply_dirichlet(vu, elsol->conn, 0);
    }
    if(acsol && acsol->bc_ptr) {
        View<Real,2> vx(v.data_handle() + A.offset_x(), A.size_x(), 1);
        acsol->bc_ptr->apply_fixed(vx, acsol->conn);
        acsol->bc_ptr->apply_dirichlet(vx, acsol->conn, 0);
    }
    if(htsol->bc()) {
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
 * @brief the effective load vectors of heat.pdf (48)-(50), into rhs_
 *
 * With the thermal row (45) multiplied by 2 (b0 = 2/dt) and its stored rate
 * Z. = F - K Theta (see zdot_):
 *
 *     u:     F_u + Ms H_A,u + Q H_A,chi
 *     chi:   Mf H_A,chi
 *     theta: F_theta + C^ b0 Theta^n + Z.^n + b0 Hs U^n + b0 D (H_A,chi + A_chi^n),
 *
 * Hs = T0 Cs^T, D = T0 Bf^T. The acoustic acceleration enters only through the
 * increment A_chi^{n+1} - A_chi^n = a0 X^{n+1} - (H_A,chi + A_chi^n) (46).
 *
 * Two kinds of term meet here and they must not be mixed up:
 *
 *  - Element and face integrals -- the external loads, Hs U^n, D(.), Q H_A,chi --
 *    leave each rank holding a PARTIAL sum at every shared dof, so they are
 *    accumulated into rhs_ and assembled once at the end.
 *  - The lumped mass terms and Z.^n are already assembled, so they are added
 *    AFTER that exchange. Adding them before would multiply them by the number
 *    of sharing ranks.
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

    Real *r = rhs_.data_handle();
    View<Real,2> ru2(r, nu / NDIM, NDIM);
    View<Real,1> rx (r + A.offset_x(), nx);
    View<Real,1> rt (r + A.offset_t(), nt);

    // ---- external loads at t_{n+1} -----------------------------------------
    elsol->add_external_loads(t, ru2);
    htsol->add_external_loads(t, rt);
    if(acsol) acsol->add_external_loads(t, rx);

    // ---- the Newmark history H_A = a0 u + a2 u. + a3 u.. of heat.pdf (41) ----
    // into hat_; nk_.history() also forms the velocity-level combination, into
    // bar_, which this step does not need and overwrites below
    Real *bar = bar_.data_handle(), *hat = hat_.data_handle();
    nk_.history(View<const Real,1>(elsol->displ.data_handle(), nu),
                View<const Real,1>(elsol->veloc.data_handle(), nu),
                View<const Real,1>(elsol->accel.data_handle(), nu),
                View<Real,1>(hat, nu), View<Real,1>(bar, nu));
    View<const Real,1> xhat(hat + A.offset_x(), nx);
    View<Real,1> xinc(bar + A.offset_x(), nx);
    if(acsol) {
        nk_.history(acsol->chi, acsol->dchi, acsol->ddchi,
                    View<Real,1>(hat + A.offset_x(), nx), xinc);
        // H_A,chi + A_chi^n, the old-level part of the acceleration increment (46)
        detail::deep_copy(xinc, xhat, gpu::stream_compute);
        kernels::spmat_axpy(Real(1), acsol->ddchi, xinc, gpu);
    }

    // each field's own connectivity
    const View<const int,2> conn_el = elsol->conn;
    const View<const int,2> conn_ac = acsol ? View<const int,2>(acsol->conn) : View<const int,2>{};
    const View<const Real,2> displ_n = elsol->displ;

    // material arrays for the coupling kernels; device mirrors
    const View<const Real,2> alpha_T = mat_heat_->d_xalpha_T;
    const View<const Real,2> kappa_s = mat_solid_->d_xkappa;

    const auto it = mesh_->coupling_surfaces.find(TASICouplingData::coupling_surface());
    const CouplingFaces *faces =
        (acsol && it != mesh_->coupling_surfaces.end() && it->second.nfaces > 0)
        ? &it->second : nullptr;

    for(int batch = 0; batch < 2; ++batch) {
        const int s0 = (batch == 0) ? 0 : nspec_el_mpi_;
        const int sn = (batch == 0) ? nspec_el_mpi_ : nspec_el_ - nspec_el_mpi_;

        // F_theta += b0 Hs U^n = b0 T0 Cs^T U^n
        if(sn > 0) {
            kernels::add_strain_rate_heat_solid(
                displ_n, conn_el, htsol->conn,
                mesh_->d_jacodet, mesh_->d_jacomat, kappa_s, alpha_T,
                b0 * T0_, s0, sn, offset_el_, rt, gpu);
        }

        // F_theta += b0 D (H_A,chi + A_chi^n) = b0 T0 Bf^T (.)
        if(acsol) {
            const int f0 = (batch == 0) ? 0 : nspec_ac_mpi_;
            const int fn = (batch == 0) ? nspec_ac_mpi_ : nspec_ac_ - nspec_ac_mpi_;
            if(fn > 0) {
                kernels::add_thermo_acoustic_coupling_transpose(
                    xinc, conn_ac, htsol->conn, mesh_->d_jacodet, alpha_T,
                    b0 * T0_, f0, fn, offset_ac_, rt, gpu);
            }
        }

        if(batch != 0) continue;

        // F_u += Q H_A,chi, each field through its own side: X on side 1, the
        // fluid element, U on side 2, the solid one
        if(faces != nullptr) {
            kernels::add_interface_normal_scatter(
                xhat, faces->d_face_ielem1, faces->d_gll_nodes1,
                faces->d_face_ielem2, faces->d_gll_nodes2, faces->d_norm, faces->d_jacoSFw,
                conn_ac, offset_ac_, conn_el, offset_el_,
                View<const Real,2>{}, {}, 0, Real(1), ru2, gpu);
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
    // hat <- M hat in place: hat_ is not read again after this
    kernels::apply_massinv(View<Real,1>(hat, nu),
                           View<const Real,1>(mass_u_.data_handle(), nu), gpu);
    if(acsol) {
        kernels::apply_massinv(View<Real,1>(hat + A.offset_x(), nx), mass_x_, gpu);
    }

    // C^ b0 Theta^n + Z.^n, built in the Theta block of hat_, which the Newmark
    // history above never writes
    View<Real,1> that(hat + A.offset_t(), nt);
    kernels::spmat_copy_scaled(b0, htsol->theta, that, gpu);
    kernels::apply_massinv(that, chat_, gpu);
    kernels::spmat_axpy(Real(1), zdot_, that, gpu);

    kernels::spmat_axpy(Real(1), hat_, rhs_, gpu);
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
 * @brief the assembled moment vector Y = Mf M + D^T E. of heat.pdf (85), into `out`
 *
 * Y_i = int N_i (kappa_f^-1 mu + d_f eta.) dOmega (85): the moment of the
 * ELEMENTWISE field y = kappa_f^-1 mu + d_f eta., which is discontinuous wherever
 * the coefficients jump. D^T E. is integrated element by element (T0 Bf E.) and
 * summed across ranks; Mf M uses the assembled lumped mass. Nothing is divided by
 * a mass, so no nodal y is ever formed.
 *
 * @param out     shape(ndof_ac), overwritten
 * @param scratch shape(ndof_ac), clobbered
 */
void TASISolver::moment_y_(View<Real,1> out, View<Real,1> scratch) const
{
    const bool gpu = gpu::GPU_MODE;
    detail::fill(out, 0.0, gpu::stream_compute);
    kernels::add_thermo_acoustic_coupling(
        eta_dot_, htsol->conn, acsol->conn, mesh_->d_jacodet, mat_heat_->d_xalpha_T,
        T0_, 0, nspec_ac_, offset_ac_, out, gpu);
    if(acsol->halo_ptr) {
        acsol->halo_ptr->sync_data(View<Real,2>(out.data_handle(), acsol->ndof, 1));
    }
    detail::deep_copy(scratch, acsol->chi, gpu::stream_compute);
    kernels::apply_massinv(scratch, mass_x_, gpu);
    kernels::spmat_axpy(Real(1), scratch, out, gpu);
}

/**
 * @brief the effective load vectors of the adjoint step, into rhs_
 *
 * heat.pdf (93)-(97) in reversed time, marched as p~ = -p^dagger so that the
 * adjoint sources keep the files' conventions, after substituting
 *     Lambda.. = a0 Lambda - H_A,Lambda,  Y.. = a0 Y - H_A,Y,  E. = b0 E - e,
 *     Y = Mf M + D^T E.,  e = b0 E^n + E.^n:
 *
 *     u:     g_U        + Ms H_A,Lambda + Hs^T e
 *     chi:   -r..       + H_A,Y + Q^T H_A,Lambda + a0 D^T e
 *     theta: g_Theta    + C^ e
 *
 * The left-hand side is the transposed operator (SpMatOpTASI, transpose). The
 * adjoint sources are the sub-solvers' 'A' loads. Same assembly rules as
 * assemble_rhs_(): element and face terms first, then the exchange, then the
 * assembled ones (the masses and H_A,Y, which is a moment vector).
 */
void TASISolver::assemble_adjoint_rhs_(Real t)
{
    using namespace constants;
    const auto &A = *spmat_ptr_;
    const int64_t nu = A.size_u(), nx = A.size_x(), nt = A.size_t();
    const bool gpu = gpu::GPU_MODE;
    const Real a0 = nk_.a0, b0 = cn_.b0;

    detail::fill(rhs_, 0.0, gpu::stream_compute);

    Real *r = rhs_.data_handle();
    View<Real,2> ru2(r, nu / NDIM, NDIM);
    View<Real,1> rx (r + A.offset_x(), nx);
    View<Real,1> rt (r + A.offset_t(), nt);

    // ---- adjoint sources at this step --------------------------------------
    elsol->add_external_loads(t, ru2);
    htsol->add_external_loads(t, rt);
    if(acsol) acsol->add_external_loads(t, rx);

    // ---- histories: H_A,Lambda, H_A,Y into hat_, e into its Theta block -----
    Real *bar = bar_.data_handle(), *hat = hat_.data_handle();
    nk_.history(View<const Real,1>(elsol->displ.data_handle(), nu),
                View<const Real,1>(elsol->veloc.data_handle(), nu),
                View<const Real,1>(elsol->accel.data_handle(), nu),
                View<Real,1>(hat, nu), View<Real,1>(bar, nu));
    if(acsol) {
        nk_.history(y_, y_dot_, y_ddot_,
                    View<Real,1>(hat + A.offset_x(), nx),
                    View<Real,1>(bar + A.offset_x(), nx));
    }
    View<Real,1> e(hat + A.offset_t(), nt);
    kernels::spmat_copy_scaled(b0, htsol->theta, e, gpu);
    kernels::spmat_axpy(Real(1), eta_dot_, e, gpu);

    View<const Real,2> lhat2(hat, nu / NDIM, NDIM);
    const View<const int,2> conn_el = elsol->conn;
    const View<const int,2> conn_ac = acsol ? View<const int,2>(acsol->conn) : View<const int,2>{};
    const View<const Real,2> alpha_T = mat_heat_->d_xalpha_T;
    const View<const Real,2> kappa_s = mat_solid_->d_xkappa;

    const auto it = mesh_->coupling_surfaces.find(TASICouplingData::coupling_surface());
    const CouplingFaces *faces =
        (acsol && it != mesh_->coupling_surfaces.end() && it->second.nfaces > 0)
        ? &it->second : nullptr;

    for(int batch = 0; batch < 2; ++batch) {
        const int s0 = (batch == 0) ? 0 : nspec_el_mpi_;
        const int sn = (batch == 0) ? nspec_el_mpi_ : nspec_el_ - nspec_el_mpi_;

        // F_u += Hs^T e = T0 Cs e
        if(sn > 0) {
            kernels::add_thermal_stress_force(
                e, htsol->conn, conn_el,
                mesh_->d_jacodet, mesh_->d_jacomat, kappa_s, alpha_T,
                T0_, s0, sn, offset_el_, ru2, gpu);
        }

        // F_chi += a0 D^T e = a0 T0 Bf e
        if(acsol) {
            const int f0 = (batch == 0) ? 0 : nspec_ac_mpi_;
            const int fn = (batch == 0) ? nspec_ac_mpi_ : nspec_ac_ - nspec_ac_mpi_;
            if(fn > 0) {
                kernels::add_thermo_acoustic_coupling(
                    e, htsol->conn, conn_ac, mesh_->d_jacodet, alpha_T,
                    a0 * T0_, f0, fn, offset_ac_, rx, gpu);
            }
        }

        if(batch != 0) continue;

        // F_chi += Q^T H_A,Lambda
        if(faces != nullptr) {
            kernels::add_interface_normal_gather(
                lhat2, faces->d_face_ielem1, faces->d_gll_nodes1,
                faces->d_face_ielem2, faces->d_gll_nodes2, faces->d_norm, faces->d_jacoSFw,
                conn_ac, offset_ac_, conn_el, offset_el_,
                View<const Real,2>{}, {}, 0, Real(1), rx, gpu);
        }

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

    // ---- the assembled terms: Ms H_A,Lambda, H_A,Y as it is, C^ e -----------
    kernels::apply_massinv(View<Real,1>(hat, nu),
                           View<const Real,1>(mass_u_.data_handle(), nu), gpu);
    kernels::apply_massinv(e, chat_, gpu);
    kernels::spmat_axpy(Real(1), hat_, rhs_, gpu);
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

    // warm start from the state entering the step. It needs no constraining: the
    // previous step ended with apply_state_constraints_(), and the identity rows
    // pin x_c = rhs_c whatever the initial guess holds there. (Constraining the
    // state here would also be wrong in time: read() above has already loaded
    // the boundary data of t_{n+1}.)
    this->gather_state_(sol_);

    // heat.pdf (48)-(50), then (47)
    this->assemble_rhs_(t);
    this->apply_constraints_(rhs_);

    gmres_iters_last = this->solve_();
    gmres_iters_total += gmres_iters_last;

    this->apply_constraints_(sol_);

    // ---- Newmark updates, heat.pdf (39)-(41); the temperature is solved -------
    // The formulas belong to the scheme, not here; it is applied to the
    // sub-solvers' OWN arrays, which is why the scheme object holds no storage.
    const auto &A = *spmat_ptr_;
    const Real *s = sol_.data_handle();

    nk_.advance(View<const Real,1>(s, A.size_u()),
                View<Real,1>(elsol->displ.data_handle(), A.size_u()),
                View<Real,1>(elsol->veloc.data_handle(), A.size_u()),
                View<Real,1>(elsol->accel.data_handle(), A.size_u()));

    if(acsol) {
        nk_.advance(View<const Real,1>(s + A.offset_x(), A.size_x()),
                    View<Real,1>(acsol->chi.data_handle(), A.size_x()),
                    View<Real,1>(acsol->dchi.data_handle(), A.size_x()),
                    View<Real,1>(acsol->ddchi.data_handle(), A.size_x()));
    }

    detail::deep_copy(htsol->theta, View<const Real,1>(s + A.offset_t(), A.size_t()),
                      gpu::stream_compute);

    // the updates recomputed every rate, so constrain the whole state
    this->apply_state_constraints_();

    // Z. of the new state, for the next step's thermal row
    this->thermal_rate_(t);
}

/**
 * @brief one step of the SIMU_TYPE 'A' run, heat.pdf (86)-(98) in reversed time
 *
 * Solves the transposed system for (Lambda, M, E) at the new step, then advances
 * each variable's own scheme: Newmark for Lambda, Crank-Nicolson for E, and
 * Newmark for the moment vector Y = Mf M + D^T E., rebuilt from the solved M and
 * the new E. (Y carries the fluid row's time derivatives, so that no third
 * derivative of E is ever formed). Step it stands for forward sample nt-1-it, and
 * the sub-solvers' 'A' windows hold the reversed adjoint sources, so the loads
 * are sampled at the same t0 + it*dt as the forward step's.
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

    this->gather_state_(sol_);
    this->assemble_adjoint_rhs_(t);
    this->apply_constraints_(rhs_);

    gmres_iters_last = this->solve_();
    gmres_iters_total += gmres_iters_last;

    this->apply_constraints_(sol_);

    const auto &A = *spmat_ptr_;
    const Real *s = sol_.data_handle();

    // Lambda: Newmark
    nk_.advance(View<const Real,1>(s, A.size_u()),
                View<Real,1>(elsol->displ.data_handle(), A.size_u()),
                View<Real,1>(elsol->veloc.data_handle(), A.size_u()),
                View<Real,1>(elsol->accel.data_handle(), A.size_u()));

    // M: installed as it is, it has no rates of its own
    if(acsol) {
        detail::deep_copy(acsol->chi, View<const Real,1>(s + A.offset_x(), A.size_x()),
                          gpu::stream_compute);
    }

    // E: Crank-Nicolson, E. = b0 (E - E^n) - E.^n
    cn_.advance(View<const Real,1>(s + A.offset_t(), A.size_t()),
                View<Real,1>(htsol->theta.data_handle(), A.size_t()),
                View<Real,1>(eta_dot_.data_handle(), A.size_t()));

    this->apply_state_constraints_();

    // Y: rebuilt from M and E., then Newmark
    if(acsol) {
        View<Real,1> ynew(bar_.data_handle() + A.offset_x(), A.size_x());
        View<Real,1> scratch(hat_.data_handle() + A.offset_x(), A.size_x());
        this->moment_y_(ynew, scratch);
        nk_.advance(ynew, y_, y_dot_, y_ddot_);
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
        fmt::print("\ntime scheme: {} (monolithic TASI, heat.pdf 47), nt = {}, dt = {}\n",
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
