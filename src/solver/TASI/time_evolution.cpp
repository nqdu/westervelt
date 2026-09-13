#include "solver/TASI/TASI.hpp"

#include "kernels/spmat_blas.hpp"
#include "kernels/thermoelastic.hpp"
#include "kernels/utils.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/core.h>

#include <chrono>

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
 * as the explicit solvers do -- u/chi/theta order 0, v/dchi/theta. order 1,
 * a/ddchi order 2 -- and fixed dofs are zeroed in all of them.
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
        View<Real,2> theta    (htsol->theta.data_handle(), n, 1);
        View<Real,2> theta_dot(theta_dot_.data_handle(),   n, 1);
        bc.apply_fixed(theta, conn);      bc.apply_dirichlet(theta, conn, 0);
        bc.apply_fixed(theta_dot, conn);  bc.apply_dirichlet(theta_dot, conn, 1);
    }
}

/**
 * @brief the effective load vectors of heat.pdf (30), into rhs_
 *
 * Two kinds of term meet here and they must not be mixed up:
 *
 *  - Element and face integrals -- the external loads, C_utheta^T, C_thetachi,
 *    Q_uchi, Q_theta_u -- leave each rank holding a PARTIAL sum at every shared
 *    dof, so they are accumulated into rhs_ and assembled once at the end.
 *  - The lumped mass terms are already assembled (build_masses_() summed them
 *    through the halos), so they are added AFTER that exchange. Adding
 *    them before would multiply them by the number of sharing ranks.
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

    detail::fill(rhs_, 0.0);

    Real *r = rhs_.data_handle();
    View<Real,2> ru2(r, nu / NDIM, NDIM);
    View<Real,1> rx (r + A.offset_x(), nx);
    View<Real,1> rt (r + A.offset_t(), nt);

    // ---- external loads at t_{n+1} -----------------------------------------
    elsol->add_external_loads(t, ru2);
    htsol->add_external_loads(t, rt);
    if(acsol) acsol->add_external_loads(t, rx);

    // ---- the two Newmark history combinations of heat.pdf (30) -------------
    // hat = a0 U + a2 U. + a3 U..  (acceleration level, multiplies the mass)
    // bar = a1 U + a4 U. + a5 U..  (velocity level, multiplies the coupling)
    // The scheme object owns the constants and the formula; the same one serves
    // U and X, because heat.pdf (26) applies to both unchanged.
    Real *bar = bar_.data_handle(), *hat = hat_.data_handle();
    nk_.history(View<const Real,1>(elsol->displ.data_handle(), nu),
                View<const Real,1>(elsol->veloc.data_handle(), nu),
                View<const Real,1>(elsol->accel.data_handle(), nu),
                View<Real,1>(hat, nu), View<Real,1>(bar, nu));
    if(acsol) {
        nk_.history(View<const Real,1>(acsol->chi.data_handle(), nx),
                    View<const Real,1>(acsol->dchi.data_handle(), nx),
                    View<const Real,1>(acsol->ddchi.data_handle(), nx),
                    View<Real,1>(hat + A.offset_x(), nx),
                    View<Real,1>(bar + A.offset_x(), nx));
    }

    View<const Real,2> ubar2(bar, nu / NDIM, NDIM);
    View<const Real,1> xhat (hat + A.offset_x(), nx);
    View<const Real,1> xbar (bar + A.offset_x(), nx);

    // each field's own connectivity
    const View<const int,2> conn_el = elsol->conn;
    const View<const int,2> conn_ac = acsol ? View<const int,2>(acsol->conn) : View<const int,2>{};

    // material arrays for the coupling kernels, which form gamma = 3*kappa*alpha
    // themselves; alpha_T is mesh-indexed, kappa and rho region-local. Device
    // mirrors, like the geometry and connectivity.
    const View<const Real,2> alpha_T = mat_heat_->d_xalpha_T;
    const View<const Real,2> kappa_s = mat_solid_->d_xkappa;
    const View<const Real,2> kappa_f = acsol ? View<const Real,2>(mat_fluid_->d_xkappa)
                                             : View<const Real,2>{};
    const View<const Real,2> rho_f   = acsol ? View<const Real,2>(mat_fluid_->d_xrho)
                                             : View<const Real,2>{};

    const auto it = mesh_->coupling_surfaces.find(TASICouplingData::COUPLING_SURFACE);
    const CouplingFaces *faces =
        (acsol && it != mesh_->coupling_surfaces.end() && it->second.nfaces > 0)
        ? &it->second : nullptr;

    // Two batches, so the halo exchange of the boundary contribution overlaps
    // the interior one -- the shape every force kernel in the codebase uses.
    // Batch 0 also carries the interface faces and, above, the external loads:
    // both can land on a shared dof, and the exchange that follows batch 0 is
    // the only one that will carry them.
    for(int batch = 0; batch < 2; ++batch) {
        const int s0 = (batch == 0) ? 0 : nspec_el_mpi_;
        const int sn = (batch == 0) ? nspec_el_mpi_ : nspec_el_ - nspec_el_mpi_;

        // F_theta += T_0 C_utheta^T (a1 U + a4 U. + a5 U..)
        if(sn > 0) {
            kernels::add_strain_rate_heat_solid(
                ubar2, conn_el, htsol->conn,
                mesh_->d_jacodet, mesh_->d_jacomat, kappa_s, alpha_T,
                T0_, s0, sn, offset_el_, rt, gpu);
        }

        // F_theta -= C_thetachi (a1 X + a4 X. + a5 X..)
        if(acsol) {
            const int f0 = (batch == 0) ? 0 : nspec_ac_mpi_;
            const int fn = (batch == 0) ? nspec_ac_mpi_ : nspec_ac_ - nspec_ac_mpi_;
            if(fn > 0) {
                kernels::add_strain_rate_heat_fluid(
                    xbar, conn_ac, htsol->conn,
                    mesh_->d_jacodet, mesh_->d_jacomat, kappa_f, rho_f, alpha_T,
                    -T0_, f0, fn, offset_ac_, rt, gpu);
            }
        }

        if(batch != 0) continue;

        // ---- the interface history terms of heat.pdf (30) ------------------
        if(faces != nullptr) {
            const View<const Real,2> no_kappa{};

            // each field through its own side: X and Theta on side 1, the fluid
            // element, U on side 2, the solid one

            // F_u += Q_uchi (a0 X + a2 X. + a3 X..)
            kernels::add_interface_normal_scatter(
                xhat, faces->d_face_ielem1, faces->d_gll_nodes1,
                faces->d_face_ielem2, faces->d_gll_nodes2, faces->d_norm, faces->d_jacoSFw,
                conn_ac, offset_ac_, conn_el, offset_el_,
                no_kappa, {}, 0, Real(1), ru2, gpu);

            // F_theta -= Q_theta_u (a1 U + a4 U. + a5 U..), gamma_f*T_0 read on
            // the fluid side, where gamma_f is defined
            kernels::add_interface_normal_gather(
                ubar2, faces->d_face_ielem1, faces->d_gll_nodes1,
                faces->d_face_ielem2, faces->d_gll_nodes2, faces->d_norm, faces->d_jacoSFw,
                htsol->conn, 0, conn_el, offset_el_,
                kappa_f, alpha_T, offset_ac_, -T0_, rt, gpu);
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

    // ---- and now the already-assembled mass terms ---------------------------
    // hat <- M hat in place: hat_ is not read again after this
    kernels::apply_massinv(View<Real,1>(hat, nu),
                           View<const Real,1>(mass_u_.data_handle(), nu), gpu);
    if(acsol) {
        kernels::apply_massinv(View<Real,1>(hat + A.offset_x(), nx),
                               View<const Real,1>(mass_x_.data_handle(), nx), gpu);
    }

    // C (b0 Theta + Theta.), built in the Theta block of hat_, which the Newmark
    // history above never writes
    View<Real,1> that(hat + A.offset_t(), nt);
    kernels::spmat_copy_scaled(cn_.b0, htsol->theta, that, gpu);
    kernels::spmat_axpy(Real(1), theta_dot_, that, gpu);
    kernels::apply_massinv(that, htsol->mass(), gpu);

    kernels::spmat_axpy(Real(1), View<const Real,1>(hat_.data_handle(), hat_.extent(0)),
                        rhs_, gpu);
}


/**
 * @brief advance the coupled system one step
 *
 * Unlike ASISolver::iterate_time there is no stage loop and no traction exchange:
 * the whole coupling lives in SpMatOpTASI, and one GMRES solve produces
 * U_{n+1}, X_{n+1} and Theta_{n+1} together.
 *
 * Time labelling follows the explicit solvers so that seismogram sample `it`
 * means the same thing in every solver: the loads are sampled at
 * t = t0 + it*dt and the resulting state is recorded as sample `it`.
 */
void TASISolver::iterate_time(int it, bool interp_seismograms)
{
    const auto &param = elsol->param;
    const Real dt = param.dt;
    const Real t = param.t0 + it * dt;

    // time-dependent boundary data for this step
    elsol->bc_ptr->read();
    if(acsol) acsol->bc_ptr->read();
    if(htsol->bc()) htsol->bc()->read();

    // warm start from the state entering the step. It needs no constraining: the
    // previous step ended with apply_state_constraints_(), and the identity rows
    // pin x_c = rhs_c whatever the initial guess holds there. (Constraining the
    // state here would also be wrong in time: read() above has already loaded
    // the boundary data of t_{n+1}.)
    this->gather_state_(sol_);

    // heat.pdf (30), then (29)
    this->assemble_rhs_(t);
    this->apply_constraints_(rhs_);

    // warm-started from the current state: consecutive steps differ by O(dt),
    // so the previous solution is a much better guess than zero
    gmres_iters_last = gmres_preconditioned(
        *spmat_ptr_, *prec_ptr_,
        View<const Real,1>(rhs_.data_handle(), rhs_.extent(0)), sol_,
        gmres_rtol, gmres_maxiter, gmres_restart, false);
    gmres_iters_total += gmres_iters_last;

    this->apply_constraints_(sol_);

    // ---- Newmark and Crank-Nicolson updates, heat.pdf (26) and (28) --------
    // The formulas belong to the schemes, not here; both are applied to the
    // sub-solvers' OWN arrays, which is why the scheme objects hold no storage.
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

    cn_.advance(View<const Real,1>(s + A.offset_t(), A.size_t()),
                View<Real,1>(htsol->theta.data_handle(), A.size_t()),
                View<Real,1>(theta_dot_.data_handle(), A.size_t()));

    // the updates recomputed every rate, so constrain the whole state
    this->apply_state_constraints_();

    if(interp_seismograms && param.SIMU_TYPE == 'F') {
        this->compute_seismograms(it);
    }
}


void TASISolver::forward_simulation()
{
    const auto &param = elsol->param;
    const int nt = param.nt;
    const int myrank = mpi::rank();
    auto start = std::chrono::steady_clock::now();

    if(myrank == 0) {
        fmt::print("\ntime scheme: {} (monolithic TASI, heat.pdf 29), nt = {}, dt = {}\n",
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
