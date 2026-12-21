#include "solver/gravity/GravitySolver.hpp"
#include "kernels/gravity.hpp"
#include "kernels/bc_impl.hpp"
#include "kernels/spmat_blas.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"

#include <fmt/base.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace WaveSem3D
{

namespace {
// above these solve_reference() prints a warning
constexpr double FLUID_RESIDUAL_WARN = 1.0e-3;   // ||rho_F g - grad p0|| / ||rho_F g||
constexpr double TRACE_WARN = 5.0e-3;            // rms error of tr(H) / (4 pi G <rho>)
}

void SpMatOpGravity::
stiffness(View<const Real,1> x, View<Real,1> y) const
{
    detail::fill(y, 0.0, gpu::stream_compute);

    View<Real,2> y2(y.data_handle(), nrows, 1);

    // The halo is mandatory (initialize() aborts without one): Adotx runs once
    // per CG iteration, and Mesh::synchronize() is a blocking gather that would
    // serialise the hot path instead of overlapping with the interior phase.
    for(int iphase = 0; iphase < 2; iphase ++) {
        const int nphys = static_cast<int>(MaterialType::SIZE);
        for(int iph = 0; iph < nphys; iph ++) {
            if(!use_material_[iph]) continue;
            const auto &b = mesh_->material_batches[iph];

            int istart = b.start_index;
            int n = b.cnt_reg_mpi + b.cnt_pml_mpi;
            if(iphase == 1) {
                istart += n;
                n = b.cnt_reg_inner + b.cnt_pml_inner;
            }
            if(n == 0) continue;

            kernels::add_poisson_stiffness(
                x,
                mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat,
                mesh_->d_is_inf_elem, y, istart, n, gpu::GPU_MODE
            );
        }

        // start the exchange after phase 0; phase 1 overlaps it
        if(iphase == 0) {
            halo_ptr_->async_send(y2);
        }
    }
    halo_ptr_->async_update(y2);
}

void SpMatOpGravity::
Adotx(View<const Real,1> x, View<Real,1> y) const
{
    stiffness(x, y);
    if(tied_) tied_->average(y);
    if(floating_) floating_->remove_mean(y);

    // Dirichlet far-field rows are the identity, imposed AFTER the halo assembly
    // so every rank owning the node (and only it) sets it. This is what removes
    // the constant null space of the pure-stiffness pressure operator.
    kernels::apply_dirichlet_identity(fixed_nodes_,
                                      View<const Real,2>(x.data_handle(), nrows, 1),
                                      View<Real,2>(y.data_handle(), nrows, 1), gpu::GPU_MODE);
}

void GravitySolver::
rhs_send()
{
    if(!enabled_) return;
    halo_ptr_->async_send(View<const Real,2>(rhs.data_handle(), ndof_, 1));
}

void GravitySolver::
rhs_recv()
{
    if(!enabled_) return;
    halo_ptr_->async_update(View<Real,2>(rhs.data_handle(), ndof_, 1));
}

int GravitySolver::
solve(View<Real,1> x, View<Real,1> b, bool warm_start)
{
    if(!enabled_) {
        detail::fill(x, 0.0);
        return 0;
    }
    // Dirichlet far-field: the outer identity rows require a zero load and, for
    // a warm start, a zero initial value there.
    kernels::apply_dirichlet_zero(kptr_->fixed_nodes_,
                                  View<Real,2>(b.data_handle(), ndof_, 1),
                                  gpu::GPU_MODE);
    if(warm_start) {
        kernels::apply_dirichlet_zero(kptr_->fixed_nodes_,
                                      View<Real,2>(x.data_handle(), ndof_, 1),
                                      gpu::GPU_MODE);
    }
    if(!warm_start) {
        detail::fill(x, 0.0, gpu::stream_compute);
    }
    niter_last = kptr_->cg(b, x, tol_, maxiter_, false);
    if(!kptr_->converged() && mpi::rank() == 0) {
        fmt::print("GravitySolver::solve: WARNING the Poisson solve did not "
                   "converge in {} iterations\n", niter_last);
    }
    return niter_last;
}

/**
 * @brief Step 1: the Poisson load of Eq. 74,
 *        rhs = -4 pi G int rho0 psi dV, assembled across ranks and zeroed on
 *        the Dirichlet far-field nodes.
 */
void GravitySolver::
assemble_potential_load_()
{
    using namespace constants;

    // K phi0 = -4 pi G int rho0 psi dV
    detail::fill(rhs, 0.0);
    View<Real,2> rhs2(rhs.data_handle(), ndof_, 1);
    for(int iphase = 0; iphase < 2; iphase ++) {
        const int nphys = static_cast<int>(MaterialType::SIZE);
        for(int iph = 0; iph < nphys; iph ++) {
            const auto &b = mesh_->material_batches[iph];

            int istart = b.start_index;
            int n = b.cnt_reg_mpi + b.cnt_pml_mpi;
            if(iphase == 1) {
                istart += n;
                n = b.cnt_reg_inner + b.cnt_pml_inner;
            }
            if(n == 0) continue;

            kernels::assemble_poisson_mass_source(
                rho_elem_, four_pi_G_, mesh_->d_conn, mesh_->d_jacodet,
                mesh_->d_is_inf_elem, rhs, istart, n, gpu::GPU_MODE);
        }

        if(iphase == 0) {
            halo_ptr_->async_send(View<const Real,2>(rhs.data_handle(), ndof_, 1));
        }
    }
    halo_ptr_->async_update(rhs2);

    // Dirichlet far-field: the outer nodes are pinned to zero (identity rows of
    // the operator), so their load and initial guess must be zero too
    kernels::apply_dirichlet_zero(kptr_->fixed_nodes_,
                                  View<Real,2>(rhs.data_handle(), ndof_, 1),
                                  gpu::GPU_MODE);

}

/**
 * @brief Step 2: seed phi0 with the analytic monopole of Eq. 74.
 */
void GravitySolver::
monopole_initial_guess_()
{
    using namespace constants;

    // Initial guess: the monopole of Eq. 74, i.e. the analytic potential of a
    // homogeneous sphere carrying the model's total mass. phi0 is dominated by
    // it, so starting there removes the slowest CG mode up front. The far field
    // Phi -> 0 is imposed on the Dirichlet surface, which the mapped infinite
    // element carries out to r = 2 R_in/(1 - zeta_last); the guess only has to
    // be consistent with it, which -GM/r is.
    {
        const Real* wgll = libgll::wgll_elem.data();
        // Accumulate in double and reduce in double. This is a sum of ~1e6
        // terms whose split across ranks is set by the partition, so a float
        // accumulator makes the initial guess -- and therefore the whole CG
        // trajectory -- depend on the rank count (~1e-4 relative at NP=2 vs 4).
        double Mloc = 0.0, Rloc = 0.0;
        for(int e = 0; e < nspec_; e ++) {
            for(int q = 0; q < NGLLEM; q ++) {
                const Real rr = h_rho_elem_(e, q);
                if(rr == 0) continue;
                Mloc += static_cast<double>(rr) * mesh_->jacodet(e, q) * wgll[q];
                const int in = mesh_->conn(e, q);
                double r2 = 0;
                for(int d = 0; d < NDIM; d ++) { const double c = mesh_->globcoord(in,d); r2 += c*c; }
                Rloc = std::max(Rloc, std::sqrt(r2));
            }
        }
        double M = 0.0, Rhs = 0.0;
        mpi::sum_all(&Mloc, &M, 1);
        mpi::max_all(&Rloc, &Rhs, 1);
        if(Rhs <= 0.0) Rhs = 1.0;
        const double Gnd = static_cast<double>(four_pi_G_) / (4.0 * M_PI);

        std::vector<Real> h_phi(ndof_);
        for(int in = 0; in < ndof_; in ++) {
            double r2 = 0;
            for(int d = 0; d < NDIM; d ++) { const double c = mesh_->globcoord(in,d); r2 += c*c; }
            const double r = std::sqrt(r2);
            if(r <= Rhs) {
                h_phi[in] = static_cast<Real>(-Gnd * M * (3.0*Rhs*Rhs - r2) / (2.0*Rhs*Rhs*Rhs));
            } else {
                h_phi[in] = static_cast<Real>(-Gnd * M / r);
            }
        }
        View<Real,1> h_view(h_phi.data(), ndof_);
        detail::deep_copy(phi0, h_view);
    }
    kernels::apply_dirichlet_zero(kptr_->fixed_nodes_,
                                  View<Real,2>(phi0.data_handle(), ndof_, 1),
                                  gpu::GPU_MODE);
}

/**
 * @brief Step 3: phi0 -> the nodal reference gravity g (Eq. 78).
 */
void GravitySolver::
project_gravity_()
{
    using namespace constants;

    // g = -grad(phi0 + Psi), L2-projected onto the mesh NODES with lumped volume
    // weights so the stored gravity field is continuous at shared nodes
    // (Eq. 78, Psi = -1/2[Omega^2|x|^2 - (Omega.x)^2]).
    //
    // One pass: gradient of phi0, the centrifugal term, and the lumped-weight
    // nodal accumulation of Eq. 78, with nothing element-sized allocated --
    // the kernel keeps the gradient on its own stack. The numerator lands in
    // g_node and the denominator in rhs, which is free between the potential
    // solve above and the pressure load below.
    detail::fill(g_node, 0.0);
    detail::fill(rhs, 0.0);
    kernels::project_reference_gravity(
        phi0, mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat, d_globcoord,
        OMEGA_[0], OMEGA_[1], OMEGA_[2], mesh_->d_is_inf_elem,
        g_node, rhs, 0, nspec_, gpu::GPU_MODE);

    // Assemble both across the ranks sharing each node, then divide. Two
    // blocking exchanges rather than one packed buffer: this runs once, and the
    // packed (ndof,NDIM+1) buffer it replaces was the only reason for a second
    // PhysicsHalo.
    //
    // Mesh::synchronize() is host-side MPI, so both arrays are staged onto host
    // memory first. g_node has a mirror; rhs does not, so the denominator gets a
    // plain host temporary for the length of the exchange. Without a GPU
    // h_g_node IS g_node, so that copy is skipped rather than made onto itself.
    std::vector<Real> vol_buf(ndof_);
    View<Real,1> vol_h(vol_buf.data(), ndof_);
    if(gpu::GPU_MODE) detail::deep_copy(h_g_node, g_node);
    detail::deep_copy(vol_h, rhs);

    mesh_->synchronize(h_g_node.data_handle(), NDIM);
    mesh_->synchronize(vol_h.data_handle(), 1);

    // divide in place, then push the result back to the device
    for(int in = 0; in < ndof_; in ++) {
        const Real d = vol_h(in);
        for(int i = 0; i < NDIM; i ++) {
            h_g_node(in, i) = (d > 0.0) ? h_g_node(in, i) / d : 0.0;
        }
    }
    if(gpu::GPU_MODE) detail::deep_copy(g_node, h_g_node);

}

/**
 * @brief Step 4: g -> H = the symmetric part of grad(g), element by element (Eq. 79).
 */
void GravitySolver::
compute_gravity_gradient_()
{
    // H_ij from the nodal g, Eq. 79. One kernel: it gathers each
    // component at the element's nodes, differentiates it and writes H in a
    // single pass, so nothing element-sized is allocated here.
    kernels::compute_gravity_gradient(
        g_node, mesh_->d_conn, mesh_->d_jacomat, mesh_->d_is_inf_elem,
        H, 0, nspec_, gpu::GPU_MODE);
}

/**
 * @brief The pressure load rhs = int rho0 g . grad(psi) dV over the elements of the
 *        given materials, assembled across ranks.
 */
void GravitySolver::
assemble_pressure_load_(const std::vector<uint8_t> &use)
{
    detail::fill(rhs, 0.0);
    View<Real,2> rhs2(rhs.data_handle(), ndof_, 1);
    for(int iphase = 0; iphase < 2; iphase ++) {
        const int nphys = static_cast<int>(MaterialType::SIZE);
        for(int iph = 0; iph < nphys; iph ++) {
            if(!use[iph]) continue;
            const auto &b = mesh_->material_batches[iph];

            int istart = b.start_index;
            int n = b.cnt_reg_mpi + b.cnt_pml_mpi;
            if(iphase == 1) {
                istart += n;
                n = b.cnt_reg_inner + b.cnt_pml_inner;
            }
            if(n == 0) continue;

            kernels::assemble_pressure_source(
                rho_elem_, g_node, mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat,
                mesh_->d_is_inf_elem, rhs, istart, n, gpu::GPU_MODE);
        }

        if(iphase == 0) {
            halo_ptr_->async_send(View<const Real,2>(rhs.data_handle(), ndof_, 1));
        }
    }
    halo_ptr_->async_update(rhs2);
}

/**
 * @brief Step 5: the reference pressure p0 from g and the density, Elasto_Gravity.pdf
 *        Eqs. (82)-(90), in two stages.
 *
 * 1. The fluid is in hydrostatic balance, grad(ph) = rho_F g. Its least-squares form
 *
 *        (grad ph, grad v)_F = (rho_F g, grad v)_F        for every fluid v
 *
 *    with natural boundaries is solved on the fluid alone, so that nothing the solid
 *    does can enter the fluid pressure. ph = 0 where the fluid meets the vacuum; a
 *    fluid system that does not is left with an unknown constant C_k (85).
 *
 * 2. The solid pressure minimises |grad(p) - rho_S g| over the solid (86), with p = 0
 *    on the pressure-free exterior and p = ph + C_k on the contacts of fluid system k:
 *
 *        (grad p, grad v)_S = (rho_S g, grad v)_S,        Eq. (88)
 *
 *    v taking one common value on those contacts, which gives C_k its equation (90).
 *    Discretely, with Q the mean over the contacts of each system,
 *
 *        (Q K_S Q) y = Q (b_S - K_S ph),       p = ph + y, y = C_k on the contacts.
 *
 * Then C_k is added to the rest of fluid system k. Any gauge of ph will do: a shift of
 * it is taken up by C_k.
 */
bool GravitySolver::
solve_pressure()
{
    if(!enabled_) return true;
    build_pressure_operators_();

    MemoryPool pool;
    auto y  = pool.addDevice<Real>("GravitySolver/py", ndof_);
    auto kp = pool.addDevice<Real>("GravitySolver/kp", ndof_);

    // 1. the fluid: p0 = ph on it and 0 elsewhere. The Jacobi preconditioner lets the
    //    iterates drift along a constant null vector, so the solutions are projected
    //    too: p0 then has one definite gauge, the one pressure_adjoint() transposes
    detail::fill(p0, 0.0);
    niter_pressure_[0] = 0;
    bool conv = true;
    if(nfluid_sys_ > 0) {
        assemble_pressure_load_(kf_ptr_->use_material_);
        kf_ptr_->project(rhs);
        niter_pressure_[0] = kf_ptr_->cg(rhs, p0, tol_, maxiter_, verbose_cg_);
        conv = kf_ptr_->converged();
        kf_ptr_->project(p0);
    }

    // 2. the solid. K_S reads ph on the contacts only: no solid element has another
    //    fluid node
    assemble_pressure_load_(ks_ptr_->use_material_);
    if(nfluid_sys_ > 0) {
        ks_ptr_->stiffness(p0, kp);
        kernels::spmat_axpy(-1.0, kp, rhs, gpu::GPU_MODE);
    }
    ks_ptr_->project(rhs);
    detail::fill(y, 0.0);
    niter_pressure_[1] = ks_ptr_->cg(rhs, y, tol_, maxiter_, verbose_cg_);
    conv = ks_ptr_->converged() && conv;
    ks_ptr_->project(y);

    std::vector<double> C;
    ks_ptr_->tied_->means(y, C);
    kernels::spmat_axpy(1.0, y, p0, gpu::GPU_MODE);
    fluid_interior_.add(p0, C);
    gpu::sync_compute_stream();
    return conv;
}

/**
 * @brief Produce the whole reference field, step by step. Each step is a method
 *        of its own above; this is only the order they run in and the two CG
 *        solves that sit between them.
 */
void GravitySolver::
solve_reference()
{
    // initialize() builds nothing when gravity is off, so every pointer below is
    // null. solve() already returns early on this; without the same check here a
    // disabled-gravity config segfaults in the halo instead of saying so.
    if(!enabled_) {
        if(mpi::rank() == 0) {
            fmt::print("GravitySolver: gravity is disabled in config.yaml "
                       "([gravity].enabled); no reference field is produced.\n");
        }
        return;
    }

    // K phi0 = -4 pi G int rho0 psi dV
    this->assemble_potential_load_();
    this->monopole_initial_guess_();
    const int niter = kptr_->cg(rhs, phi0, tol_, maxiter_, verbose_cg_);
    const bool conv_phi = kptr_->converged();

    // phi0 -> g -> H
    this->project_gravity_();
    this->compute_gravity_gradient_();

    // g -> p0, the fluid first, then the solid
    const bool conv_p = this->solve_pressure();

    // r_h = rho0 g - grad(p0). In the fluid it has to vanish (82): what is left is the
    // discretisation error, or a density that is not constant on the equipotentials
    // (83), for which no hydrostatic state exists. In the solid it is the residual (91)
    // of the pressure-only approximation, which is zero only if the body is
    // hydrostatic.
    const double rh_f = this->hydrostatic_residual_(kf_ptr_->use_material_);
    const double rh_s = this->hydrostatic_residual_(ks_ptr_->use_material_);

    if(mpi::rank() == 0) {
        fmt::print("\nGravitySolver: reference potential solved, CG iterations = {}\n", niter);
        fmt::print("GravitySolver: reference pressure solved, CG iterations = {} (fluid), "
                   "{} (solid)\n", niter_pressure_[0], niter_pressure_[1]);
        const Real O2 = OMEGA_[0]*OMEGA_[0] + OMEGA_[1]*OMEGA_[1] + OMEGA_[2]*OMEGA_[2];
        fmt::print("GravitySolver: 4 pi G' = {:e}, |Omega'| = {:e}\n",
                   four_pi_G_, std::sqrt(O2));
        fmt::print("GravitySolver: hydrostatic residual ||rho0 g - grad p0|| / "
                   "||rho0 g|| = {:.3e} (fluid, Eq. 82), {:.3e} (solid, Eq. 91)\n", rh_f, rh_s);
        if(rh_f > FLUID_RESIDUAL_WARN) {
            fmt::print("GravitySolver: WARNING the fluid is not in hydrostatic balance "
                       "(residual above {:.0e}): its density has to be constant on the "
                       "equipotentials of the model's own gravity (Eq. 83), with a density "
                       "jump given as two rows at one radius in a 1-D profile; or the "
                       "fluid is under-resolved\n", FLUID_RESIDUAL_WARN);
        }
        if(!conv_phi || !conv_p) {
            fmt::print("GravitySolver: WARNING the reference {} solve did NOT "
                       "converge to tol = {:e} in {} iterations; the reference "
                       "field is not trustworthy!\n",
                       !conv_phi ? "potential" : "pressure", tol_, maxiter_);
        }
        if(!kptr_->has_fixed_) {
            fmt::print("GravitySolver: WARNING no '{}' boundary surface: the "
                       "Poisson operator has no far-field condition!\n", fixed_surface_);
        }
    }
    this->report_gravity_trace_();
}

/**
 * @brief ||rho0 g - grad(p0)|| / ||rho0 g|| over the elements of the given materials.
 *        In an exact solid equilibrium this equals ||div(tau0)||/||rho0 g||; a small
 *        value does not by itself prove that tau0 is small.
 */
double GravitySolver::
hydrostatic_residual_(const std::vector<uint8_t> &use)
{
    // Per material batch. The kernel keeps grad(p0) on its own stack, so nothing is
    // allocated here.
    double sum[2] = {0.0, 0.0};
    for(int iph = 0; iph < static_cast<int>(MaterialType::SIZE); iph ++) {
        if(!use[iph]) continue;
        const auto &b = mesh_->material_batches[iph];
        const int n = b.cnt_reg_mpi + b.cnt_pml_mpi + b.cnt_reg_inner + b.cnt_pml_inner;
        if(n == 0) continue;
        kernels::hydrostatic_residual(
            p0, rho_elem_, g_node,
            mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat,
            mesh_->d_is_inf_elem, sum[0], sum[1], b.start_index, n, gpu::GPU_MODE);
    }
    mpi::sum_all(sum, sum, 2);
    return (sum[1] > 0.0) ? std::sqrt(sum[0] / sum[1]) : 0.0;
}

/**
 * @brief Print how well tr(H) = -4 pi G rho0 + 2 Omega^2 (Poisson's equation, Eqs.
 *        74-79) is met in each region: the volume-weighted rms and the largest pointwise
 *        error, relative to 4 pi G times the mean density of the region (of the body,
 *        for the vacuum).
 *
 * H is the derivative of the projected g, so this is the one internal check of the whole
 * reference gravity, and it is local: a vacuum element much thicker than the top of the
 * body shows up here, in the solid.
 */
void GravitySolver::
report_gravity_trace_()
{
    using namespace constants;
    if(gpu::GPU_MODE) detail::deep_copy2D(h_H, H);
    const Real* wgll = libgll::wgll_elem.data();
    const double O2 = (double)OMEGA_[0]*OMEGA_[0] + (double)OMEGA_[1]*OMEGA_[1]
                    + (double)OMEGA_[2]*OMEGA_[2];

    // fluid, solid, vacuum (its infinite elements left out: their quadrature volume is
    // unbounded)
    const char *name[3] = {"fluid", "solid", "vacuum"};
    double sum[9] = {0.0}, emax[3] = {0.0};     // per region: volume, mass, error^2
    for(int e = 0; e < nspec_; e ++) {
        if(mesh_->is_inf_elem[e]) continue;
        const int m = mesh_->elem_mat_type[e];
        const int r = m == static_cast<int>(MaterialType::FLUID) ? 0
                    : m == static_cast<int>(MaterialType::GRAVITY) ? 2 : 1;
        for(int q = 0; q < NGLLEM; q ++) {
            const double w = (double)mesh_->jacodet(e, q) * wgll[q];
            const double rho = h_rho_elem_(e, q);
            const double tr = (double)h_H(e,0,0,q) + h_H(e,1,1,q) + h_H(e,2,2,q);
            const double err = tr + (double)four_pi_G_ * rho - 2.0 * O2;
            sum[3*r] += w;
            sum[3*r + 1] += w * rho;
            sum[3*r + 2] += w * err * err;
            emax[r] = std::max(emax[r], std::abs(err));
        }
    }
    mpi::sum_all(sum, sum, 9);
    mpi::max_all(emax, emax, 3);
    if(mpi::rank() != 0 || four_pi_G_ <= 0) return;

    const double body_rho = (sum[1] + sum[4]) / (sum[0] + sum[3]);
    for(int r = 0; r < 3; r ++) {
        if(sum[3*r] <= 0.0) continue;
        const double ref = four_pi_G_ * (r == 2 ? body_rho : sum[3*r + 1] / sum[3*r]);
        if(ref <= 0.0) continue;
        const double rms = std::sqrt(sum[3*r + 2] / sum[3*r]) / ref;
        fmt::print("GravitySolver: tr(H) + 4 pi G rho - 2 Omega^2 in the {}: rms {:.2e}, "
                   "max {:.2e} of 4 pi G <rho>\n", name[r], rms, emax[r] / ref);
        if(r != 2 && rms > TRACE_WARN) {
            fmt::print("GravitySolver: WARNING the gravity gradient in the {} is not "
                       "resolved (rms above {:.0e}); refine the mesh, or check that the "
                       "first vacuum element is as thick as the top one of the body "
                       "(tools/wsem, --vacuum-grading)\n", name[r], TRACE_WARN);
        }
    }
}

} // namespace WaveSem3D
