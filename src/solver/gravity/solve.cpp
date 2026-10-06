#include "solver/gravity/GravitySolver.hpp"
#include "kernels/gravity.hpp"
#include "kernels/bc_impl.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"

#include <fmt/base.h>

#include <cstdlib>
#include <cmath>
#include <vector>

namespace WaveSem3D
{

// Gravity assembly helpers. They are only used by the operator and reference
// solve below, so they stay file-local instead of leaking into the header.
namespace
{

/**
 * @brief Assemble one phase (0 = MPI boundary, 1 = interior) of the Poisson
 *        stiffness over every material batch. Mirrors accumulate_heat_stiffness.
 *        Accumulates into `y`, which the caller must zero first.
 */
// void accumulate_poisson_stiffness(
//     const Mesh &mesh,
//     View<const Real,1> x,
//     View<Real,1> y,
//     int iphase,
//     bool gpu_mode,
//     bool material_only)
// {
//     const int nphys = static_cast<int>(MaterialType::SIZE);
//     for(int iph = 0; iph < nphys; iph ++) {
//         if(material_only && iph == static_cast<int>(MaterialType::GRAVITY)) continue;
//         const auto &b = mesh.material_batches[iph];

//         int istart = b.start_index;
//         int n = b.cnt_reg_mpi + b.cnt_pml_mpi;
//         if(iphase == 1) {
//             istart += n;
//             n = b.cnt_reg_inner + b.cnt_pml_inner;
//         }
//         if(n == 0) continue;

//         kernels::add_poisson_stiffness(
//             x, mesh.d_conn, mesh.d_jacodet, mesh.d_jacomat,
//             mesh.d_is_inf_elem, y, istart, n, gpu_mode);
//     }
// }

/**
 * @brief Assemble one phase of the mass source -4 pi G int rho psi dV.
 */
void accumulate_poisson_mass_source(
    const Mesh &mesh,
    View<const Real,2> rho,
    Real four_pi_G,
    View<Real,1> y,
    int iphase,
    bool gpu_mode)
{
    const int nphys = static_cast<int>(MaterialType::SIZE);
    for(int iph = 0; iph < nphys; iph ++) {
        const auto &b = mesh.material_batches[iph];

        int istart = b.start_index;
        int n = b.cnt_reg_mpi + b.cnt_pml_mpi;
        if(iphase == 1) {
            istart += n;
            n = b.cnt_reg_inner + b.cnt_pml_inner;
        }
        if(n == 0) continue;

        kernels::assemble_poisson_mass_source(
            rho, four_pi_G, mesh.d_conn, mesh.d_jacodet,
            mesh.d_is_inf_elem, y, istart, n, gpu_mode);
    }
}

/**
 * @brief Assemble one phase of the pressure LS source int rho0 g . grad(psi) dV
 *        (Elasto_Gravity.pdf Eq. 74, natural Neumann BC).
 */
void accumulate_pressure_source(
    const Mesh &mesh,
    View<const Real,2> rho,
    View<const Real,2> g_node,
    View<Real,1> y,
    int iphase,
    bool gpu_mode)
{
    const int nphys = static_cast<int>(MaterialType::SIZE);
    for(int iph = 0; iph < nphys; iph ++) {
        // Eq. 74 is posed on the material domain only
        if(iph == static_cast<int>(MaterialType::GRAVITY)) continue;
        const auto &b = mesh.material_batches[iph];

        int istart = b.start_index;
        int n = b.cnt_reg_mpi + b.cnt_pml_mpi;
        if(iphase == 1) {
            istart += n;
            n = b.cnt_reg_inner + b.cnt_pml_inner;
        }
        if(n == 0) continue;

        kernels::assemble_pressure_source(
            rho, g_node, mesh.d_conn, mesh.d_jacodet, mesh.d_jacomat,
            mesh.d_is_inf_elem, y, istart, n, gpu_mode);
    }
}

} // namespace

void SpMatOpGravity::
Adotx(View<const Real,1> x, View<Real,1> y) const
{
    detail::fill(y, 0.0);

    View<Real,2> y2(y.data_handle(), nrows, 1);

    // The halo is mandatory (initialize() aborts without one): Adotx runs once
    // per CG iteration, and Mesh::synchronize() is a blocking gather that would
    // serialise the hot path instead of overlapping with the interior phase.
    for(int iphase = 0; iphase < 2; iphase ++) {
        // accumulate_poisson_stiffness(*mesh_, x, y, iphase, gpu::GPU_MODE,
        //                              material_only_);

        const int nphys = static_cast<int>(MaterialType::SIZE);
        for(int iph = 0; iph < nphys; iph ++) {
            if(material_only_ && iph == static_cast<int>(MaterialType::GRAVITY)) continue;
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

    // Dirichlet far-field rows are the identity, imposed AFTER the halo assembly
    // so every rank owning the node (and only it) sets it. This is what removes
    // the constant null space of the pure-stiffness pressure operator.
    kernels::apply_dirichlet_identity(fixed_nodes_,
                                      View<const Real,2>(x.data_handle(), nrows, 1),
                                      y2, gpu::GPU_MODE);
}

void GravitySolver::
assemble_rhs()
{
    if(!enabled_) return;
    halo_ptr_->sync_data(View<Real,2>(rhs.data_handle(), ndof_, 1));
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
        detail::fill(x, 0.0);
    }
    niter_last = kptr_->cg(b, x, tol_, maxiter_, false);
    if(!kptr_->converged() && mpi::rank() == 0) {
        fmt::print("GravitySolver::solve: WARNING the Poisson solve did not "
                   "converge in {} iterations\n", niter_last);
    }
    return niter_last;
}

/**
 * @brief Step 1: the Poisson load of Eq. 66,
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
        accumulate_poisson_mass_source(
            *mesh_, rho_elem_, four_pi_G_, rhs, iphase, gpu::GPU_MODE);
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
 * @brief Step 2: seed phi0 with the analytic monopole of Eq. 66.
 */
void GravitySolver::
monopole_initial_guess_()
{
    using namespace constants;

    // Initial guess: the monopole of Eq. 66, i.e. the analytic potential of a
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
 * @brief Step 3: phi0 -> the nodal reference gravity g (Eqs. 68-69).
 */
void GravitySolver::
project_gravity_()
{
    using namespace constants;

    // g = -grad(phi0 + Psi), L2-projected onto the mesh NODES with lumped volume
    // weights so the stored gravity field is continuous at shared nodes
    // (Eqs. 68-69, Psi = -1/2[Omega^2|x|^2 - (Omega.x)^2]).
    //
    // One pass: gradient of phi0, the centrifugal term, and the lumped-weight
    // nodal accumulation of Eqs. 68-69, with nothing element-sized allocated --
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
    detail::deep_copy(vol_h, View<const Real,1>(rhs.data_handle(), ndof_));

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
 * @brief Step 4: g -> H_ij = d_j g_i, element by element (Eq. 69).
 */
void GravitySolver::
compute_gravity_gradient_()
{
    // H_ij = d_j g_i from the nodal g, Eq. 69. One kernel: it gathers each
    // component at the element's nodes, differentiates it and writes H in a
    // single pass, so nothing element-sized is allocated here.
    kernels::compute_gravity_gradient(
        g_node, mesh_->d_conn, mesh_->d_jacomat, mesh_->d_is_inf_elem,
        H, 0, nspec_, gpu::GPU_MODE);
}

/**
 * @brief Step 5: the pressure least-squares load of Eq. 74,
 *        rhs = int_{+S} rho0 g . grad(psi) dV over the material domain,
 *        assembled across ranks and zeroed on the pressure-free surface.
 */
void GravitySolver::
assemble_pressure_load_()
{
    using namespace constants;

    // Reference pressure, Elasto_Gravity.pdf Section 5.2. The constrained
    // projection of Eq. 72 is posed on the MATERIAL domain only,
    //   int_{+S} grad(v).grad(p0) dV = int_{+S} rho0 g.grad(v) dV      (Eq. 74)
    // with the trial space of Eq. 72-73: continuous across welded interfaces,
    // p0 = 0 on the pressure-free exterior surface, and p0S = p0F on every
    // fluid-solid boundary. Continuity of the SEM space gives the last one for
    // free, and it also makes the fluid part exact: rho_F g is a gradient there,
    // so the Eq. 74 residual vanishes on the fluid and the solution reproduces
    // the exact hydrostatic balance grad(p0F) = rho_F g of Eq. 75. The vacuum
    // carries no reference pressure and is excluded from both the operator and
    // the load.
    // reuse the shared rhs buffer for the pressure source
    detail::fill(rhs, 0.0);
    View<Real,2> rhs2(rhs.data_handle(), ndof_, 1);
    for(int iphase = 0; iphase < 2; iphase ++) {
        accumulate_pressure_source(*mesh_, rho_elem_, g_node, rhs, iphase,
                                   gpu::GPU_MODE);
        if(iphase == 0) {
            halo_ptr_->async_send(View<const Real,2>(rhs.data_handle(), ndof_, 1));
        }
    }
    halo_ptr_->async_update(rhs2);

    // p0 = 0 on the pressure-free exterior surface (identity rows): the vacuum
    // region, whose material-side nodes are that surface
    kernels::apply_dirichlet_zero(kp_ptr_->fixed_nodes_,
                                  View<Real,2>(rhs.data_handle(), ndof_, 1),
                                  gpu::GPU_MODE);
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

    // Kp p0 = int rho0 g . grad(psi) dV on the material domain
    this->assemble_pressure_load_();
    detail::fill(p0, 0.0);
    const int niter_p = kp_ptr_->cg(rhs, p0, tol_, maxiter_, false);
    const bool conv_p = kp_ptr_->converged();

    // Eq. 76: r_h = rho0 g - grad(p0), the diagnostic of the pressure-only
    // reference stress. Reported relative to ||rho0 g||.
    const Real rh = this->hydrostatic_residual_();

    if(mpi::rank() == 0) {
        fmt::print("\nGravitySolver: reference potential solved, CG iterations = {}\n", niter);
        fmt::print("GravitySolver: reference pressure solved, CG iterations = {}\n", niter_p);
        const Real O2 = OMEGA_[0]*OMEGA_[0] + OMEGA_[1]*OMEGA_[1] + OMEGA_[2]*OMEGA_[2];
        fmt::print("GravitySolver: 4 pi G' = {:e}, |Omega'| = {:e}\n",
                   four_pi_G_, std::sqrt(O2));
        fmt::print("GravitySolver: hydrostatic residual ||rho0 g - grad p0|| / "
                   "||rho0 g|| = {:.3e}  (Eq. 76)\n", rh);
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
        if(!has_free_surface_) {
            fmt::print("GravitySolver: WARNING the model has no vacuum region, "
                       "so the reference pressure has no pressure-free surface; "
                       "it is only defined up to a constant!\n");
        }
    }
}

/**
 * @brief Eq. 76 diagnostic: ||rho0 g - grad(p0)|| / ||rho0 g||, integrated over
 *        the material domain. In an exact equilibrium this equals ||div(tau0)||;
 *        a small value does not by itself prove that tau0 is small.
 */
Real GravitySolver::
hydrostatic_residual_()
{
    using namespace constants;

    // Per material batch, skipping the vacuum: it carries no reference pressure
    // and is excluded from Eq. 74. The kernel keeps grad(p0) on its own stack,
    // so nothing is allocated here.
    double num = 0.0, den = 0.0;
    for(int iph = 0; iph < static_cast<int>(MaterialType::SIZE); iph ++) {
        if(iph == static_cast<int>(MaterialType::GRAVITY)) continue;
        const auto &b = mesh_->material_batches[iph];
        const int n = b.cnt_reg_mpi + b.cnt_pml_mpi + b.cnt_reg_inner + b.cnt_pml_inner;
        if(n == 0) continue;
        kernels::hydrostatic_residual(
            View<const Real,1>(p0.data_handle(), ndof_), rho_elem_, g_node,
            mesh_->d_conn, mesh_->d_jacodet, mesh_->d_jacomat,
            mesh_->d_is_inf_elem, num, den, b.start_index, n, gpu::GPU_MODE);
    }

    double gnum = 0.0, gden = 0.0;
    mpi::sum_all(&num, &gnum, 1);
    mpi::sum_all(&den, &gden, 1);
    return (gden > 0.0) ? static_cast<Real>(std::sqrt(gnum / gden)) : Real(0.0);
}

} // namespace WaveSem3D
