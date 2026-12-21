#include "solver/gravity/GravitySolver.hpp"
#include "kernels/bc_impl.hpp"
#include "kernels/gravity.hpp"
#include "kernels/spmat_blas.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"
#include "share/quadrature/libgll.hpp"
#include "constants.hpp"

#include <fmt/base.h>
#include <vector>

namespace WaveSem3D
{

/**
 * @brief pull the sensitivities to g and p0 back through the reference stage,
 *        into the density kernel (stage 4 of .claude/plans/gasi-adjoint.md)
 *
 * The reference stage (solve_reference) is linear in rho except for the rho g
 * of the pressure load:
 *
 *     K phi0 = -4 pi G (rho, psi)
 *     g      = vol^-1 sum w J (-grad(phi0) - grad(Psi)) l      (lumped projection)
 *     p0     = solve_pressure(g, rho)                  (fluid first, then solid)
 *
 * so with Lam_p0 = dJ/dp0 and Lam_g = dJ/dg (both nodal, NOT yet summed across
 * ranks), its transpose is (Elasto_Gravity.pdf Eqs. 150, 156-158)
 *
 *     K_rho, Lam_g += pressure_adjoint(Lam_p0)
 *     Lam_phi = -sum w J (Lam_g/vol) . grad(l)          (assembled Lam_g)
 *     K a_phi = Lam_phi;   K_rho += -4 pi G rho a_phi
 *
 * K_rho is per mesh element and GLL point (a density per ln rho), and gets the
 * same w J-free form as the other kernels. Both operators are symmetric with
 * identity rows and columns on their fixed nodes, so the adjoint solves are the
 * forward ones with the right-hand side zeroed there.
 *
 * Runs once per adjoint run. The element loops are on the host, over the HOST mesh
 * arrays and the h_ mirrors of the reference field (on a CPU run these are the
 * same memory as the device views); the two Krylov solves run where the operators
 * live, i.e. on the device under GPU_MODE (solve_staged_). See
 * .claude/plans/gasi-gpu-adjoint.md, 2.3.
 *
 * @param lam_g   HOST, shape(ndof,NDIM), rank-local partial sums; overwritten
 * @param lam_p0  HOST, shape(ndof), rank-local partial sums; overwritten
 * @param rho_kl  HOST, shape(nspec,NGLLEM), mesh element order, accumulated
 */
void GravitySolver::
reference_adjoint(View<Real,2> lam_g, View<Real,1> lam_p0, View<Real,2> rho_kl)
{
    using namespace constants;
    const View<const uint8_t,1> is_inf(mesh_->is_inf_elem.data(), mesh_->nelmnts);
    // the density as a host array (an alias of rho_elem_ without a GPU)
    const View<const Real,2> rho = h_rho_elem_;

    // 1. the pressure stage
    mesh_->synchronize(lam_p0.data_handle(), 1);
    const bool conv_p = pressure_adjoint(lam_p0, lam_g, rho_kl);

    // 2. Lam_phi from the lumped projection, with the assembled Lam_g and volume
    mesh_->synchronize(lam_g.data_handle(), NDIM);
    std::vector<Real> num_v((size_t)ndof_ * NDIM, 0.0), vol_v(ndof_, 0.0), zero_v(ndof_, 0.0);
    kernels::project_reference_gravity(
        View<const Real,1>(zero_v.data(), ndof_), mesh_->conn, mesh_->jacodet,
        mesh_->jacomat, mesh_->globcoord, 0, 0, 0, is_inf,
        View<Real,2>(num_v.data(), ndof_, NDIM), View<Real,1>(vol_v.data(), ndof_),
        0, nspec_, false);
    mesh_->synchronize(vol_v.data(), 1);
    for(int in = 0; in < ndof_; ++in) {
        for(int i = 0; i < NDIM; ++i) {
            lam_g(in, i) = vol_v[in] > 0 ? lam_g(in, i) / vol_v[in] : Real(0);
        }
    }
    std::vector<Real> lphi_v(ndof_, 0.0);
    View<Real,1> lphi(lphi_v.data(), ndof_);
    kernels::project_reference_gravity_adjoint(lam_g, mesh_->conn, mesh_->jacodet,
                                               mesh_->jacomat, is_inf, lphi, 0, nspec_);

    // 3. K a_phi = Lam_phi, paired with -4 pi G (rho, psi)
    mesh_->synchronize(lphi.data_handle(), 1);
    std::vector<Real> aphi_v(ndof_, 0.0);
    View<Real,1> aphi(aphi_v.data(), ndof_);
    const bool conv_phi = solve_staged_(*kptr_, lphi, aphi);
    for(int e = 0; e < nspec_; ++e) {
        for(int q = 0; q < NGLLEM; ++q) {
            rho_kl(e, q) += -four_pi_G_ * rho(e, q) * aphi(mesh_->conn(e, q));
        }
    }

    if(mpi::rank() == 0 && (!conv_p || !conv_phi)) {
        fmt::print("GravitySolver::reference_adjoint: WARNING the adjoint {} solve did not "
                   "converge to {:e}\n", !conv_p ? "pressure" : "potential", tol_);
    }
}

/**
 * @brief transpose of solve_pressure(), Elasto_Gravity.pdf Eqs. (156)-(157)
 *
 * p0 = ph + C_k on fluid system k, ph + y in the solid (y = C_k on the contacts), with
 * K_F ph = b_F and (Q K_S Q) y = Q (b_S - K_S ph). Reversing the two stages, with
 * L = dJ/dp0,
 *
 *     (Q K_S Q) z = Q L',    L' = L in the solid; on the contacts of system k the sum of
 *                            L over ALL nodes of the system, since C_k moves them all
 *     K_F a = L - K_S z      on the fluid, zero where it meets the vacuum
 *
 * and z, a pair with the loads b_S, b_F = (rho g, grad psi):
 *
 *     solid:  K_rho += rho g.grad(z),   Lam_g += w J rho grad(z)
 *     fluid:  K_rho += rho g.grad(a),   Lam_g += w J rho grad(a)
 *
 * The right-hand side of a floating system has zero sum by the equation of its C_k, so
 * the singular K_F is consistent here too; its pseudo-inverse is symmetric, hence the
 * same solve as forward.
 *
 * @param lam_p0  HOST, shape(ndof), assembled across ranks
 * @param lam_g   HOST, shape(ndof,NDIM), rank-local partial sums, accumulated
 * @param rho_kl  HOST, shape(nspec,NGLLEM), mesh element order, accumulated
 */
bool GravitySolver::
pressure_adjoint(View<const Real,1> lam_p0, View<Real,2> lam_g, View<Real,2> rho_kl)
{
    using namespace constants;
    build_pressure_operators_();

    MemoryPool pool;
    auto L = pool.addDevice<Real>("GravitySolver/padj_L", ndof_);
    auto b = pool.addDevice<Real>("GravitySolver/padj_b", ndof_);
    auto z = pool.addDevice<Real>("GravitySolver/padj_z", ndof_);
    auto a = pool.addDevice<Real>("GravitySolver/padj_a", ndof_);
    detail::deep_copy(L, lam_p0);

    // the solid, transposed first
    const NodeGroups &tied = *ks_ptr_->tied_;
    std::vector<double> s;
    fluid_system_.means(L, s);
    for(int k = 0; k < nfluid_float_; k ++) {
        // the sum over the system as equal shares of its contact nodes
        s[k] = tied.count(k) > 0 ? s[k] * fluid_system_.count(k) / tied.count(k) : 0.0;
    }
    kernels::spmat_copy_scaled(1.0, L, b, gpu::GPU_MODE);
    tied.assign(b, s);
    ks_ptr_->project(b);
    detail::fill(z, 0.0);
    ks_ptr_->cg(b, z, tol_, maxiter_, verbose_cg_);
    bool conv = ks_ptr_->converged();

    // then the fluid
    detail::fill(a, 0.0);
    if(nfluid_sys_ > 0) {
        ks_ptr_->stiffness(z, b);
        kernels::spmat_scal(Real(-1), b, gpu::GPU_MODE);
        kernels::spmat_axpy(1.0, L, b, gpu::GPU_MODE);
        kf_ptr_->project(b);
        kf_ptr_->cg(b, a, tol_, maxiter_, verbose_cg_);
        conv = kf_ptr_->converged() && conv;
    }

    // their pairings with the loads, on the host
    gpu::sync_compute_stream();
    std::vector<Real> z_v(ndof_), a_v(ndof_), grad_v((size_t)NDIM * NGLLEM);
    detail::deep_copy(View<Real,1>(z_v.data(), ndof_), z);
    detail::deep_copy(View<Real,1>(a_v.data(), ndof_), a);
    if(gpu::GPU_MODE) detail::deep_copy(h_g_node, g_node);
    const View<const Real,2> g = h_g_node;
    const View<const Real,2> rho = h_rho_elem_;
    const Real* wgll3d = libgll::wgll_elem.data();
    for(int e = 0; e < nspec_; ++e) {
        const int m = mesh_->elem_mat_type[e];
        if(m == static_cast<int>(MaterialType::GRAVITY)) continue;
        const std::vector<Real> &u = m == static_cast<int>(MaterialType::FLUID) ? a_v : z_v;
        View<Real,3> ge(grad_v.data(), 1, NDIM, NGLLEM);
        kernels::compute_scalar_gradient(
            View<const Real,1>(u.data(), ndof_),
            View<const int,2>(&mesh_->conn(e,0), 1, NGLLEM),
            View<const Real,4>(&mesh_->jacomat(e,0,0,0), 1, NDIM, NDIM, NGLLEM),
            View<const uint8_t,1>(mesh_->is_inf_elem.data() + e, 1), ge, 0, 1, false);
        for(int q = 0; q < NGLLEM; ++q) {
            const int gn = mesh_->conn(e, q);
            const Real r = rho(e, q);
            const Real Jw = mesh_->jacodet(e, q) * wgll3d[q];
            Real gda = 0;
            for(int i = 0; i < NDIM; ++i) {
                gda += g(gn, i) * ge(0, i, q);
                lam_g(gn, i) += Jw * r * ge(0, i, q);
            }
            rho_kl(e, q) += r * gda;
        }
    }
    return conv;
}

/**
 * @brief op x = b for HOST b (assembled; its fixed rows are zeroed here, in place
 *        on the CPU) and HOST x (initial guess in, solution out), from a cold start
 *
 * Without a GPU this is the plain host solve. Under GPU_MODE the operator is a
 * device operator (SpMatOpBase picks its backend at construction, and its fixed
 * nodes and preconditioner are device arrays), so b and x are staged through two
 * device vectors: ndof values each way, once per solve. Returns converged().
 */
bool GravitySolver::
solve_staged_(SpMatOpGravity &op, View<Real,1> b, View<Real,1> x)
{
    if(!gpu::GPU_MODE) {
        kernels::apply_dirichlet_zero(op.fixed_nodes_, View<Real,2>(b.data_handle(), ndof_, 1), false);
        op.cg(b, x, tol_, maxiter_, false);
        return op.converged();
    }
    MemoryPool pool;
    auto d_b = pool.addDevice<Real>("GravitySolver/adjoint_rhs", ndof_);
    auto d_x = pool.addDevice<Real>("GravitySolver/adjoint_sol", ndof_);
    detail::deep_copy(d_b, b);
    detail::deep_copy(d_x, x);
    kernels::apply_dirichlet_zero(op.fixed_nodes_, View<Real,2>(d_b.data_handle(), ndof_, 1), true);
    op.cg(d_b, d_x, tol_, maxiter_, false);
    // the solve queues on the compute stream; the copy back is on the default one
    gpu::sync_compute_stream();
    detail::deep_copy(x, d_x);
    return op.converged();
}

} // namespace WaveSem3D
