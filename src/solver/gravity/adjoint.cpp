#include "solver/gravity/GravitySolver.hpp"
#include "kernels/bc_impl.hpp"
#include "kernels/gravity.hpp"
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
 *     Kp p0  = (rho g, grad psi)   on the material domain, p0 = 0 on the vacuum
 *
 * so with Lam_p0 = dJ/dp0 and Lam_g = dJ/dg (both nodal, NOT yet summed across
 * ranks), its transpose is
 *
 *     Kp a_p = Lam_p0;     K_rho += rho g.grad(a_p);   Lam_g += w J rho grad(a_p)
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
    const Real* wgll3d = libgll::wgll_elem.data();
    const View<const uint8_t,1> is_inf(mesh_->is_inf_elem.data(), mesh_->nelmnts);
    // the reference gravity and density as host arrays (aliases of g_node and
    // rho_elem_ without a GPU)
    if(gpu::GPU_MODE) this->sync_reference_host();
    const View<const Real,2> g = h_g_node;
    const View<const Real,2> rho = h_rho_elem_;

    // 1. Kp a_p = Lam_p0
    mesh_->synchronize(lam_p0.data_handle(), 1);
    std::vector<Real> ap_v(ndof_, 0.0);
    View<Real,1> ap(ap_v.data(), ndof_);
    const bool conv_p = solve_staged_(*kp_ptr_, lam_p0, ap);

    // its pairing with the pressure load (rho g, grad psi) on the material domain
    std::vector<Real> grad_v((size_t)NDIM * NGLLEM);
    for(int iph = 0; iph < static_cast<int>(MaterialType::SIZE); ++iph) {
        if(iph == static_cast<int>(MaterialType::GRAVITY)) continue;
        const auto &b = mesh_->material_batches[iph];
        const int n = b.cnt_reg_mpi + b.cnt_pml_mpi + b.cnt_reg_inner + b.cnt_pml_inner;
        for(int e = b.start_index; e < b.start_index + n; ++e) {
            View<Real,3> ge(grad_v.data(), 1, NDIM, NGLLEM);
            View<const uint8_t,1> inf1(is_inf.data_handle() + e, 1);
            kernels::compute_scalar_gradient(
                View<const Real,1>(ap.data_handle(), ndof_),
                View<const int,2>(&mesh_->conn(e,0), 1, NGLLEM),
                View<const Real,4>(&mesh_->jacomat(e,0,0,0), 1, NDIM, NDIM, NGLLEM),
                inf1, ge, 0, 1, false);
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
    }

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
