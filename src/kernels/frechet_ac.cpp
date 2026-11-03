#include "constants.hpp"
#include "tensor.hpp"
#include "kernels/frechet_ac.hpp"

namespace WaveSem3D {

namespace kernels {

// gpu declare: device counterparts live in gpu/frechet_ac.cu. Without WSEM_USE_GPU
// these are no-op stubs so the host dispatch below can call them
// unconditionally; with WSEM_USE_GPU they resolve to the real launchers.
void compute_rho_kl_ac_gpu(
    Real dt,
    View<const Real,3> b_displ,
    View<const Real,3> a_accel,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_hess_kl_ac_gpu(
    Real dt,
    View<const Real,3> b_accel,
    View<const Real,3> a_accel,
    View<Real,2> hess_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_noatt_kl_ac_gpu(
    Real dt,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<Real,2> kappa_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_att_kl_ac_gpu(
    Real dt, int NSLS,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const Real,3> a_att_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_k_dqi,
    View<Real,2> kappa_kl,
    View<Real,2> Qk_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/**
 * @brief Accumulate the density kernel, -dt rho u . a, Boundary_kernel.pdf (5.5).
 * @param dt Time-step factor used in temporal accumulation.
 * @param b_displ Backward fluid displacement grad(chi)/rho, shape (nspec, NDIM, N).
 * @param a_accel Adjoint fluid acceleration, shape (nspec, NDIM, N).
 * @param xrho Density at GLL points, shape (nspec, N).
 * @param rho_kl In/out kernel with respect to ln(rho), shape (nspec, N).
 */
void compute_rho_kl_ac(
    Real dt,
    View<const Real,3> b_displ,
    View<const Real,3> a_accel,
    View<const Real,2> xrho,
    View<Real,2> rho_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    using constants::NDIM;
    const int nspec = static_cast<int>(rho_kl.extent(0));
    if (nspec <= 0) return;

    if(gpu_mode) {
        compute_rho_kl_ac_gpu(dt, b_displ, a_accel, xrho, rho_kl);
        return;
    }

    for(int ispec = 0; ispec < nspec; ++ispec) {
    for(int q = 0; q < NGLLEM; ++q) {
        Real s = 0;
        for (int d = 0; d < NDIM; ++d) {
            s += b_displ(ispec, d, q) * a_accel(ispec, d, q);
        }
        rho_kl(ispec, q) += -dt * xrho(ispec, q) * s;
    }}
}

/**
 * @brief Accumulate the pseudo-Hessian kernel from backward and adjoint accelerations.
 * @param dt Time-step factor used in temporal accumulation.
 * @param b_accel Backward fluid acceleration, shape (nspec, NDIM, N).
 * @param a_accel Adjoint fluid acceleration, shape (nspec, NDIM, N).
 * @param hess_kl In/out Hessian kernel accumulator, shape (nspec, N).
 */
void compute_hess_kl_ac(
    Real dt,
    View<const Real,3> b_accel,
    View<const Real,3> a_accel,
    View<Real,2> hess_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    using constants::NDIM;
    const int nspec = static_cast<int>(hess_kl.extent(0));
    if (nspec <= 0) return;

    if(gpu_mode) {
        compute_hess_kl_ac_gpu(dt, b_accel, a_accel, hess_kl);
        return;
    }

    for(int ispec = 0; ispec < nspec; ++ispec) {
    for(int q = 0; q < NGLLEM; ++q) {
        Real s = 0;
        for (int d = 0; d < NDIM; ++d) {
            s += b_accel(ispec, d, q) * a_accel(ispec, d, q);
        }
        hess_kl(ispec, q) += s * dt;
    }}
}

/**
 * @brief Accumulate the bulk-modulus kernel, -dt kappa^-1 chi chi..^adj, Boundary_kernel.pdf (5.5).
 * @param dt Time-step factor used in temporal accumulation.
 * @param b_chi Backward potential, shape (ndof).
 * @param a_ddchi Adjoint potential second derivative, shape (ndof).
 * @param conn Connectivity, shape (nspec, N).
 * @param xkappa Bulk modulus at GLL points, shape (nspec, N).
 * @param kappa_kl In/out kernel with respect to ln(kappa), shape (nspec, N).
 */
void compute_noatt_kl_ac(
    Real dt,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<Real,2> kappa_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    const int nspec = static_cast<int>(kappa_kl.extent(0));
    if (nspec <= 0) return;

    if(gpu_mode) {
        compute_noatt_kl_ac_gpu(dt, b_chi, a_ddchi, conn, xkappa, kappa_kl);
        return;
    }

    for(int ispec = 0; ispec < nspec; ++ispec) {
    for(int q = 0; q < NGLLEM; ++q) {
        const int inode = conn(ispec, q);
        kappa_kl(ispec, q) += -dt * b_chi(inode) * a_ddchi(inode) / xkappa(ispec, q);
    }}
}

/**
 * @brief Accumulate the attenuating bulk-modulus and quality-factor kernels.
 *
 * CPML.pdf (7.10) gives J * chi.. = [scale_kappa chi.. + sum_p Dfac_k g^p] / kappa, so
 * this is the kernel of compute_noatt_kl_ac() with chi..^adj replaced by that memory
 * form, and Qk_kl is the same with the factors' derivatives with respect to Q^-1 from
 * set_sls_model_dqi(is_modulus = false), the compliance form of (6.50). With
 * scale_kappa = 1 and Dfac_k = 0, kappa_kl reduces to compute_noatt_kl_ac().
 *
 * @param dt Time-step factor used in temporal accumulation.
 * @param NSLS Number of standard linear solid mechanisms.
 * @param b_chi Backward potential, shape (ndof).
 * @param a_ddchi Adjoint potential second derivative, shape (ndof).
 * @param a_att_ddchi Adjoint memory variables g^p, element-wise, shape (nspec, NSLS, N).
 * @param conn Connectivity, shape (nspec, N).
 * @param xkappa Modulus at the reference frequency, shape (nspec, N).
 * @param scale_kappa Unrelaxed compliance factor J_U/J_0, shape (nspec, N).
 * @param scale_kappa_dqi dQ^{-1} of scale_kappa, shape (nspec, N).
 * @param Dfac_k (J_R/J_0) a_p w_p, shape (nspec, NSLS, N).
 * @param Dfac_k_dqi dQ^{-1} of Dfac_k, shape (nspec, NSLS, N).
 * @param kappa_kl In/out kernel with respect to ln(kappa), shape (nspec, N).
 * @param Qk_kl In/out kernel with respect to Q^-1, shape (nspec, N).
 */
void compute_att_kl_ac(
    Real dt, int NSLS,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const Real,3> a_att_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_k_dqi,
    View<Real,2> kappa_kl,
    View<Real,2> Qk_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    const int nspec = static_cast<int>(kappa_kl.extent(0));
    if (nspec <= 0) return;

    if(gpu_mode) {
        compute_att_kl_ac_gpu(dt, NSLS, b_chi, a_ddchi, a_att_ddchi, conn, xkappa,
            scale_kappa, scale_kappa_dqi, Dfac_k, Dfac_k_dqi, kappa_kl, Qk_kl);
        return;
    }

    for(int ispec = 0; ispec < nspec; ++ispec) {
    for(int q = 0; q < NGLLEM; ++q) {
        const int inode = conn(ispec, q);
        Real s = scale_kappa(ispec, q) * a_ddchi(inode);
        Real s_dqi = scale_kappa_dqi(ispec, q) * a_ddchi(inode);
        for (int p = 0; p < NSLS; ++p) {
            s += Dfac_k(ispec, p, q) * a_att_ddchi(ispec, p, q);
            s_dqi += Dfac_k_dqi(ispec, p, q) * a_att_ddchi(ispec, p, q);
        }
        const Real w = -dt * b_chi(inode) / xkappa(ispec, q);
        kappa_kl(ispec, q) += w * s;
        Qk_kl(ispec, q) += w * s_dqi;
    }}
}

} // namespace kernels
} // namespace WaveSem3D
