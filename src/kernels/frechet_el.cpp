#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D {

namespace kernels {

// gpu declare: device counterparts live in gpu/frechet_el.cu. Without WSEM_USE_GPU
// these are no-op stubs so the host dispatch below can call them
// unconditionally; with WSEM_USE_GPU they resolve to the real launchers.
void compute_rho_kl_el_gpu(
    Real dt,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_hess_kl_el_gpu(
    Real dt,
    View<const int,2> conn,
    View<const Real,2> b_accel,
    View<const Real,2> a_accel,
    View<Real,2> hess_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_noatt_kl_iso_el_gpu(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_noatt_kl_aniso_el_gpu(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<Real,3> cij_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_att_kl_iso_el_gpu(
    Real dt, int NSLS,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_mu,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,2> scale_mu_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_m,
    View<const Real,3> Dfac_k_dqi,
    View<const Real,3> Dfac_m_dqi,
    View<const Real,4> M_st,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_att_kl_aniso_el_gpu(
    Real dt, int NSLS,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,3> xcij,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_mu,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,2> scale_mu_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_m,
    View<const Real,3> Dfac_k_dqi,
    View<const Real,3> Dfac_m_dqi,
    View<const Real,4> M_st,
    View<Real,3> cij_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/**
 * @brief Load one Voigt-ordered strain tensor from element-local storage.
 * @param eps Strain-like field with shape (nelmnts, 6, NGLLEM).
 * @param ispec Element index.
 * @param q Local GLL index within the element.
 * @param exx Output normal strain component xx.
 * @param eyy Output normal strain component yy.
 * @param ezz Output normal strain component zz.
 * @param eyz Output shear strain component yz.
 * @param exz Output shear strain component xz.
 * @param exy Output shear strain component xy.
 */
static inline void load_eps_voigt(View<const Real,3>& eps, int ispec, int q,
                    Real& exx, Real& eyy, Real& ezz,
                    Real& eyz, Real& exz, Real& exy)
{
    // Voigt ordering used throughout kernels: [xx, yy, zz, yz, xz, xy].
    exx = eps(ispec, 0, q);
    eyy = eps(ispec, 1, q);
    ezz = eps(ispec, 2, q);
    eyz = eps(ispec, 3, q);
    exz = eps(ispec, 4, q);
    exy = eps(ispec, 5, q);
}


/**
 * @brief Accumulate the density Frechet kernel on elastic elements, -dt rho u . a,
 *        CPML.pdf (6.34), with respect to ln(rho) like the kappa and mu kernels.
 * @param dt Time-step factor used in temporal accumulation.
 * @param b_displ Backward/adjoint displacement field at global nodes, shape (nnode, NDIM).
 * @param a_accel Forward acceleration field at global nodes, shape (nnode, NDIM).
 * @param conn Element connectivity from (ispec, q) to global node index, shape (nelmnts, NGLLEM).
 * @param xrho Elemental density sampled at GLL points, shape (nelmnts, NGLLEM).
 * @param rho_kl In/out density kernel accumulator, shape (nelmnts, NGLLEM).
 */
void compute_rho_kl_el(
    Real dt,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<Real,2> rho_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    using constants::NDIM;
    const int nelmnts = static_cast<int>(rho_kl.extent(0));
    const int ntotal = nelmnts * NGLLEM;
    if (ntotal <= 0) return;

    if(gpu_mode) {
        compute_rho_kl_el_gpu(dt, b_displ, a_accel, conn, xrho, rho_kl);
        return;
    }

    for(int idx = 0; idx < ntotal; ++idx) {
        const int ispec = idx / NGLLEM;
        const int q = idx - ispec * NGLLEM;
        const int inode = conn(ispec, q);
        const Real x = xrho(ispec, q);

        Real s = 0;
        for (int d = 0; d < NDIM; ++d) {
            s += b_displ(inode, d) * a_accel(inode, d);
        }
        rho_kl(ispec, q) += -dt * x * s;
    }
}

/**
 * @brief Accumulate Hessian-like kernel term from forward/adjoint accelerations.
 * @param dt Time-step factor used in temporal accumulation.
 * @param conn Element connectivity from (ispec, q) to global node index, shape (nelmnts, NGLLEM).
 * @param b_accel Backward/adjoint acceleration field at global nodes, shape (nnode, NDIM).
 * @param a_accel Forward acceleration field at global nodes, shape (nnode, NDIM).
 * @param hess_kl In/out Hessian kernel accumulator, shape (nelmnts, NGLLEM).
 */
void compute_hess_kl_el(
    Real dt,
    View<const int,2> conn,
    View<const Real,2> b_accel,
    View<const Real,2> a_accel,
    View<Real,2> hess_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    using constants::NDIM;
    const int nelmnts = static_cast<int>(hess_kl.extent(0));
    const int ntotal = nelmnts * NGLLEM;
    if (ntotal <= 0) return;

    if(gpu_mode) {
        compute_hess_kl_el_gpu(dt, conn, b_accel, a_accel, hess_kl);
        return;
    }

    for(int idx = 0; idx < ntotal; ++idx) {
        const int ispec = idx / NGLLEM;
        const int q = idx - ispec * NGLLEM;

        const int inode = conn(ispec, q);

        Real s = 0;
        for (int d = 0; d < NDIM; ++d) {
            s += b_accel(inode, d) * a_accel(inode, d) * dt;
        }
        hess_kl(ispec, q) += s;
    }
}

/**
 * @brief Accumulate isotropic no-attenuation Frechet kernels for kappa and mu.
 * @param dt Time-step factor used in temporal accumulation.
 * @param b_eps Backward/adjoint strain in Voigt order, shape (nelmnts, 6, NGLLEM).
 * @param a_eps Forward strain in Voigt order, shape (nelmnts, 6, NGLLEM).
 * @param xkappa Bulk modulus sampled at GLL points, shape (nelmnts, NGLLEM).
 * @param xmu Shear modulus sampled at GLL points, shape (nelmnts, NGLLEM).
 * @param kappa_kl In/out bulk-modulus kernel accumulator, shape (nelmnts, NGLLEM).
 * @param mu_kl In/out shear-modulus kernel accumulator, shape (nelmnts, NGLLEM).
 */
void compute_noatt_kl_iso_el(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    const int nelmnts = static_cast<int>(kappa_kl.extent(0));
    const int ntotal = nelmnts * NGLLEM;
    if (ntotal <= 0) return;

    if(gpu_mode) {
        compute_noatt_kl_iso_el_gpu(dt, b_eps, a_eps, xkappa, xmu, kappa_kl, mu_kl);
        return;
    }

    for(int idx = 0; idx < ntotal; ++idx) {
        const int ispec = idx / NGLLEM;
        const int q = idx - ispec * NGLLEM;

        Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
        Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
        load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
        load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

        const Real mu = xmu(ispec, q);
        const Real kappa = xkappa(ispec, q);

        const Real b_div = b_exx + b_eyy + b_ezz;
        const Real a_div = a_exx + a_eyy + a_ezz;

        // Isotropic split: volumetric (kappa) sensitivity depends on trace-strain product.
        kappa_kl(ispec, q) += -dt * kappa * b_div * a_div;

        // Deviatoric (mu) term uses tensor inner product with engineering-shear convention.
        mu_kl(ispec, q) += -dt * Real(2.0) * mu *
            (a_exx * b_exx + a_eyy * b_eyy + a_ezz * b_ezz
            + Real(2.0) * (a_exz * b_exz + a_exy * b_exy + a_eyz * b_eyz)
            - Real(1.0 / 3.0) * b_div * a_div);
    }
}

/**
 * @brief Accumulate anisotropic no-attenuation Frechet kernel entries in Voigt form.
 * @param dt Time-step factor used in temporal accumulation.
 * @param b_eps Backward/adjoint strain in Voigt order, shape (nelmnts, 6, NGLLEM).
 * @param a_eps Forward strain in Voigt order, shape (nelmnts, 6, NGLLEM).
 * @param cij_kl In/out anisotropic stiffness kernel accumulator, shape (nelmnts, 21, NGLLEM).
 */
void compute_noatt_kl_aniso_el(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<Real,3> cij_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    const int nelmnts = static_cast<int>(cij_kl.extent(0));
    const int ntotal = nelmnts * NGLLEM;
    if (ntotal <= 0) return;

    if(gpu_mode) {
        compute_noatt_kl_aniso_el_gpu(dt, b_eps, a_eps, cij_kl);
        return;
    }

    for(int idx = 0; idx < ntotal; ++idx) {
        const int ispec = idx / NGLLEM;
        const int q = idx - ispec * NGLLEM;

        Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
        Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
        load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
        load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

        // 21 stored entries are the upper-triangular C_ij in 6x6 Voigt form. Each is the
        // derivative of e_b^T C e_a, so an off-diagonal C_ij appears in both products, and
        // the shears are engineering, as the Voigt product expects.
        const Real a_gyz = Real(2.0) * a_eyz, a_gxz = Real(2.0) * a_exz, a_gxy = Real(2.0) * a_exy;
        const Real b_gyz = Real(2.0) * b_eyz, b_gxz = Real(2.0) * b_exz, b_gxy = Real(2.0) * b_exy;
        cij_kl(ispec, 0,  q) += -dt * a_exx * b_exx;
        cij_kl(ispec, 1,  q) += -dt * (a_eyy * b_exx + a_exx * b_eyy);
        cij_kl(ispec, 2,  q) += -dt * (a_ezz * b_exx + a_exx * b_ezz);
        cij_kl(ispec, 3,  q) += -dt * (a_gyz * b_exx + a_exx * b_gyz);
        cij_kl(ispec, 4,  q) += -dt * (a_gxz * b_exx + a_exx * b_gxz);
        cij_kl(ispec, 5,  q) += -dt * (a_gxy * b_exx + a_exx * b_gxy);
        cij_kl(ispec, 6,  q) += -dt * a_eyy * b_eyy;
        cij_kl(ispec, 7,  q) += -dt * (a_ezz * b_eyy + a_eyy * b_ezz);
        cij_kl(ispec, 8,  q) += -dt * (a_gyz * b_eyy + a_eyy * b_gyz);
        cij_kl(ispec, 9,  q) += -dt * (a_gxz * b_eyy + a_eyy * b_gxz);
        cij_kl(ispec, 10, q) += -dt * (a_gxy * b_eyy + a_eyy * b_gxy);
        cij_kl(ispec, 11, q) += -dt * a_ezz * b_ezz;
        cij_kl(ispec, 12, q) += -dt * (a_gyz * b_ezz + a_ezz * b_gyz);
        cij_kl(ispec, 13, q) += -dt * (a_gxz * b_ezz + a_ezz * b_gxz);
        cij_kl(ispec, 14, q) += -dt * (a_gxy * b_ezz + a_ezz * b_gxy);
        cij_kl(ispec, 15, q) += -dt * a_gyz * b_gyz;
        cij_kl(ispec, 16, q) += -dt * (a_gxz * b_gyz + a_gyz * b_gxz);
        cij_kl(ispec, 17, q) += -dt * (a_gxy * b_gyz + a_gyz * b_gxy);
        cij_kl(ispec, 18, q) += -dt * a_gxz * b_gxz;
        cij_kl(ispec, 19, q) += -dt * (a_gxy * b_gxz + a_gxz * b_gxy);
        cij_kl(ispec, 20, q) += -dt * a_gxy * b_gxy;
    }
}

/**
 * @brief Accumulate isotropic attenuation-aware Frechet kernels.
 * @param dt Time-step factor used in temporal accumulation.
 * @param NSLS Number of standard linear solid mechanisms.
 * @param b_eps Backward/adjoint strain in Voigt order, shape (nelmnts, 6, NGLLEM).
 * @param a_eps Forward strain in Voigt order, shape (nelmnts, 6, NGLLEM).
 * @param xkappa Bulk modulus sampled at GLL points, shape (nelmnts, NGLLEM).
 * @param xmu Shear modulus sampled at GLL points, shape (nelmnts, NGLLEM).
 * @param scale_kappa Kappa scaling factor, shape (nelmnts, NGLLEM).
 * @param scale_mu Mu scaling factor, shape (nelmnts, NGLLEM).
 * @param scale_kappa_dqi dQ^{-1} scaling for kappa, shape (nelmnts, NGLLEM).
 * @param scale_mu_dqi dQ^{-1} scaling for mu, shape (nelmnts, NGLLEM).
 * @param Dfac_k SLS kappa factors, shape (nelmnts, NSLS, NGLLEM).
 * @param Dfac_m SLS mu factors, shape (nelmnts, NSLS, NGLLEM).
 * @param Dfac_k_dqi SLS dQ^{-1} kappa factors, shape (nelmnts, NSLS, NGLLEM).
 * @param Dfac_m_dqi SLS dQ^{-1} mu factors, shape (nelmnts, NSLS, NGLLEM).
 * @param M_st PHYSICAL memory variables in Voigt order, shape (nelmnts, NSLS, 6, NGLLEM).
 *             Under Newmark att_eps stores the shifted b, not this; see ViscoElastic.
 * @param kappa_kl In/out bulk-modulus kernel accumulator, shape (nelmnts, NGLLEM).
 * @param mu_kl In/out shear-modulus kernel accumulator, shape (nelmnts, NGLLEM).
 * @param Qk_kl In/out attenuation kernel for kappa quality factor, shape (nelmnts, NGLLEM).
 * @param Qm_kl In/out attenuation kernel for mu quality factor, shape (nelmnts, NGLLEM).
 */
void compute_att_kl_iso_el(
    Real dt, int NSLS,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_mu,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,2> scale_mu_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_m,
    View<const Real,3> Dfac_k_dqi,
    View<const Real,3> Dfac_m_dqi,
    View<const Real,4> M_st,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    const int nelmnts = static_cast<int>(kappa_kl.extent(0));
    const int ntotal = nelmnts * NGLLEM;
    if (ntotal <= 0) return;

    if(gpu_mode) {
        compute_att_kl_iso_el_gpu(dt, NSLS, b_eps, a_eps, xkappa, xmu,
            scale_kappa, scale_mu, scale_kappa_dqi, scale_mu_dqi,
            Dfac_k, Dfac_m, Dfac_k_dqi, Dfac_m_dqi, M_st,
            kappa_kl, mu_kl, Qk_kl, Qm_kl);
        return;
    }

    for(int idx = 0; idx < ntotal; ++idx) {
        const int ispec = idx / NGLLEM;
        const int q = idx - ispec * NGLLEM;

        Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
        Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
        load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
        load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

        const Real mu = xmu(ispec, q);
        const Real kappa = xkappa(ispec, q);

        const Real a_tr = a_exx + a_eyy + a_ezz;
        constexpr Real two_thirds = Real(2.0 / 3.0);
        constexpr Real two = Real(2.0);

        for (int istage = 0; istage < 4; ++istage) {
            Real sk = 0;
            Real sm = 0;

            // Four accumulation channels: kappa, Qk (dQ^{-1}), mu, Qm (dQ^{-1}).
            if (istage == 0) {
                sk = scale_kappa(ispec, q);
            } else if (istage == 1) {
                sk = scale_kappa_dqi(ispec, q);
            } else if (istage == 2) {
                sm = scale_mu(ispec, q);
            } else {
                sm = scale_mu_dqi(ispec, q);
            }

            Real sxx = (sk * kappa - two_thirds * mu * sm) * a_tr + two * mu * sm * a_exx;
            Real syy = (sk * kappa - two_thirds * mu * sm) * a_tr + two * mu * sm * a_eyy;
            Real szz = (sk * kappa - two_thirds * mu * sm) * a_tr + two * mu * sm * a_ezz;
            Real sxy = two * mu * sm * a_exy;
            Real sxz = two * mu * sm * a_exz;
            Real syz = two * mu * sm * a_eyz;

            // Add memory-variable (SLS) stress contributions for this stage.
            for (int p = 0; p < NSLS; ++p) {
                if (istage == 0) {
                    sk = Dfac_k(ispec, p, q);
                    sm = 0;
                } else if (istage == 1) {
                    sk = Dfac_k_dqi(ispec, p, q);
                    sm = 0;
                } else if (istage == 2) {
                    sk = 0;
                    sm = Dfac_m(ispec, p, q);
                } else {
                    sk = 0;
                    sm = Dfac_m_dqi(ispec, p, q);
                }

                const Real m_tr = M_st(ispec, p, 0, q)
                                + M_st(ispec, p, 1, q)
                                + M_st(ispec, p, 2, q);

                sxx += (sk * kappa - two_thirds * mu * sm) * m_tr + two * mu * sm * M_st(ispec, p, 0, q);
                syy += (sk * kappa - two_thirds * mu * sm) * m_tr + two * mu * sm * M_st(ispec, p, 1, q);
                szz += (sk * kappa - two_thirds * mu * sm) * m_tr + two * mu * sm * M_st(ispec, p, 2, q);
                sxy += two * mu * sm * M_st(ispec, p, 5, q);
                sxz += two * mu * sm * M_st(ispec, p, 4, q);
                syz += two * mu * sm * M_st(ispec, p, 3, q);
            }

            const Real out_mu = -(sxx * b_exx + syy * b_eyy + szz * b_ezz
                + two * sxy * b_exy + two * sxz * b_exz + two * syz * b_eyz) * dt;
            const Real out_kappa = -(sxx * b_exx + syy * b_eyy + szz * b_ezz) * dt;

            if (istage == 0) {
                kappa_kl(ispec, q) += out_kappa;
            } else if (istage == 1) {
                Qk_kl(ispec, q) += out_kappa;
            } else if (istage == 2) {
                mu_kl(ispec, q) += out_mu;
            } else {
                Qm_kl(ispec, q) += out_mu;
            }
        }
    }
}

/**
 * @brief Accumulate anisotropic attenuation-aware Frechet kernels, CPML.pdf (6.22), (6.34).
 *
 * The kernels pair the perturbed stress of the adjoint strain with the backward strain,
 * -dt * (dc * a_eps) : b_eps, where the stress law is the one
 * ViscoElastic::compute_stress_aniso() applies. Writing
 *     Tk  = scale_kappa tr(e) + sum_p Dfac_k tr(M^p)
 *     D_I = scale_mu (e_I - tr(e)/3) + sum_p Dfac_m (M^p_I - tr(M^p)/3),  I = xx,yy,zz
 *     G_I = scale_mu g_I + sum_p Dfac_m 2 M^p_I,                          I = yz,xz,xy
 * with g the engineering shear, that stress is linear in the 21 c_ij, also through
 * Ebar, mubar and Kbar, so each kernel entry is its derivative with respect to one c_ij,
 * attenuation held fixed. With scale = 1 and Dfac = 0 they reduce to the elastic
 * d/dc_ij (e_b^T C e_a), both off-diagonal products and engineering shears included.
 *
 * Qk_kl and Qm_kl take the derivative with respect to Q^-1 at fixed reference modulus,
 * the anelastic part of (6.50), so they use the dqi factors from set_sls_model_dqi() and
 * act on Kbar and on mubar, c44, c55, c66, the only moduli attenuation touches.
 *
 * @param dt Time-step factor used in temporal accumulation.
 * @param NSLS Number of standard linear solid mechanisms.
 * @param b_eps Backward/adjoint strain in Voigt order, tensor shears, shape (nelmnts, 6, N).
 * @param a_eps Forward strain in Voigt order, tensor shears, shape (nelmnts, 6, N).
 * @param xcij Voigt moduli, upper triangular, shape (nelmnts, 21, N).
 * @param scale_kappa Kappa scaling factor, shape (nelmnts, N).
 * @param scale_mu Mu scaling factor, shape (nelmnts, N).
 * @param scale_kappa_dqi dQ^{-1} scaling for kappa, shape (nelmnts, N).
 * @param scale_mu_dqi dQ^{-1} scaling for mu, shape (nelmnts, N).
 * @param Dfac_k SLS kappa factors, shape (nelmnts, NSLS, N).
 * @param Dfac_m SLS mu factors, shape (nelmnts, NSLS, N).
 * @param Dfac_k_dqi SLS dQ^{-1} kappa factors, shape (nelmnts, NSLS, N).
 * @param Dfac_m_dqi SLS dQ^{-1} mu factors, shape (nelmnts, NSLS, N).
 * @param M_st PHYSICAL memory variables of a_eps in Voigt order, shape (nelmnts, NSLS, 6, N).
 *             Under Newmark att_eps stores the shifted b, not this; see ViscoElastic.
 * @param cij_kl In/out stiffness kernel accumulator, shape (nelmnts, 21, N).
 * @param Qk_kl In/out attenuation kernel for bulk quality factor, shape (nelmnts, N).
 * @param Qm_kl In/out attenuation kernel for shear quality factor, shape (nelmnts, N).
 */
void compute_att_kl_aniso_el(
    Real dt, int NSLS,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,3> xcij,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_mu,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,2> scale_mu_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_m,
    View<const Real,3> Dfac_k_dqi,
    View<const Real,3> Dfac_m_dqi,
    View<const Real,4> M_st,
    View<Real,3> cij_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl,bool gpu_mode)
{
    using constants::NGLLEM;
    const int nelmnts = static_cast<int>(Qk_kl.extent(0));
    const int ntotal = nelmnts * NGLLEM;
    if (ntotal <= 0) return;

    if(gpu_mode) {
        compute_att_kl_aniso_el_gpu(dt, NSLS, b_eps, a_eps, xcij,
            scale_kappa, scale_mu, scale_kappa_dqi, scale_mu_dqi,
            Dfac_k, Dfac_m, Dfac_k_dqi, Dfac_m_dqi, M_st,
            cij_kl, Qk_kl, Qm_kl);
        return;
    }

    for(int idx = 0; idx < ntotal; ++idx) {
        const int ispec = idx / NGLLEM;
        const int q = idx - ispec * NGLLEM;

        Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
        Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
        load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
        load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

        constexpr Real two = Real(2.0);
        constexpr Real third = Real(1.0 / 3.0);
        constexpr Real four_ninths = Real(4.0 / 9.0);

        const Real a_tr = a_exx + a_eyy + a_ezz;
        const Real b_tr = b_exx + b_eyy + b_ezz;

        // engineering shears, as the Voigt product expects
        const Real a_gyz = two * a_eyz, a_gxz = two * a_exz, a_gxy = two * a_exy;
        const Real b_gyz = two * b_eyz, b_gxz = two * b_exz, b_gxy = two * b_exy;

        // attenuated strain measures, and the same with the Q^-1 derivative factors
        Real Tk = scale_kappa(ispec, q) * a_tr;
        Real Tk_dqi = scale_kappa_dqi(ispec, q) * a_tr;
        const Real sm = scale_mu(ispec, q);
        const Real sm_dqi = scale_mu_dqi(ispec, q);
        Real Dxx = sm * (a_exx - third * a_tr);
        Real Dyy = sm * (a_eyy - third * a_tr);
        Real Dzz = sm * (a_ezz - third * a_tr);
        Real Gyz = sm * a_gyz, Gxz = sm * a_gxz, Gxy = sm * a_gxy;
        Real Dxx_dqi = sm_dqi * (a_exx - third * a_tr);
        Real Dyy_dqi = sm_dqi * (a_eyy - third * a_tr);
        Real Dzz_dqi = sm_dqi * (a_ezz - third * a_tr);
        Real Gyz_dqi = sm_dqi * a_gyz, Gxz_dqi = sm_dqi * a_gxz, Gxy_dqi = sm_dqi * a_gxy;

        for (int p = 0; p < NSLS; ++p) {
            const Real mxx = M_st(ispec, p, 0, q), myy = M_st(ispec, p, 1, q), mzz = M_st(ispec, p, 2, q);
            const Real myz = M_st(ispec, p, 3, q), mxz = M_st(ispec, p, 4, q), mxy = M_st(ispec, p, 5, q);
            const Real m_tr = mxx + myy + mzz;
            const Real dk = Dfac_k(ispec, p, q), dm = Dfac_m(ispec, p, q);
            const Real dk_dqi = Dfac_k_dqi(ispec, p, q), dm_dqi = Dfac_m_dqi(ispec, p, q);

            Tk += dk * m_tr;
            Tk_dqi += dk_dqi * m_tr;
            Dxx += dm * (mxx - third * m_tr);
            Dyy += dm * (myy - third * m_tr);
            Dzz += dm * (mzz - third * m_tr);
            Gyz += dm * two * myz;
            Gxz += dm * two * mxz;
            Gxy += dm * two * mxy;
            Dxx_dqi += dm_dqi * (mxx - third * m_tr);
            Dyy_dqi += dm_dqi * (myy - third * m_tr);
            Dzz_dqi += dm_dqi * (mzz - third * m_tr);
            Gyz_dqi += dm_dqi * two * myz;
            Gxz_dqi += dm_dqi * two * mxz;
            Gxy_dqi += dm_dqi * two * mxy;
        }

        // shared by the three c_II (through Ebar and Kbar) and c44, c55, c66 (through mubar and Kbar)
        const Real ebar_term = third * (Tk - a_tr) * b_tr;
        const Real mubar_term = third * two * (a_tr * b_tr - (a_exx * b_exx + a_eyy * b_eyy + a_ezz * b_ezz)
                                + Dxx * b_exx + Dyy * b_eyy + Dzz * b_ezz)
                                - four_ninths * Tk * b_tr;

        cij_kl(ispec, 0,  q) += -dt * (a_exx * b_exx + ebar_term);
        cij_kl(ispec, 1,  q) += -dt * (a_eyy * b_exx + a_exx * b_eyy);
        cij_kl(ispec, 2,  q) += -dt * (a_ezz * b_exx + a_exx * b_ezz);
        cij_kl(ispec, 3,  q) += -dt * (a_gyz * b_exx + a_exx * b_gyz);
        cij_kl(ispec, 4,  q) += -dt * (a_gxz * b_exx + a_exx * b_gxz);
        cij_kl(ispec, 5,  q) += -dt * (a_gxy * b_exx + a_exx * b_gxy);
        cij_kl(ispec, 6,  q) += -dt * (a_eyy * b_eyy + ebar_term);
        cij_kl(ispec, 7,  q) += -dt * (a_ezz * b_eyy + a_eyy * b_ezz);
        cij_kl(ispec, 8,  q) += -dt * (a_gyz * b_eyy + a_eyy * b_gyz);
        cij_kl(ispec, 9,  q) += -dt * (a_gxz * b_eyy + a_eyy * b_gxz);
        cij_kl(ispec, 10, q) += -dt * (a_gxy * b_eyy + a_eyy * b_gxy);
        cij_kl(ispec, 11, q) += -dt * (a_ezz * b_ezz + ebar_term);
        cij_kl(ispec, 12, q) += -dt * (a_gyz * b_ezz + a_ezz * b_gyz);
        cij_kl(ispec, 13, q) += -dt * (a_gxz * b_ezz + a_ezz * b_gxz);
        cij_kl(ispec, 14, q) += -dt * (a_gxy * b_ezz + a_ezz * b_gxy);
        cij_kl(ispec, 15, q) += -dt * (Gyz * b_gyz + mubar_term);
        cij_kl(ispec, 16, q) += -dt * (a_gxz * b_gyz + a_gyz * b_gxz);
        cij_kl(ispec, 17, q) += -dt * (a_gxy * b_gyz + a_gyz * b_gxy);
        cij_kl(ispec, 18, q) += -dt * (Gxz * b_gxz + mubar_term);
        cij_kl(ispec, 19, q) += -dt * (a_gxy * b_gxz + a_gxz * b_gxy);
        cij_kl(ispec, 20, q) += -dt * (Gxy * b_gxy + mubar_term);

        const Real c44 = xcij(ispec, 15, q), c55 = xcij(ispec, 18, q), c66 = xcij(ispec, 20, q);
        const Real mubar = third * (c44 + c55 + c66);
        const Real Kbar = third * (xcij(ispec, 0, q) + xcij(ispec, 6, q) + xcij(ispec, 11, q))
                        - Real(4.0 / 3.0) * mubar;

        Qk_kl(ispec, q) += -dt * Kbar * Tk_dqi * b_tr;
        Qm_kl(ispec, q) += -dt * (two * mubar * (Dxx_dqi * b_exx + Dyy_dqi * b_eyy + Dzz_dqi * b_ezz)
                                + c44 * Gyz_dqi * b_gyz + c55 * Gxz_dqi * b_gxz + c66 * Gxy_dqi * b_gxy);
    }
}

/**
 * @brief one-sided boundary-kernel integrand at a single GLL point of one face.
 *
 * Shared inner routine for compute_boundary_kernels_el() (solid-solid interfaces) and
 * compute_boundary_kernels_coupling() (the fluid-solid interface). Evaluates the
 * jump-in-material sensitivity at one quadrature point, i.e. the contribution a
 * perturbation of the interface position makes to the misfit, built from the
 * continuous traction/displacement products on THIS side of the face. The caller
 * subtracts the two sides and weights by the surface Jacobian.
 *
 * @param ispec      local element index on this side of the face
 * @param igll2      surface GLL point (0..NGLLSF-1)
 * @param iface      face index, used to look up gll_nodes/norm
 * @param gll_nodes  surface -> volume GLL map, shape(nfaces,NGLLSF)
 * @param norm       outward unit normal, shape(nfaces,NGLLSF,NDIM)
 * @param conn       local element -> global dof map, shape(nspec,NGLLEM)
 * @param xrho       density at GLL points, shape(nspec,N)
 * @param xkappa     bulk modulus, shape(nspec,N); unused when ENABLE_ANISO
 * @param xmu        shear modulus, shape(nspec,N); unused when ENABLE_ANISO
 * @param xcij       anisotropic stiffness in 21-coefficient Voigt form,
 *                   shape(nspec,21,N); read only when ENABLE_ANISO
 * @param b_ds       forward/backward displacement gradient, shape(nspec,NDIM,NDIM,N)
 * @param a_ds       adjoint displacement gradient, same shape
 * @param b_displ    forward displacement at THIS node, raw pointer to NDIM components
 * @param a_accel    adjoint acceleration at THIS node, raw pointer to NDIM components
 * @param offset     added to ispec to reach the global mesh element
 * @param ENABLE_ANISO select the xcij path instead of the isotropic kappa/mu one;
 *                   changes which material Views are read, not the shapes
 * @return the integrand at this point, to be accumulated by the caller
 */
static Real compute_boundary_kernels_impl(
    int ispec,int igll2,int iface,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,3> xcij,
    View<const Real,4> b_ds,
    View<const Real,4> a_ds,
    const Real *b_displ,
    const Real *a_accel,
    const int offset,
    bool ENABLE_ANISO
)
{
    using namespace constants;

    Real out = 0;

    // voigt mapping
    constexpr int voigt_map[3][3] = {
        {0, 5, 4},
        {5, 1, 3},
        {4, 3, 2}
    };

    auto find_index_in_c66 = [](int m,int n) {
        if(m > n) std::swap(m,n);
        return m * 6 + n - (m * (m + 1)) / 2;
    };

    int q = gll_nodes(iface, igll2);

    // compute the contribution from the boundary kernel
    out += xrho(ispec,q) * (
        b_displ[0] * a_accel[0] +
        b_displ[1] * a_accel[1] +
        b_displ[2] * a_accel[2]
    );

    // get normal vector
    Real n[NDIM] = {
        (Real)norm(iface, igll2, 0),
        (Real)norm(iface, igll2, 1),
        (Real)norm(iface, igll2, 2)
    };

    // init T^b_ij and T^a_ij
    Real T_b[NDIM][NDIM] = {0};
    Real T_a[NDIM][NDIM] = {0};

    // get local variables
    if(!ENABLE_ANISO) {
        Real kappa_q = xkappa(ispec, q);
        Real mu_q = xmu(ispec, q);
        const Real lambda_q = kappa_q - (Real)(2./3.) * mu_q;

        // compute T^b_ij and T^a_ij
        Real b_tr = b_ds(ispec, 0, 0, q) + b_ds(ispec, 1, 1, q) + b_ds(ispec, 2, 2, q);
        Real a_tr = a_ds(ispec, 0, 0, q) +  a_ds(ispec, 1, 1, q) + a_ds(ispec, 2, 2, q);
        for(int i = 0; i < NDIM; ++i) {
        for(int j = 0; j < NDIM; ++j) {
            T_b[i][j] = lambda_q * b_tr  + mu_q * (b_ds(ispec, j, i, q) + b_ds(ispec, i, j, q));
            T_a[i][j] = lambda_q * a_tr  + mu_q * (a_ds(ispec, j, i, q) + a_ds(ispec, i, j, q));
        }}
    }
    else {
        // compute T^b_ij and T^a_ij
        for(int i = 0; i < NDIM; ++i) {
        for(int j = 0; j < NDIM; ++j) {
            int voigt_idx1 = voigt_map[i][j];
            for(int i1 = 0; i1 < NDIM; ++i1) {
            for(int j1 = 0; j1 < NDIM; ++j1) {
                int voigt_idx2 = voigt_map[i1][j1];
                int cij_idx = find_index_in_c66(voigt_idx1, voigt_idx2);
                T_b[i][j] += xcij(ispec, cij_idx, q) * b_ds(ispec, i1, j1, q);
                T_a[i][j] += xcij(ispec, cij_idx, q) * a_ds(ispec, i1, j1, q);
            }}
        }}
    }

    // compute the contribution from the boundary kernel
    for(int i = 0; i < NDIM; ++i) {
    for(int j = 0; j < NDIM; ++j) {
        // stiffness (potential) term: +C_kjpq u_{p,q} u^dagger_{k,j} (eq 5.4, line 1b)
        out += T_b[i][j] * a_ds(ispec,i,j,q);
        out -= T_a[i][j] * (
            n[0] * b_ds(ispec,i,0,q) + 
            n[1] * b_ds(ispec,i,1,q) +
            n[2] * b_ds(ispec,i,2,q)) * n[j] + 
            T_b[i][j] * (
            n[0] * a_ds(ispec,i,0,q) +
            n[1] * a_ds(ispec,i,1,q) +
            n[2] * a_ds(ispec,i,2,q)) * n[j];
    }}

    return out;

}

void compute_boundary_kernels_el_gpu(
    View<const int,1> faces1,
    View<const int,1> faces2,
    View<const int,2> gll_nodes1,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,3> xcij,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const Real,4> b_ds,
    View<const Real,4> a_ds,
    const Real dt,
    const int offset,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl
)
#ifdef WSEM_USE_GPU
;
#else 
{}
#endif

/**
 * @brief compute boundary kernels for elastic elements
 * @param faces1 Face indices for the bottom side of elements.
 * @param faces2 Face indices for the top side of elements.
 * @param gll_nodes1 GLL node indices for the bottom side of elements.
 * @param gll_nodes2 GLL node indices for the top side of elements.
 * @param norm Normal vectors for the faces, point from bottom to top side of elements.
 * @param conn Element connectivity from (ispec, q) to global node index, shape (nelmnts, NGLLEM).
 * @param ig2local Mapping from global node indices to local node indices.
 * @param xrho Density at GLL nodes.
 * @param xkappa Bulk modulus at GLL nodes.
 * @param xmu Shear modulus at GLL nodes.
 * @param xcij Anisotropic stiffness coefficients at GLL nodes.
 * @param dt Time-step factor used in temporal accumulation.
 * @param ENABLE_ANISO Flag to enable anisotropic kernels.
 * @param b_displ Backward/adjoint displacement at boundary nodes, shape(ndof, NDIM).
 * @param a_accel Adjoint acceleration at boundary nodes, shape(ndof, NDIM).
 * @param b_ds Backward displ gradient, shape (nspec,NDIM,NDIM,NGLLEM).
 * @param a_ds Adjoint Displ gradient, shape (nspec,NDIM,NDIM,NGLLEM).
 * @param bdry_kl In/out boundary kernel accumulator.
 */
void compute_boundary_kernels_el(
    View<const int,1> faces1,
    View<const int,1> faces2,
    View<const int,2> gll_nodes1,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,3> xcij,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const Real,4> b_ds,
    View<const Real,4> a_ds,
    const Real dt,
    const int offset,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl,
    bool gpu_mode
)
{
    using namespace constants;
    int nfaces1 = static_cast<int>(faces1.extent(0));
    int nfaces2 = static_cast<int>(faces2.extent(0));
    int nfaces = std::max(nfaces1, nfaces2);
    if(nfaces <= 0) return;

    if(gpu_mode) {
        compute_boundary_kernels_el_gpu(faces1, faces2, gll_nodes1, gll_nodes2,
            norm, conn, xrho, xkappa, xmu, xcij,
            b_displ, a_accel, b_ds, a_ds,
            dt, offset, ENABLE_ANISO, bdry_kl);
        return;
    }

    int nspec = xrho.extent(0);

    // loop each face and compute the boundary kernels
    for(int iface = 0; iface < nfaces; ++iface) {
        int ielem_bot = nfaces1 == 0 ? -1 : faces1(iface);
        int ielem_top = nfaces2 == 0 ? -1 : faces2(iface);
        int ispec_bot = ielem_bot - offset;
        int ispec_top = ielem_top - offset;

        Real b_u[NDIM], a_a[NDIM];

        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            Real s_bot = 0;
            if(ispec_bot >= 0 && ispec_bot < nspec ) {
                int inode = conn(ispec_bot, gll_nodes1(iface, igll2));
                for(int d = 0; d < NDIM; ++d) {
                    b_u[d] = b_displ(inode, d);
                    a_a[d] = a_accel(inode, d);
                }
                s_bot = compute_boundary_kernels_impl(
                    ispec_bot, igll2, iface, gll_nodes1,
                    norm, conn, xrho, xkappa, xmu, xcij,
                     b_ds, a_ds, b_u, a_a, offset,
                    ENABLE_ANISO
                );
            }
            Real s_top = 0;
            if(ispec_top >= 0 && ispec_top < nspec) {
                int inode = conn(ispec_top, gll_nodes2(iface, igll2));
                for(int d = 0; d < NDIM; ++d) {
                    b_u[d] = b_displ(inode, d);
                    a_a[d] = a_accel(inode, d);
                }
                s_top = compute_boundary_kernels_impl(
                    ispec_top, igll2, iface, gll_nodes2,
                    norm, conn, xrho, xkappa, xmu, xcij,
                    b_ds, a_ds, b_u, a_a, offset,
                    ENABLE_ANISO
                );
            }

            bdry_kl(iface, igll2) += (s_top - s_bot) * dt;
        }
    }
}

void compute_boundary_kernels_coupling_gpu(
    View<const int,1> faces_ac,
    View<const int,1> faces_el,
    View<const int,2> gll_nodes_ac,
    View<const int,2> gll_nodes_el,
    View<const Real,3> norm,
    View<const int,2> conn_ac,
    View<const int,2> conn_el,
    View<const Real,2> xrho_ac,
    View<const Real,2> xrho_el,
    View<const Real,2> xkappa_ac,
    View<const Real,2> xkappa_el,
    View<const Real,2> xmu_el,
    View<const Real,3> xcij_el,
    View<const Real,1> b_chi,
    View<const Real,1> a_chi,
    View<const Real,1> a_ddci,
    View<const Real,3> b_displ_ac,
    View<const Real,3> a_displ_ac,
    View<const Real,3> a_accel_ac,
    View<const Real,2> b_displ_el,
    View<const Real,2> a_displ_el,
    View<const Real,2> a_accel_el,
    View<const Real,4> b_ds_ac,
    View<const Real,4> a_ds_ac,
    View<const Real,4> b_ds_el,
    View<const Real,4> a_ds_el,
    const Real dt,
    const int offset_el,
    const int offset_ac,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl
)
#ifdef WSEM_USE_GPU
;
#else
{}
#endif

/**
 * @brief boundary sensitivity kernel across the fluid-solid interface.
 *
 * Counterpart of compute_boundary_kernels_el() for an acoustic-elastic contact: the
 * two sides carry different physics, so the jump is formed from the fluid potential
 * on one side and the solid displacement/traction on the other, with each side's own
 * element list, connectivity and material arrays. `_ac` / `_el` suffixes throughout
 * mark which domain an argument belongs to; the two face lists are index-aligned, so
 * entry iface refers to the same physical face on both sides.
 *
 * @param faces_ac/faces_el      element id per face on each side, shape(nfaces)
 * @param gll_nodes_ac/_el       surface -> volume GLL map per side, shape(nfaces,NGLLSF)
 * @param norm                   outward unit normal, shape(nfaces,NGLLSF,NDIM),
 *                               oriented fluid -> solid
 * @param conn_ac/conn_el        local element -> global dof map per side
 * @param xrho_ac/xrho_el        density per side, shape(nspec,N)
 * @param xkappa_ac/xkappa_el    bulk modulus per side, shape(nspec,N)
 * @param xmu_el                 solid shear modulus, shape(nspec,N); isotropic path only
 * @param xcij_el                solid anisotropic stiffness, shape(nspec,21,N);
 *                               read only when ENABLE_ANISO
 * @param b_chi/a_chi/a_ddci     forward, adjoint and adjoint-second-derivative fluid
 *                               potentials, shape(ndof_ac)
 * @param b_displ_ac/a_displ_ac/a_accel_ac  fluid-side displacement fields,
 *                               shape(nspec,NDIM,N)
 * @param b_displ_el/a_displ_el/a_accel_el  solid-side nodal fields, shape(ndof_el,NDIM)
 * @param b_ds_ac/a_ds_ac/b_ds_el/a_ds_el   displacement gradients per side,
 *                               shape(nspec,NDIM,NDIM,N)
 * @param dt                     time step, the weight of this sample in the time
 *                               integral of the kernel
 * @param offset_el/offset_ac    added to the per-side element index to reach the
 *                               global mesh element
 * @param ENABLE_ANISO           use xcij_el instead of xkappa_el/xmu_el on the solid side
 * @param bdry_kl                IN/OUT kernel accumulator, shape(nfaces,NGLLSF);
 *                               ACCUMULATED over time steps, so zero it once up front
 * @param gpu_mode               dispatch to the CUDA kernel; all Views must be device
 *                               memory. Returns immediately when nfaces <= 0
 */
void compute_boundary_kernels_coupling(
    View<const int,1> faces_ac,
    View<const int,1> faces_el,
    View<const int,2> gll_nodes_ac,
    View<const int,2> gll_nodes_el,
    View<const Real,3> norm,
    View<const int,2> conn_ac,
    View<const int,2> conn_el,
    View<const Real,2> xrho_ac,
    View<const Real,2> xrho_el,
    View<const Real,2> xkappa_ac,
    View<const Real,2> xkappa_el,
    View<const Real,2> xmu_el,
    View<const Real,3> xcij_el,
    View<const Real,1> b_chi,
    View<const Real,1> a_chi,
    View<const Real,1> a_ddci,
    View<const Real,3> b_displ_ac,
    View<const Real,3> a_displ_ac,
    View<const Real,3> a_accel_ac,
    View<const Real,2> b_displ_el,
    View<const Real,2> a_displ_el,
    View<const Real,2> a_accel_el,
    View<const Real,4> b_ds_ac,
    View<const Real,4> a_ds_ac,
    View<const Real,4> b_ds_el,
    View<const Real,4> a_ds_el,
    const Real dt,
    const int offset_el,
    const int offset_ac,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl,
    bool gpu_mode
)
{
    using namespace constants;
    int nfaces = faces_ac.extent(0);
    if(nfaces <= 0) return;

    if(gpu_mode) {
        compute_boundary_kernels_coupling_gpu(
            faces_ac, faces_el, gll_nodes_ac, gll_nodes_el,
            norm, conn_ac, conn_el,
            xrho_ac, xrho_el, xkappa_ac, xkappa_el, xmu_el, xcij_el,
            b_chi, a_chi, a_ddci,
            b_displ_ac, a_displ_ac, a_accel_ac,
            b_displ_el, a_displ_el, a_accel_el,
            b_ds_ac, a_ds_ac, b_ds_el, a_ds_el,
            dt, offset_el, offset_ac, ENABLE_ANISO, bdry_kl);
        return;
    }

    // loop each face and compute the boundary kernels
    for(int iface = 0; iface < nfaces; ++iface) {
        int ielem_ac = faces_ac(iface);
        int ielem_el = faces_el(iface);
        int ispec_ac = ielem_ac - offset_ac;
        int ispec_el = ielem_el - offset_el;

        // temp arrays for boundary displacements and accelerations
        Real b_u_el[NDIM], a_u_el[NDIM];
        Real b_u_ac[NDIM], a_u_ac[NDIM];
        Real n[NDIM];

        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            int igll3_el = gll_nodes_el(iface, igll2);
            int igll3_ac = gll_nodes_ac(iface, igll2);
            int inode_el = conn_el(ispec_el, igll3_el);
            for(int d = 0; d < NDIM; ++d) {
                b_u_el[d] = b_displ_el(inode_el, d);
                a_u_el[d] = a_accel_el(inode_el, d);
            }

            // fill n
            for(int d = 0; d < NDIM; ++d) {
                n[d] = (Real)norm(iface, igll2, d);
            }

            Real kl_el = compute_boundary_kernels_impl(
                ispec_el, igll2, iface, gll_nodes_el,
                norm, conn_el, xrho_el, xkappa_el, xmu_el, xcij_el,
                b_ds_el, a_ds_el, b_u_el, a_u_el, offset_el,
                ENABLE_ANISO
            );

            // fill a_u_el with a_displ_el for the next call
            for(int d = 0; d < NDIM; ++d) {
                a_u_el[d] = a_displ_el(inode_el, d);
                a_u_ac[d] = a_displ_ac(ispec_ac, d, igll3_ac);
                b_u_ac[d] = b_displ_ac(ispec_ac, d, igll3_ac);
            }

            // For acoustic side, we only have scalar displacement and acceleration
            int inode_ac = conn_ac(ispec_ac, igll3_ac);
            Real rho_ac = xrho_ac(ispec_ac, igll3_ac);
            Real kl_ac = 0;
            // rho * b_u \cdot a_accel
            for(int d = 0; d < NDIM; ++d) {
                kl_ac += rho_ac * ( b_u_ac[d] * a_accel_ac(ispec_ac, d, igll3_ac));
            }
            // + kappa^-1 * b_chi * a_ddci : C_kjpq u_{p,q} u^dagger_{k,j} = kappa^-1 chi chi_ddot^dagger (eq 5.4 line 1b, eq 5.5)
            kl_ac += 1/xkappa_ac(ispec_ac, igll3_ac) * b_chi(inode_ac) * a_ddci(inode_ac);

            // tangential term 
            Real b_Tn = b_chi(inode_ac);
            Real a_Tn = a_chi(inode_ac);
            Real b_Tn_sigma[NDIM], a_Tn_sigma[NDIM];
            Real b_un_ac = b_u_ac[0] * n[0] + 
                           b_u_ac[1] * n[1] + 
                           b_u_ac[2] * n[2];
            Real a_un_ac = a_u_ac[0] * n[0] + 
                           a_u_ac[1] * n[1] + 
                           a_u_ac[2] * n[2];
            for(int d = 0; d < NDIM; ++d) {
                // Tn_sigma = rho_ac (u - u_n )
                b_Tn_sigma[d] = rho_ac * (b_u_ac[d] - b_un_ac * n[d]);
                a_Tn_sigma[d] = rho_ac * (a_u_ac[d] - a_un_ac * n[d]);
            }

            // add tangential term to kl_ac and kl_el
            for(int d = 0; d < NDIM; ++d) {
                kl_ac -= a_u_ac[d] * b_Tn_sigma[d] + b_u_ac[d] * a_Tn_sigma[d];
                kl_el -= a_u_el[d] * b_Tn_sigma[d] + b_u_el[d] * a_Tn_sigma[d];
            }

            // another tangential term (b_u_{i,i} - n_i n_j u_{i,j})  a_chi 
            for(int i = 0; i < NDIM; i ++) {
            for(int j = 0; j < NDIM; j ++) {
                Real delta = (i == j) ? 1.0 : 0.0;
                kl_ac -=  b_ds_ac(ispec_ac,i,j,igll3_ac) * (delta - n[i] * n[j]) * a_Tn + 
                          a_ds_ac(ispec_ac,i,j,igll3_ac) * (delta - n[i] * n[j]) * b_Tn;
                kl_el -=  b_ds_el(ispec_el,i,j,igll3_el) * (delta - n[i] * n[j]) * a_Tn + 
                          a_ds_el(ispec_el,i,j,igll3_el) * (delta - n[i] * n[j]) * b_Tn;
            }}

            // add the computed kl_ac and kl_el to bdry_kl
            bdry_kl(iface, igll2) += (kl_el - kl_ac) * dt;
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D
