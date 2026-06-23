#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D {

namespace kernels {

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
static inline void load_eps_voigt(const View<Real,3>& eps, int ispec, int q,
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
 * @brief Accumulate the density Frechet kernel on elastic elements.
 * @param dt Time-step factor used in temporal accumulation.
 * @param b_displ Backward/adjoint displacement field at global nodes, shape (nnode, NDIM).
 * @param a_accel Forward acceleration field at global nodes, shape (nnode, NDIM).
 * @param conn Element connectivity from (ispec, q) to global node index, shape (nelmnts, NGLLEM).
 * @param xrho Elemental density sampled at GLL points, shape (nelmnts, NGLLEM).
 * @param rho_kl In/out density kernel accumulator, shape (nelmnts, NGLLEM).
 */
void compute_rho_kl_el(
    Real dt,
    const View<Real,2> b_displ,
    const View<Real,2> a_accel,
    const View<int,2> conn,
    const View<Real,2> xrho,
    View<Real,2> rho_kl)
{
    using constants::NGLLEM;
    using constants::NDIM;
    int nelmnts = static_cast<int>(rho_kl.extent(0));

    for(int idx = 0; idx < nelmnts * NGLLEM; ++idx) {
        const int ispec = idx / NGLLEM;
        const int q = idx - ispec * NGLLEM;
        const int inode = conn(ispec, q);
        const Real x = xrho(ispec, q);

        Real s = 0;
        for (int d = 0; d < NDIM; ++d) {
            s += b_displ(inode, d) * a_accel(inode, d) * x * dt;
        }
        rho_kl(ispec, q) += s * x;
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
    const View<int,2> conn,
    const View<Real,2> b_accel,
    const View<Real,2> a_accel,
    View<Real,2> hess_kl)
{
    using constants::NGLLEM;
    using constants::NDIM;

    int nelmnts = static_cast<int>(hess_kl.extent(0));

    const int ntotal = nelmnts * NGLLEM;
    if (ntotal <= 0) return;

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
    const View<Real,3> b_eps,
    const View<Real,3> a_eps,
    const View<Real,2> xkappa,
    const View<Real,2> xmu,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl)
{
    using constants::NGLLEM;
    int nelmnts = static_cast<int>(kappa_kl.extent(0));
    const int ntotal = nelmnts * NGLLEM;
    if (ntotal <= 0) return;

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
    const View<Real,3> b_eps,
    const View<Real,3> a_eps,
    View<Real,3> cij_kl)
{
    using constants::NGLLEM;

    int nelmnts = static_cast<int>(cij_kl.extent(0));
    const int ntotal = nelmnts * NGLLEM;
    if (ntotal <= 0) return;

    for(int idx = 0; idx < ntotal; ++idx) {
        const int ispec = idx / NGLLEM;
        const int q = idx - ispec * NGLLEM;

        Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
        Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
        load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
        load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

        // 21 stored entries correspond to upper-triangular C_ij in 6x6 Voigt form.
        cij_kl(ispec, 0,  q) += -dt * a_exx * b_exx;
        cij_kl(ispec, 1,  q) += -dt * a_exx * b_eyy;
        cij_kl(ispec, 2,  q) += -dt * a_exx * b_ezz;
        cij_kl(ispec, 3,  q) += -dt * a_exx * b_eyz;
        cij_kl(ispec, 4,  q) += -dt * a_exx * b_exz;
        cij_kl(ispec, 5,  q) += -dt * a_exx * b_exy;
        cij_kl(ispec, 6,  q) += -dt * a_eyy * b_eyy;
        cij_kl(ispec, 7,  q) += -dt * a_eyy * b_ezz;
        cij_kl(ispec, 8,  q) += -dt * a_eyy * b_eyz;
        cij_kl(ispec, 9,  q) += -dt * a_exx * b_exz;
        cij_kl(ispec, 10, q) += -dt * a_eyy * b_exy;
        cij_kl(ispec, 11, q) += -dt * a_ezz * b_ezz;
        cij_kl(ispec, 12, q) += -dt * a_ezz * b_eyz;
        cij_kl(ispec, 13, q) += -dt * a_ezz * b_exz;
        cij_kl(ispec, 14, q) += -dt * a_ezz * b_exy;
        cij_kl(ispec, 15, q) += -dt * a_eyz * b_eyz;
        cij_kl(ispec, 16, q) += -dt * a_eyz * b_exz;
        cij_kl(ispec, 17, q) += -dt * a_eyz * b_exy;
        cij_kl(ispec, 18, q) += -dt * a_exz * b_exz;
        cij_kl(ispec, 19, q) += -dt * a_exz * b_exy;
        cij_kl(ispec, 20, q) += -dt * a_exy * b_exy;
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
 * @param M_st Memory variables in Voigt order, shape (nelmnts, NSLS, 6, NGLLEM).
 * @param kappa_kl In/out bulk-modulus kernel accumulator, shape (nelmnts, NGLLEM).
 * @param mu_kl In/out shear-modulus kernel accumulator, shape (nelmnts, NGLLEM).
 * @param Qk_kl In/out attenuation kernel for kappa quality factor, shape (nelmnts, NGLLEM).
 * @param Qm_kl In/out attenuation kernel for mu quality factor, shape (nelmnts, NGLLEM).
 */
void compute_att_kl_iso_el(
    Real dt, int NSLS,
    const View<Real,3> b_eps,
    const View<Real,3> a_eps,
    const View<Real,2> xkappa,
    const View<Real,2> xmu,
    const View<Real,2> scale_kappa,
    const View<Real,2> scale_mu,
    const View<Real,2> scale_kappa_dqi,
    const View<Real,2> scale_mu_dqi,
    const View<Real,3> Dfac_k,
    const View<Real,3> Dfac_m,
    const View<Real,3> Dfac_k_dqi,
    const View<Real,3> Dfac_m_dqi,
    const View<Real,4> M_st,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl)
{
    using constants::NGLLEM;
    int nelmnts = static_cast<int>(kappa_kl.extent(0));
    const int ntotal = nelmnts * NGLLEM;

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
 * @brief Placeholder for anisotropic attenuation Frechet kernels.
 * @param count Number of items requested by caller (currently unused).
 * @param startid Starting element id offset (currently unused).
 * @param offset Additional indexing offset (currently unused).
 * @param dt Time-step factor (currently unused).
 * @param NSLS Number of standard linear solid mechanisms (currently unused).
 * @param b_eps Backward/adjoint strain in Voigt order (currently unused).
 * @param a_eps Forward strain in Voigt order (currently unused).
 * @param xcij Anisotropic stiffness coefficients (currently unused).
 * @param scale_kappa Kappa scaling factor (currently unused).
 * @param scale_mu Mu scaling factor (currently unused).
 * @param scale_kappa_dqi dQ^{-1} scaling for kappa (currently unused).
 * @param scale_mu_dqi dQ^{-1} scaling for mu (currently unused).
 * @param Dfac_k SLS kappa factors (currently unused).
 * @param Dfac_m SLS mu factors (currently unused).
 * @param Dfac_k_dqi SLS dQ^{-1} kappa factors (currently unused).
 * @param Dfac_m_dqi SLS dQ^{-1} mu factors (currently unused).
 * @param M_tr Memory-variable trace contributions (currently unused).
 * @param M_mu Memory-variable deviatoric contributions (currently unused).
 * @param cij_kl In/out anisotropic kernel accumulator (currently unused).
 * @param Qk_kl In/out attenuation kernel for bulk quality factor (currently unused).
 * @param Qm_kl In/out attenuation kernel for shear quality factor (currently unused).
 */
void compute_att_kl_aniso_el(
    int count, int startid, int offset,
    Real dt, int NSLS,
    const View<Real,3> b_eps,
    const View<Real,3> a_eps,
    const View<Real,3> xcij,
    const View<Real,2> scale_kappa,
    const View<Real,2> scale_mu,
    const View<Real,2> scale_kappa_dqi,
    const View<Real,2> scale_mu_dqi,
    const View<Real,3> Dfac_k,
    const View<Real,3> Dfac_m,
    const View<Real,3> Dfac_k_dqi,
    const View<Real,3> Dfac_m_dqi,
    const View<Real,3> M_tr,
    const View<Real,4> M_mu,
    View<Real,3> cij_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl)
{
    (void)count;
    (void)startid;
    (void)offset;
    (void)dt;
    (void)NSLS;
    (void)b_eps;
    (void)a_eps;
    (void)xcij;
    (void)scale_kappa;
    (void)scale_mu;
    (void)scale_kappa_dqi;
    (void)scale_mu_dqi;
    (void)Dfac_k;
    (void)Dfac_m;
    (void)Dfac_k_dqi;
    (void)Dfac_m_dqi;
    (void)M_tr;
    (void)M_mu;
    (void)cij_kl;
    (void)Qk_kl;
    (void)Qm_kl;
    // TODO: aniso attenuation Frechet kernel is not implemented in original code either.
}

} // namespace kernels
} // namespace WaveSem3D
