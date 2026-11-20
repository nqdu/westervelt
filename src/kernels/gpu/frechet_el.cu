#include "constants.hpp"
#include "tensor.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D {

namespace kernels {

using constants::NGLLEM;
using constants::NDIM;
using gpu::NGLL3PAD;
using constants::NGLLSF;

namespace {

// One GPU block handles one element; blockDim.x == gpu::NGLL3PAD threads, of
// which only the first NGLLEM participate (the rest index into the padded tail
// of the device arrays, so they simply return).

/**
 * @brief load the six Voigt strain components at (ispec,q) into scalar references
 *
 * Voigt ordering used throughout kernels: [xx, yy, zz, yz, xz, xy].
 * @param eps strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param ispec element index
 * @param q GLL point index
 * @param exx [out] xx strain component
 * @param eyy [out] yy strain component
 * @param ezz [out] zz strain component
 * @param eyz [out] yz strain component
 * @param exz [out] xz strain component
 * @param exy [out] xy strain component
 */
__device__ __forceinline__
void load_eps_voigt(View<const Real,3>& eps, int ispec, int q,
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
 * @brief density sensitivity kernel, one block per element and one thread per GLL point
 *
 * rho_kl(ispec,q) += -dt * xrho(ispec,q) * (b_displ(inode,.) . a_accel(inode,.)).
 * @param dt time step (negated for the backward/adjoint run)
 * @param b_displ backward displacement field, shape(ndof,NDIM)
 * @param a_accel adjoint acceleration field, shape(ndof,NDIM)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param xrho density, shape(nspec,NGLL3PAD)
 * @param rho_kl [in/out] density kernel, shape(nspec,NGLL3PAD), accumulated into
 */
__global__ void compute_rho_kl_el_kernel(
    Real dt,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    const int inode = conn(ispec, q);
    const Real x = xrho(ispec, q);

    Real s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_displ(inode, d) * a_accel(inode, d);
    }
    rho_kl(ispec, q) += -dt * x * s;
}


/**
 * @brief Hessian kernel for density, one block per element and one thread per GLL point
 *
 * hess_kl(ispec,q) += dt * (b_accel(inode,.) . a_accel(inode,.)).
 * @param dt time step (negated for the backward/adjoint run)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param b_accel backward acceleration field, shape(ndof,NDIM)
 * @param a_accel adjoint acceleration field, shape(ndof,NDIM)
 * @param hess_kl [in/out] Hessian kernel, shape(nspec,NGLL3PAD), accumulated into
 */
__global__ void compute_hess_kl_el_kernel(
    Real dt,
    View<const int,2> conn,
    View<const Real,2> b_accel,
    View<const Real,2> a_accel,
    View<Real,2> hess_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    const int inode = conn(ispec, q);

    Real s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_accel(inode, d) * a_accel(inode, d) * dt;
    }
    hess_kl(ispec, q) += s;
}


/**
 * @brief isotropic elastic kernel without attenuation, one block per element and one thread per GLL point
 *
 * Accumulates the kappa (bulk) and mu (shear) sensitivities from the product of
 * backward and adjoint strains, using the standard isotropic split: the
 * volumetric (kappa) term depends on the trace-strain product, the deviatoric
 * (mu) term on the tensor inner product with the engineering-shear convention.
 * @param dt time step (negated for the backward/adjoint run)
 * @param b_eps backward strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param a_eps adjoint strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param xkappa bulk modulus, shape(nspec,NGLL3PAD)
 * @param xmu shear modulus, shape(nspec,NGLL3PAD)
 * @param kappa_kl [in/out] bulk kernel, shape(nspec,NGLL3PAD), accumulated into
 * @param mu_kl [in/out] shear kernel, shape(nspec,NGLL3PAD), accumulated into
 */
__global__ void compute_noatt_kl_iso_el_kernel(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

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


/**
 * @brief anisotropic elastic kernel without attenuation, one block per element and one thread per GLL point
 *
 * Accumulates the 21 independent elastic-tensor sensitivities, the derivatives of
 * e_b^T C e_a with engineering shears (upper-triangular C_ij in 6x6 Voigt form).
 * @param dt time step (negated for the backward/adjoint run)
 * @param b_eps backward strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param a_eps adjoint strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param cij_kl [in/out] elastic-tensor kernel, shape(nspec,21,NGLL3PAD), accumulated into
 */
__global__ void compute_noatt_kl_aniso_el_kernel(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<Real,3> cij_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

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


/**
 * @brief anisotropic elastic kernel with attenuation, one block per element and one thread per GLL point
 *
 * The device twin of compute_att_kl_aniso_el(); see frechet_el.cpp for the derivation
 * and the parameters. Arrays have the trailing extent NGLL3PAD here.
 */
__global__ void compute_att_kl_aniso_el_kernel(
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
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
    Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
    load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
    load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

    const Real two = Real(2.0);
    const Real third = Real(1.0 / 3.0);
    const Real four_ninths = Real(4.0 / 9.0);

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

/**
 * @brief isotropic elastic kernel with attenuation, one block per element and one thread per GLL point
 *
 * Accumulates kappa, mu, and the two quality-factor kernels (Qk, Qm) over four
 * accumulation channels, including the memory-variable (SLS) stress
 * contributions from M_st and the Dfac scaling factors.
 * @param dt time step (negated for the backward/adjoint run)
 * @param NSLS number of standard-linear-solid mechanisms
 * @param b_eps backward strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param a_eps adjoint strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param xkappa bulk modulus, shape(nspec,NGLL3PAD)
 * @param xmu shear modulus, shape(nspec,NGLL3PAD)
 * @param scale_kappa kappa scaling for the un-attenuated channel, shape(nspec,NGLL3PAD)
 * @param scale_mu mu scaling for the un-attenuated channel, shape(nspec,NGLL3PAD)
 * @param scale_kappa_dqi kappa scaling derivative wrt Q^-1, shape(nspec,NGLL3PAD)
 * @param scale_mu_dqi mu scaling derivative wrt Q^-1, shape(nspec,NGLL3PAD)
 * @param Dfac_k kappa attenuation factors, shape(nspec,NSLS,NGLL3PAD)
 * @param Dfac_m mu attenuation factors, shape(nspec,NSLS,NGLL3PAD)
 * @param Dfac_k_dqi kappa attenuation factors derivative wrt Q^-1, shape(nspec,NSLS,NGLL3PAD)
 * @param Dfac_m_dqi mu attenuation factors derivative wrt Q^-1, shape(nspec,NSLS,NGLL3PAD)
 * @param M_st memory-variable stresses, shape(nspec,NSLS,6,NGLL3PAD)
 * @param kappa_kl [in/out] bulk kernel, shape(nspec,NGLL3PAD), accumulated into
 * @param mu_kl [in/out] shear kernel, shape(nspec,NGLL3PAD), accumulated into
 * @param Qk_kl [in/out] bulk quality-factor kernel, shape(nspec,NGLL3PAD), accumulated into
 * @param Qm_kl [in/out] shear quality-factor kernel, shape(nspec,NGLL3PAD), accumulated into
 */
__global__ void compute_att_kl_iso_el_kernel(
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
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
    Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
    load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
    load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

    const Real mu = xmu(ispec, q);
    const Real kappa = xkappa(ispec, q);

    const Real a_tr = a_exx + a_eyy + a_ezz;
    const Real two_thirds = Real(2.0 / 3.0);
    const Real two = Real(2.0);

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

/**
 * @brief boundary-kernel contribution of one face GLL point (rho, stiffness and normal-derivative terms, eq 5.4)
 *
 * Sums the rho term and the T^b/T^a stress terms (isotropic or anisotropic via
 * ENABLE_ANISO) over the face node, returning the scalar contribution that the
 * caller multiplies by dt and accumulates into bdry_kl.
 * @param ielem global element index of the face, or -1 for a missing face
 * @param igll2 face-local GLL point index
 * @param iface global face index
 * @param gll_nodes face-to-element-GLL map, shape(nfaces,NGLLSF)
 * @param norm face normals, shape(nfaces,NGLLSF,NDIM)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param xrho density, shape(nspec,NGLL3PAD)
 * @param xkappa bulk modulus, shape(nspec,NGLL3PAD)
 * @param xmu shear modulus, shape(nspec,NGLL3PAD)
 * @param xcij anisotropic elastic tensor, shape(nspec,21,NGLL3PAD)
 * @param b_displ backward displacement, shape(ndof,NDIM)
 * @param a_accel adjoint acceleration, shape(ndof,NDIM)
 * @param b_ds backward displacement gradient, shape(nspec,NDIM,NDIM,NGLL3PAD)
 * @param a_ds adjoint displacement gradient, shape(nspec,NDIM,NDIM,NGLL3PAD)
 * @param offset element offset (ielem - offset = element-local index)
 * @param ENABLE_ANISO true for the anisotropic C_ij formulation
 * @return the boundary-kernel scalar for this point, before the dt factor
 */
__device__ __forceinline__ Real 
compute_boundary_kernels_impl_scalar(
    int ielem, int igll2, int iface,
    View<const int,2> gll_nodes,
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
    const int offset,
    bool ENABLE_ANISO
)
{
    using namespace constants;

    Real out = 0;
    int nspec = xrho.extent(0);
    int ispec = ielem - offset;

    if(ispec < 0 || ispec >= nspec) return out;

    // voigt mapping
    constexpr int voigt_map[3][3] = {
        {0, 5, 4},
        {5, 1, 3},
        {4, 3, 2}
    };

    auto find_index_in_c66 = [](int m,int n) {
        if(m > n) {
            int tmp = m;
            m = n;
            n = tmp;
        }
        return m * 6 + n - (m * (m + 1)) / 2;
    };

    int q = gll_nodes(iface, igll2);
    int inode = conn(ispec, q);

    // compute the contribution from the boundary kernel
    out += xrho(ispec,q) * (
        b_displ(inode, 0) * a_accel(inode, 0) +
        + b_displ(inode, 1) * a_accel(inode, 1) +
        + b_displ(inode, 2) * a_accel(inode, 2)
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


/**
 * @brief boundary sensitivity kernel over free-surface/interface faces, one thread per (face, GLL point)
 *
 * Evaluates compute_boundary_kernels_impl_scalar on both sides of each face and
 * accumulates (s_top - s_bot) * dt into bdry_kl.
 * @param nfaces1 number of bottom-side faces (0 disables that side)
 * @param nfaces2 number of top-side faces (0 disables that side)
 * @param nfaces number of faces to iterate over (max of the two sides)
 * @param faces1 element index of each bottom-side face, shape(nfaces1)
 * @param faces2 element index of each top-side face, shape(nfaces2)
 * @param gll_nodes1 bottom-side face-to-element-GLL map, shape(nfaces1,NGLLSF)
 * @param gll_nodes2 top-side face-to-element-GLL map, shape(nfaces2,NGLLSF)
 * @param norm face normals, shape(nfaces,NGLLSF,NDIM)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param xrho density, shape(nspec,NGLL3PAD)
 * @param xkappa bulk modulus, shape(nspec,NGLL3PAD)
 * @param xmu shear modulus, shape(nspec,NGLL3PAD)
 * @param xcij anisotropic elastic tensor, shape(nspec,21,NGLL3PAD)
 * @param b_displ backward displacement, shape(ndof,NDIM)
 * @param a_accel adjoint acceleration, shape(ndof,NDIM)
 * @param b_ds backward displacement gradient, shape(nspec,NDIM,NDIM,NGLL3PAD)
 * @param a_ds adjoint displacement gradient, shape(nspec,NDIM,NDIM,NGLL3PAD)
 * @param dt time step (negated for the backward/adjoint run)
 * @param offset element offset (ielem - offset = element-local index)
 * @param ENABLE_ANISO true for the anisotropic C_ij formulation
 * @param bdry_kl [in/out] boundary kernel, shape(nfaces,NGLLSF), accumulated into
 */
__global__ void compute_bdry_kl_el_impl (
    int nfaces1, int nfaces2,int nfaces,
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
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Each thread handles one face, which may be a boundary or an interface.
    int iface = idx / NGLLSF;
    int igll2 = idx - iface * NGLLSF;
    if (iface >= nfaces) return;

    int ielem_bot = nfaces1 == 0 ? -1 : faces1(iface);
    int ielem_top = nfaces2 == 0 ? -1 : faces2(iface);

    Real s_bot = compute_boundary_kernels_impl_scalar(
        ielem_bot, igll2, iface, gll_nodes1,
        norm, conn, xrho, xkappa, xmu, xcij,
        b_displ, a_accel, b_ds, a_ds, offset,
        ENABLE_ANISO
    );

    Real s_top = compute_boundary_kernels_impl_scalar(
        ielem_top, igll2, iface, gll_nodes2,
        norm, conn, xrho, xkappa, xmu, xcij,
        b_displ, a_accel, b_ds, a_ds, offset,
        ENABLE_ANISO
    );

    bdry_kl(iface, igll2) += (s_top - s_bot) * dt;
}


/**
 * @brief acoustic-elastic coupling boundary kernel, one thread per (face, GLL point)
 *
 * Combines the elastic-side boundary kernel with the acoustic side (rho and
 * kappa terms of eq 5.4/5.5), plus the tangential-velocity and surface-traction
 * coupling terms, accumulating (kl_el - kl_ac) * dt into bdry_kl.
 * @param nfaces number of coupling faces
 * @param faces_ac element index of each face on the acoustic side, shape(nfaces)
 * @param faces_el element index of each face on the elastic side, shape(nfaces)
 * @param gll_nodes_ac acoustic face-to-element-GLL map, shape(nfaces,NGLLSF)
 * @param gll_nodes_el elastic face-to-element-GLL map, shape(nfaces,NGLLSF)
 * @param norm face normals, shape(nfaces,NGLLSF,NDIM)
 * @param conn_ac acoustic connectivity, shape(nspec_ac,NGLL3PAD)
 * @param conn_el elastic connectivity, shape(nspec_el,NGLL3PAD)
 * @param xrho_ac acoustic density, shape(nspec_ac,NGLL3PAD)
 * @param xrho_el elastic density, shape(nspec_el,NGLL3PAD)
 * @param xkappa_ac acoustic bulk modulus, shape(nspec_ac,NGLL3PAD)
 * @param xkappa_el elastic bulk modulus, shape(nspec_el,NGLL3PAD)
 * @param xmu_el elastic shear modulus, shape(nspec_el,NGLL3PAD)
 * @param xcij_el elastic anisotropic tensor, shape(nspec_el,21,NGLL3PAD)
 * @param b_chi backward acoustic potential, shape(ndof_ac)
 * @param a_chi adjoint acoustic potential, shape(ndof_ac)
 * @param a_ddci adjoint acoustic acceleration, shape(ndof_ac)
 * @param b_displ_ac backward acoustic displacement, shape(nspec_ac,NDIM,NGLL3PAD)
 * @param a_displ_ac adjoint acoustic displacement, shape(nspec_ac,NDIM,NGLL3PAD)
 * @param a_accel_ac adjoint acoustic acceleration, shape(nspec_ac,NDIM,NGLL3PAD)
 * @param b_displ_el backward elastic displacement, shape(ndof_el,NDIM)
 * @param a_displ_el adjoint elastic displacement, shape(ndof_el,NDIM)
 * @param a_accel_el adjoint elastic acceleration, shape(ndof_el,NDIM)
 * @param b_ds_ac backward acoustic displacement gradient, shape(nspec_ac,NDIM,NDIM,NGLL3PAD)
 * @param a_ds_ac adjoint acoustic displacement gradient, shape(nspec_ac,NDIM,NDIM,NGLL3PAD)
 * @param b_ds_el backward elastic displacement gradient, shape(nspec_el,NDIM,NDIM,NGLL3PAD)
 * @param a_ds_el adjoint elastic displacement gradient, shape(nspec_el,NDIM,NDIM,NGLL3PAD)
 * @param dt time step (negated for the backward/adjoint run)
 * @param offset_el elastic element offset (ielem - offset_el = element-local index)
 * @param offset_ac acoustic element offset (ielem - offset_ac = element-local index)
 * @param ENABLE_ANISO true for the anisotropic C_ij formulation
 * @param bdry_kl [in/out] coupling boundary kernel, shape(nfaces,NGLLSF), accumulated into
 */
__global__ void compute_bdry_kl_coupling_impl(
    int nfaces,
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
{
    // Each thread handles one coupling face and one surface GLL point.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int iface = idx / NGLLSF;
    int igll2 = idx - iface * NGLLSF;
    if(iface >= nfaces) return;

    int ielem_ac = faces_ac(iface);
    int ielem_el = faces_el(iface);
    int ispec_ac = ielem_ac - offset_ac;
    int ispec_el = ielem_el - offset_el;

    Real b_u_el[NDIM], a_u_el[NDIM];
    Real b_u_ac[NDIM], a_u_ac[NDIM];
    Real n[NDIM];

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

    // elastic-side boundary kernel (rho + stiffness + normal-derivative terms)
    Real kl_el = compute_boundary_kernels_impl_scalar(
        ielem_el, igll2, iface, gll_nodes_el,
        norm, conn_el, xrho_el, xkappa_el, xmu_el, xcij_el,
        b_displ_el, a_accel_el, b_ds_el, a_ds_el, offset_el,
        ENABLE_ANISO
    );

    // reload displacements for the tangential terms
    for(int d = 0; d < NDIM; ++d) {
        a_u_el[d] = a_displ_el(inode_el, d);
        a_u_ac[d] = a_displ_ac(ispec_ac, d, igll3_ac);
        b_u_ac[d] = b_displ_ac(ispec_ac, d, igll3_ac);
    }

    // For acoustic side, we only have scalar potential and acceleration
    int inode_ac = conn_ac(ispec_ac, igll3_ac);
    Real rho_ac = xrho_ac(ispec_ac, igll3_ac);
    Real kl_ac = 0;
    // rho * b_u . a_accel
    for(int d = 0; d < NDIM; ++d) {
        kl_ac += rho_ac * (b_u_ac[d] * a_accel_ac(ispec_ac, d, igll3_ac));
    }
    // + kappa^-1 * b_chi * a_ddci (eq 5.4 line 1b, eq 5.5)
    kl_ac += 1/xkappa_ac(ispec_ac, igll3_ac) * b_chi(inode_ac) * a_ddci(inode_ac);

    // tangential term
    Real b_Tn = b_chi(inode_ac);
    Real a_Tn = a_chi(inode_ac);
    Real b_Tn_sigma[NDIM], a_Tn_sigma[NDIM];
    Real b_un_ac = b_u_ac[0] * n[0] + b_u_ac[1] * n[1] + b_u_ac[2] * n[2];
    Real a_un_ac = a_u_ac[0] * n[0] + a_u_ac[1] * n[1] + a_u_ac[2] * n[2];
    for(int d = 0; d < NDIM; ++d) {
        // Tn_sigma = rho_ac (u - u_n)
        b_Tn_sigma[d] = rho_ac * (b_u_ac[d] - b_un_ac * n[d]);
        a_Tn_sigma[d] = rho_ac * (a_u_ac[d] - a_un_ac * n[d]);
    }

    // add tangential term to kl_ac and kl_el
    for(int d = 0; d < NDIM; ++d) {
        kl_ac -= a_u_ac[d] * b_Tn_sigma[d] + b_u_ac[d] * a_Tn_sigma[d];
        kl_el -= a_u_el[d] * b_Tn_sigma[d] + b_u_el[d] * a_Tn_sigma[d];
    }

    // another tangential term (u_{i,i} - n_i n_j u_{i,j}) chi
    for(int i = 0; i < NDIM; i++) {
    for(int j = 0; j < NDIM; j++) {
        Real delta = (i == j) ? (Real)1.0 : (Real)0.0;
        kl_ac -= b_ds_ac(ispec_ac,i,j,igll3_ac) * (delta - n[i] * n[j]) * a_Tn +
                 a_ds_ac(ispec_ac,i,j,igll3_ac) * (delta - n[i] * n[j]) * b_Tn;
        kl_el -= b_ds_el(ispec_el,i,j,igll3_el) * (delta - n[i] * n[j]) * a_Tn +
                 a_ds_el(ispec_el,i,j,igll3_el) * (delta - n[i] * n[j]) * b_Tn;
    }}

    bdry_kl(iface, igll2) += (kl_el - kl_ac) * dt;
}


} // namespace

/**
 * @brief launch compute_rho_kl_el_kernel over all elements
 * @param dt time step (negated for the backward/adjoint run)
 * @param b_displ backward displacement field, shape(ndof,NDIM)
 * @param a_accel adjoint acceleration field, shape(ndof,NDIM)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param xrho density, shape(nspec,NGLL3PAD)
 * @param rho_kl [in/out] density kernel, shape(nspec,NGLL3PAD), accumulated into
 */
void compute_rho_kl_el_gpu(
    Real dt,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
{
    const int nelmnts = static_cast<int>(rho_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_rho_kl_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, b_displ, a_accel, conn, xrho, rho_kl);
}

/**
 * @brief launch compute_hess_kl_el_kernel over all elements
 * @param dt time step (negated for the backward/adjoint run)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param b_accel backward acceleration field, shape(ndof,NDIM)
 * @param a_accel adjoint acceleration field, shape(ndof,NDIM)
 * @param hess_kl [in/out] Hessian kernel, shape(nspec,NGLL3PAD), accumulated into
 */
void compute_hess_kl_el_gpu(
    Real dt,
    View<const int,2> conn,
    View<const Real,2> b_accel,
    View<const Real,2> a_accel,
    View<Real,2> hess_kl)
{
    const int nelmnts = static_cast<int>(hess_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_hess_kl_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, conn, b_accel, a_accel, hess_kl);
}


/**
 * @brief launch compute_noatt_kl_iso_el_kernel over all elements
 * @param dt time step (negated for the backward/adjoint run)
 * @param b_eps backward strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param a_eps adjoint strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param xkappa bulk modulus, shape(nspec,NGLL3PAD)
 * @param xmu shear modulus, shape(nspec,NGLL3PAD)
 * @param kappa_kl [in/out] bulk kernel, shape(nspec,NGLL3PAD), accumulated into
 * @param mu_kl [in/out] shear kernel, shape(nspec,NGLL3PAD), accumulated into
 */
void compute_noatt_kl_iso_el_gpu(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl)
{
    const int nelmnts = static_cast<int>(kappa_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_noatt_kl_iso_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, b_eps, a_eps, xkappa, xmu, kappa_kl, mu_kl);
}


/**
 * @brief launch compute_noatt_kl_aniso_el_kernel over all elements
 * @param dt time step (negated for the backward/adjoint run)
 * @param b_eps backward strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param a_eps adjoint strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param cij_kl [in/out] elastic-tensor kernel, shape(nspec,21,NGLL3PAD), accumulated into
 */
void compute_noatt_kl_aniso_el_gpu(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<Real,3> cij_kl)
{
    const int nelmnts = static_cast<int>(cij_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_noatt_kl_aniso_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, b_eps, a_eps, cij_kl);
}

/**
 * @brief launch compute_att_kl_iso_el_kernel over all elements
 * @param dt time step (negated for the backward/adjoint run)
 * @param NSLS number of standard-linear-solid mechanisms
 * @param b_eps backward strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param a_eps adjoint strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param xkappa bulk modulus, shape(nspec,NGLL3PAD)
 * @param xmu shear modulus, shape(nspec,NGLL3PAD)
 * @param scale_kappa kappa scaling for the un-attenuated channel, shape(nspec,NGLL3PAD)
 * @param scale_mu mu scaling for the un-attenuated channel, shape(nspec,NGLL3PAD)
 * @param scale_kappa_dqi kappa scaling derivative wrt Q^-1, shape(nspec,NGLL3PAD)
 * @param scale_mu_dqi mu scaling derivative wrt Q^-1, shape(nspec,NGLL3PAD)
 * @param Dfac_k kappa attenuation factors, shape(nspec,NSLS,NGLL3PAD)
 * @param Dfac_m mu attenuation factors, shape(nspec,NSLS,NGLL3PAD)
 * @param Dfac_k_dqi kappa attenuation factors derivative wrt Q^-1, shape(nspec,NSLS,NGLL3PAD)
 * @param Dfac_m_dqi mu attenuation factors derivative wrt Q^-1, shape(nspec,NSLS,NGLL3PAD)
 * @param M_st memory-variable stresses, shape(nspec,NSLS,6,NGLL3PAD)
 * @param kappa_kl [in/out] bulk kernel, shape(nspec,NGLL3PAD), accumulated into
 * @param mu_kl [in/out] shear kernel, shape(nspec,NGLL3PAD), accumulated into
 * @param Qk_kl [in/out] bulk quality-factor kernel, shape(nspec,NGLL3PAD), accumulated into
 * @param Qm_kl [in/out] shear quality-factor kernel, shape(nspec,NGLL3PAD), accumulated into
 */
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
{
    const int nelmnts = static_cast<int>(kappa_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_att_kl_iso_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, NSLS, b_eps, a_eps, xkappa, xmu, scale_kappa, scale_mu,
        scale_kappa_dqi, scale_mu_dqi, Dfac_k, Dfac_m, Dfac_k_dqi, Dfac_m_dqi,
        M_st, kappa_kl, mu_kl, Qk_kl, Qm_kl);
}

/**
 * @brief launch compute_att_kl_aniso_el_kernel with one block per element.
 *        See compute_att_kl_aniso_el() for the parameters.
 */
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
{
    const int nelmnts = static_cast<int>(Qk_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_att_kl_aniso_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, NSLS, b_eps, a_eps, xcij, scale_kappa, scale_mu,
        scale_kappa_dqi, scale_mu_dqi, Dfac_k, Dfac_m, Dfac_k_dqi, Dfac_m_dqi,
        M_st, cij_kl, Qk_kl, Qm_kl);
}

/**
 * @brief launch compute_bdry_kl_el_impl with one thread per (face, surface GLL point)
 * @param faces1 bottom-side faces, shape(nfaces1)
 * @param faces2 top-side faces, shape(nfaces2)
 * @param gll_nodes1 bottom-side face-to-element-GLL map, shape(nfaces1,NGLLSF)
 * @param gll_nodes2 top-side face-to-element-GLL map, shape(nfaces2,NGLLSF)
 * @param norm face normals, shape(nfaces,NGLLSF,NDIM)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param xrho density, shape(nspec,NGLL3PAD)
 * @param xkappa bulk modulus, shape(nspec,NGLL3PAD)
 * @param xmu shear modulus, shape(nspec,NGLL3PAD)
 * @param xcij anisotropic elastic tensor, shape(nspec,21,NGLL3PAD)
 * @param b_displ backward displacement, shape(ndof,NDIM)
 * @param a_accel adjoint acceleration, shape(ndof,NDIM)
 * @param b_ds backward displacement gradient, shape(nspec,NDIM,NDIM,NGLL3PAD)
 * @param a_ds adjoint displacement gradient, shape(nspec,NDIM,NDIM,NGLL3PAD)
 * @param dt time step (negated for the backward/adjoint run)
 * @param offset element offset (ielem - offset = element-local index)
 * @param ENABLE_ANISO true for the anisotropic C_ij formulation
 * @param bdry_kl [in/out] boundary kernel, shape(nfaces,NGLLSF), accumulated into
 */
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
{
    using namespace constants;
    int nfaces1 = static_cast<int>(faces1.extent(0));
    int nfaces2 = static_cast<int>(faces2.extent(0));
    int nfaces = std::max(nfaces1, nfaces2);
    if(nfaces <= 0) return;


    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // launch a kernel with nfaces * NGLLSF threads, where each thread handles one face and one GLL point.
    int threads_per_block = 256;
    int num_blocks = (nfaces * NGLLSF + threads_per_block - 1) / threads_per_block;
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (num_blocks <= 0) return;

    compute_bdry_kl_el_impl<<<num_blocks, threads_per_block, 0, stream>>>(
        nfaces1, nfaces2, nfaces,
        faces1, faces2,
        gll_nodes1, gll_nodes2,
        norm, conn, xrho, xkappa, xmu, xcij,
        b_displ, a_accel, b_ds, a_ds,
        dt, offset, ENABLE_ANISO, bdry_kl
    );
}

/**
 * @brief launch compute_bdry_kl_coupling_impl with one thread per (face, surface GLL point)
 * @param faces_ac acoustic-side faces, shape(nfaces)
 * @param faces_el elastic-side faces, shape(nfaces)
 * @param gll_nodes_ac acoustic face-to-element-GLL map, shape(nfaces,NGLLSF)
 * @param gll_nodes_el elastic face-to-element-GLL map, shape(nfaces,NGLLSF)
 * @param norm face normals, shape(nfaces,NGLLSF,NDIM)
 * @param conn_ac acoustic connectivity, shape(nspec_ac,NGLL3PAD)
 * @param conn_el elastic connectivity, shape(nspec_el,NGLL3PAD)
 * @param xrho_ac acoustic density, shape(nspec_ac,NGLL3PAD)
 * @param xrho_el elastic density, shape(nspec_el,NGLL3PAD)
 * @param xkappa_ac acoustic bulk modulus, shape(nspec_ac,NGLL3PAD)
 * @param xkappa_el elastic bulk modulus, shape(nspec_el,NGLL3PAD)
 * @param xmu_el elastic shear modulus, shape(nspec_el,NGLL3PAD)
 * @param xcij_el elastic anisotropic tensor, shape(nspec_el,21,NGLL3PAD)
 * @param b_chi backward acoustic potential, shape(ndof_ac)
 * @param a_chi adjoint acoustic potential, shape(ndof_ac)
 * @param a_ddci adjoint acoustic acceleration, shape(ndof_ac)
 * @param b_displ_ac backward acoustic displacement, shape(nspec_ac,NDIM,NGLL3PAD)
 * @param a_displ_ac adjoint acoustic displacement, shape(nspec_ac,NDIM,NGLL3PAD)
 * @param a_accel_ac adjoint acoustic acceleration, shape(nspec_ac,NDIM,NGLL3PAD)
 * @param b_displ_el backward elastic displacement, shape(ndof_el,NDIM)
 * @param a_displ_el adjoint elastic displacement, shape(ndof_el,NDIM)
 * @param a_accel_el adjoint elastic acceleration, shape(ndof_el,NDIM)
 * @param b_ds_ac backward acoustic displacement gradient, shape(nspec_ac,NDIM,NDIM,NGLL3PAD)
 * @param a_ds_ac adjoint acoustic displacement gradient, shape(nspec_ac,NDIM,NDIM,NGLL3PAD)
 * @param b_ds_el backward elastic displacement gradient, shape(nspec_el,NDIM,NDIM,NGLL3PAD)
 * @param a_ds_el adjoint elastic displacement gradient, shape(nspec_el,NDIM,NDIM,NGLL3PAD)
 * @param dt time step (negated for the backward/adjoint run)
 * @param offset_el elastic element offset (ielem - offset_el = element-local index)
 * @param offset_ac acoustic element offset (ielem - offset_ac = element-local index)
 * @param ENABLE_ANISO true for the anisotropic C_ij formulation
 * @param bdry_kl [in/out] coupling boundary kernel, shape(nfaces,NGLLSF), accumulated into
 */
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
{
    using namespace constants;
    int nfaces = static_cast<int>(faces_ac.extent(0));
    if(nfaces <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // launch nfaces * NGLLSF threads, one per face and surface GLL point.
    int threads_per_block = 256;
    int num_blocks = (nfaces * NGLLSF + threads_per_block - 1) / threads_per_block;
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (num_blocks <= 0) return;

    compute_bdry_kl_coupling_impl<<<num_blocks, threads_per_block, 0, stream>>>(
        nfaces,
        faces_ac, faces_el,
        gll_nodes_ac, gll_nodes_el,
        norm, conn_ac, conn_el,
        xrho_ac, xrho_el, xkappa_ac, xkappa_el, xmu_el, xcij_el,
        b_chi, a_chi, a_ddci,
        b_displ_ac, a_displ_ac, a_accel_ac,
        b_displ_el, a_displ_el, a_accel_el,
        b_ds_ac, a_ds_ac, b_ds_el, a_ds_el,
        dt, offset_el, offset_ac, ENABLE_ANISO, bdry_kl
    );
}

} // namespace kernels
} // namespace WaveSem3D
