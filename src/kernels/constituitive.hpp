#ifndef _WAVESEM_KERNELS_CONSTITUITIVE_HPP
#define _WAVESEM_KERNELS_CONSTITUITIVE_HPP

#include "tensor.hpp"
#include "share/gpu/gpu.hpp"
#include "numerical.hpp"

// 1. Setup the dual-targeting macro
#ifdef __CUDACC__
    // If compiled by NVCC, mark functions for both CPU and GPU execution
    #define WAVESEM_INLINE __host__ __device__ __forceinline__
#else
    // If compiled by G++, erase the keywords entirely
    #define WAVESEM_INLINE inline
#endif

namespace WaveSem3D
{

namespace kernels
{


struct IsoLinearElastic {
    View<const Real,2> mu;
    View<const Real,2> kappa;

    IsoLinearElastic();
    IsoLinearElastic(View<const Real,2> kappa_in,
               View<const Real,2> mu_in);
   WAVESEM_INLINE
   void compute_stress(
      int ispec,int q,
                Real exx, Real eyy, Real ezz,
                Real eyz, Real exz, Real exy,
                Real& sxx, Real& syy, Real& szz,
                Real& syz, Real& sxz, Real& sxy) const;
};

WAVESEM_INLINE
void IsoLinearElastic::compute_stress(
  int ispec,int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz,
    Real& syz, Real& sxz, Real& sxy) const
{

    const Real tr = exx + eyy + ezz;
    const Real kappa_q = this->kappa(ispec, q);
    const Real mu_q = this->mu(ispec, q);

    // kappa is stored as the bulk modulus K = lambda + (2/3)*mu, so the
    // volumetric (trace) coefficient is lambda = kappa - (2/3)*mu, not kappa itself.
    const Real lambda_q = kappa_q - (Real)(2./3.) * mu_q;

    sxx = lambda_q * tr + (Real)2. * mu_q * exx;
    syy = lambda_q * tr + (Real)2. * mu_q * eyy;
    szz = lambda_q * tr + (Real)2. * mu_q * ezz;
    syz = (Real)2. * mu_q * eyz;
    sxz = (Real)2. * mu_q * exz;
    sxy = (Real)2. * mu_q * exy;
}


struct AnisoLinearElastic {
    View<const Real,3> c21;

    AnisoLinearElastic();
    explicit AnisoLinearElastic(View<const Real,3> c21_in);
    
    WAVESEM_INLINE
    void compute_stress(
      int ispec,int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz,
    Real& syz, Real& sxz, Real& sxy) const;
};

WAVESEM_INLINE
void AnisoLinearElastic::compute_stress(
  int ispec,int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz,
    Real& syz, Real& sxz, Real& sxy) const
{
    const Real c11 = this->c21(ispec, 0, q);
    const Real c12 = this->c21(ispec, 1, q);
    const Real c13 = this->c21(ispec, 2, q);
    const Real c14 = this->c21(ispec, 3, q);
    const Real c15 = this->c21(ispec, 4, q);
    const Real c16 = this->c21(ispec, 5, q);

    const Real c22 = this->c21(ispec, 6, q);
    const Real c23 = this->c21(ispec, 7, q);
    const Real c24 = this->c21(ispec, 8, q);
    const Real c25 = this->c21(ispec, 9, q);
    const Real c26 = this->c21(ispec, 10, q);

    const Real c33 = this->c21(ispec, 11, q);
    const Real c34 = this->c21(ispec, 12, q);
    const Real c35 = this->c21(ispec, 13, q);
    const Real c36 = this->c21(ispec, 14, q);

    const Real c44 = this->c21(ispec, 15, q);
    const Real c45 = this->c21(ispec, 16, q);
    const Real c46 = this->c21(ispec, 17, q);

    const Real c55 = this->c21(ispec, 18, q);
    const Real c56 = this->c21(ispec, 19, q);
    const Real c66 = this->c21(ispec, 20, q);
    const Real two = (Real)2.;

    sxx = c11 * exx + c16 * two * exy + c12 * eyy +
        c15 * two * exz + c14 * two * eyz + c13 * ezz;
    syy = c12 * exx + c26 * two * exy + c22 * eyy +
        c25 * two * exz + c24 * two * eyz + c23 * ezz;
    szz = c13 * exx + c36 * two * exy + c23 * eyy +
        c35 * two * exz + c34 * two * eyz + c33 * ezz;
    syz = c16 * exx + c66 * two * exy + c26 * eyy +
        c56 * two * exz + c46 * two * eyz + c36 * ezz;
    sxz = c15 * exx + c56 * two * exy + c25 * eyy +
        c55 * two * exz + c45 * two * eyz + c35 * ezz;
    sxy = c14 * exx + c46 * two * exy + c24 * eyy +
        c45 * two * exz + c44 * two * eyz + c34 * ezz;
}

struct ViscoElastic {
    View<const Real,2> scale_k, scale_m;
    View<const Real,2> xkappa;
    View<const Real,2> xmu;
    View<const Real,3> Dfac_k;
    View<const Real,3> Dfac_m;
    View<const Real,4> att_mem_eps;
    static constexpr int NSLS = 5;

    ViscoElastic();
    ViscoElastic(View<const Real,2> scale_k_in,
             View<const Real,2> scale_m_in,
             View<const Real,2> xkappa_in,
             View<const Real,2> xmu_in,
             View<const Real,3> Dfac_k_in,
             View<const Real,3> Dfac_m_in,
             View<const Real,4> att_mem_eps_in);

    WAVESEM_INLINE
    void compute_stress(
      int ispec,int q,
        Real exx, Real eyy, Real ezz,
        Real eyz, Real exz, Real exy,
        Real& sxx, Real& syy, Real& szz,
        Real& syz, Real& sxz, Real& sxy) const;
};

WAVESEM_INLINE
void ViscoElastic::compute_stress(
    int ispec,int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz,
    Real& syz, Real& sxz, Real& sxy) const
{
    const Real two = 2.0;
    const Real twothirds = 2.0 / 3.0;
    const Real kappa_q = this->xkappa(ispec, q);
    const Real mu_q = this->xmu(ispec, q);
    const Real tr = exx + eyy + ezz;

    const Real sk = scale_k(ispec, q);
    const Real sm = scale_m(ispec, q);
    Real coef_iso = kappa_q * sk - twothirds * mu_q * sm;
    Real coef_shr = two * mu_q * sm;

    Real term_tr = coef_iso * tr;
    sxx = term_tr + coef_shr * exx;
    syy = term_tr + coef_shr * eyy;
    szz = term_tr + coef_shr * ezz;
    syz = coef_shr * eyz;
    sxz = coef_shr * exz;
    sxy = coef_shr * exy;

    // Each standard linear solid contributes an extra stress correction.
    for(int p = 0; p < NSLS; p++) {
        const Real sk_p = Dfac_k(ispec,p,q);
        const Real sm_p = Dfac_m(ispec,p,q);

        const Real m0 = att_mem_eps(ispec, p, 0, q);
        const Real m1 = att_mem_eps(ispec, p, 1, q);
        const Real m2 = att_mem_eps(ispec, p, 2, q);
        const Real m3 = att_mem_eps(ispec, p, 3, q);
        const Real m4 = att_mem_eps(ispec, p, 4, q);
        const Real m5 = att_mem_eps(ispec, p, 5, q);
        const Real m_tr = m0 + m1 + m2;

        coef_iso = kappa_q * sk_p - twothirds * mu_q * sm_p;
        coef_shr = two * mu_q * sm_p;

        term_tr = coef_iso * m_tr;
        sxx += term_tr + coef_shr * m0;
        syy += term_tr + coef_shr * m1;
        szz += term_tr + coef_shr * m2;
        syz += coef_shr * m3;
        sxz += coef_shr * m4;
        sxy += coef_shr * m5;
    }
}

} // namespace kernels

} // namespace WaveSem3D

#endif
