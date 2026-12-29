#ifndef _WSEM_KERNELS_CONSTITUITIVE_HPP
#define _WSEM_KERNELS_CONSTITUITIVE_HPP

#include "tensor.hpp"
#include "share/gpu/gpu.hpp"
#include "constants.hpp"

#include <tuple>

// 1. Setup the dual-targeting macro
#if defined(__CUDACC__)
    // If compiled by NVCC, mark functions for both CPU and GPU execution
    #define WAVESEM_INLINE __host__ __device__ __forceinline__
#elif defined(__HIPCC__)
    // hip-clang: the same, spelled out -- __forceinline__ comes from the HIP
    // runtime headers, which this host-visible header does not include
    #define WAVESEM_INLINE __host__ __device__ inline __attribute__((always_inline))
#else
    // If compiled by G++, erase the keywords entirely
    #define WAVESEM_INLINE inline
#endif

namespace WaveSem3D
{

namespace kernels
{

// The 21 stiffness rows are padded only in device memory.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
using StiffnessView = ViewFixed<const Real,21,gpu::NGLL3PAD>;
#else
using StiffnessView = ViewFixed<const Real,21,constants::NGLLEM>;
#endif

/**
 * @brief Linear (non-attenuating) elasticity, isotropic or fully anisotropic.
 *
 * The two storage forms share one type so that the force kernels need a single
 * template instantiation. Which branch runs is fixed for the whole simulation by
 * which constructor was used, so `anisotropy` is uniform across every thread of a
 * kernel launch and the branch predicts perfectly:
 *
 *  - isotropic   : `kappa` (bulk modulus) and `mu` are populated, shape(nelmnts,N);
 *                  `c21` is empty.
 *  - anisotropic : `c21` holds the 21 independent Voigt moduli in upper-triangular
 *                  row-major order, shape(nelmnts,21,N); `kappa`/`mu` are empty.
 *
 * N is the trailing GLL extent: constants::NGLLEM on the host, gpu::NGLL3PAD on the
 * device. All views must live in the memory space the kernel will run in.
 */
struct LinearElastic {
    static constexpr const char* name = "LinearElastic"; //!< tag of the kernels templated on it (Metal kernel names)

    View<const Real,2> mu;      //!< shear modulus, shape(nelmnts,N); empty if anisotropy
    View<const Real,2> kappa;   //!< bulk modulus K = lambda + (2/3)mu, same shape as mu
    View<const Real,3> c21;     //!< Voigt moduli, shape(nelmnts,21,N); empty unless anisotropy
    bool anisotropy = false;    //!< selects which of the two above is read

    /// the members in declaration order, for gpu::metal::launch: the MSL kernel
    /// rebuilds the model from buffers mu, kappa, c21 (in that order) and, in the
    /// params, their extents (2, 2, 3 words) then anisotropy (1 word)
    auto args() const { return std::tie(mu, kappa, c21, anisotropy); }

    LinearElastic();

    /// isotropic law from the bulk and shear moduli
    LinearElastic(View<const Real,2> kappa_in,
                  View<const Real,2> mu_in);

    /// anisotropic law from the 21 independent Voigt moduli
    explicit LinearElastic(View<const Real,3> c21_in);

    /// CPU only. Strain and stress are disjoint [6][NGLLEM] blocks in Voigt order.
    void compute_stress_element(int ispec, const Real* __restrict strain,
                                Real (*__restrict stress)[constants::NGLLEM]) const;

    /// stress from strain at one point; dispatches on @ref anisotropy
    WAVESEM_INLINE
    void compute_stress(
        int ispec,int q,
        Real exx, Real eyy, Real ezz,
        Real eyz, Real exz, Real exy,
        Real& sxx, Real& syy, Real& szz,
        Real& syz, Real& sxz, Real& sxy) const;

private:
    /// Hooke's law from kappa and mu
    WAVESEM_INLINE
    void compute_stress_iso(
        int ispec,int q,
        Real exx, Real eyy, Real ezz,
        Real eyz, Real exz, Real exy,
        Real& sxx, Real& syy, Real& szz,
        Real& syz, Real& sxz, Real& sxy) const;

    /// full Voigt product sigma_I = c_IJ e_J from c21
    WAVESEM_INLINE
    void compute_stress_aniso(
        int ispec, int q,
        Real exx, Real eyy, Real ezz,
        Real eyz, Real exz, Real exy,
        Real& sxx, Real& syy, Real& szz,
        Real& syz, Real& sxz, Real& sxy) const;
};

/**
 * @brief stress from strain at a single quadrature point
 *
 * Thin dispatcher; @ref anisotropy is uniform across a kernel launch, so the branch
 * is free in practice.
 *
 * @param ispec  element index, local to this material
 * @param q      GLL point within the element, in [0,N)
 * @param exx,eyy,ezz  normal strain components
 * @param eyz,exz,exy  TENSOR shear strains (half the engineering shear); the
 *                     factors of two the Voigt product needs are applied inside
 * @param[out] sxx,syy,szz  normal stress components
 * @param[out] syz,sxz,sxy  shear stress components
 */
WAVESEM_INLINE
void LinearElastic::compute_stress(
    int ispec,int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz,
    Real& syz, Real& sxz, Real& sxy) const
{
    if(this->anisotropy) {
        this->compute_stress_aniso(ispec,q,exx,eyy,ezz,eyz,exz,exy,
                                   sxx,syy,szz,syz,sxz,sxy);
    }
    else {
        this->compute_stress_iso(ispec,q,exx,eyy,ezz,eyz,exz,exy,
                                 sxx,syy,szz,syz,sxz,sxy);
    }
}

/**
 * @brief isotropic Hooke's law, sigma = lambda tr(e) I + 2 mu e
 *
 * @param ispec  element index, local to this material
 * @param q      GLL point within the element
 * @param exx,eyy,ezz  normal strain components
 * @param eyz,exz,exy  tensor shear strains
 * @param[out] sxx,syy,szz,syz,sxz,sxy  stress components
 */
WAVESEM_INLINE
void LinearElastic::compute_stress_iso(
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

/**
 * @brief fully anisotropic Hooke's law, the Voigt product sigma_I = c_IJ e_J
 *
 * c21 packs the upper triangle of the symmetric C(6,6) row-major, so the index of
 * (I,J) with I<=J is sum_{r<I}(6-r) + (J-I):
 *
 *     c11 c12 c13 c14 c15 c16   ->  0  1  2  3  4  5
 *         c22 c23 c24 c25 c26   ->     6  7  8  9 10
 *             c33 c34 c35 c36   ->       11 12 13 14
 *                 c44 c45 c46   ->          15 16 17
 *                     c55 c56   ->             18 19
 *                         c66   ->                20
 *
 * Voigt rows 4,5,6 are yz,xz,xy in that order, so syz reads row 4 and sxy row 6.
 * Transposing those two swaps the shear stresses even for an isotropic medium
 * written as c_ij, which is silent in any test that only drives normal strain.
 *
 * @param ispec  element index, local to this material
 * @param q      GLL point within the element
 * @param exx,eyy,ezz  normal strain components
 * @param eyz,exz,exy  TENSOR shear strains; doubled here to form the engineering
 *                     shears the Voigt product is written against
 * @param[out] sxx,syy,szz,syz,sxz,sxy  stress components
 */
WAVESEM_INLINE
void LinearElastic::compute_stress_aniso(
    int ispec, int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz,
    Real& syz, Real& sxz, Real& sxy) const
{
    const StiffnessView C(&c21(ispec,0,0));
    const Real c11 = C(0, q);
    const Real c12 = C(1, q);
    const Real c13 = C(2, q);
    const Real c14 = C(3, q);
    const Real c15 = C(4, q);
    const Real c16 = C(5, q);

    const Real c22 = C(6, q);
    const Real c23 = C(7, q);
    const Real c24 = C(8, q);
    const Real c25 = C(9, q);
    const Real c26 = C(10, q);

    const Real c33 = C(11, q);
    const Real c34 = C(12, q);
    const Real c35 = C(13, q);
    const Real c36 = C(14, q);

    const Real c44 = C(15, q);
    const Real c45 = C(16, q);
    const Real c46 = C(17, q);

    const Real c55 = C(18, q);
    const Real c56 = C(19, q);
    const Real c66 = C(20, q);
    const Real two = (Real)2.;

    sxx = c11 * exx + c16 * two * exy + c12 * eyy +
        c15 * two * exz + c14 * two * eyz + c13 * ezz;
    syy = c12 * exx + c26 * two * exy + c22 * eyy +
        c25 * two * exz + c24 * two * eyz + c23 * ezz;
    szz = c13 * exx + c36 * two * exy + c23 * eyy +
        c35 * two * exz + c34 * two * eyz + c33 * ezz;
    // rows 4,5,6 = yz,xz,xy -- syz takes row 4 and sxy row 6, NOT the reverse
    syz = c14 * exx + c46 * two * exy + c24 * eyy +
        c45 * two * exz + c44 * two * eyz + c34 * ezz;
    sxz = c15 * exx + c56 * two * exy + c25 * eyy +
        c55 * two * exz + c45 * two * eyz + c35 * ezz;
    sxy = c16 * exx + c66 * two * exy + c26 * eyy +
        c56 * two * exz + c46 * two * eyz + c36 * ezz;
}

/**
 * @brief Viscoelastic law: linear isotropic elasticity plus nsls relaxation mechanisms.
 *
 * Both stress entry points advance the memory variables as a side effect. They are
 * constitutive state, so they are evolved where the stress is formed -- the same
 * convention the PML uses for its stress-side tensor pml_M. Doing it here rather than
 * in a standalone pass means att_eps is read ONCE (the stress needs it anyway) instead
 * of twice, which is the dominant traffic at 6*nsls values per point.
 *
 * CALL EXACTLY ONCE PER (element, GLL point) PER STEP. The Newmark branch is a
 * read-modify-write and is NOT idempotent; applying it twice silently corrupts the
 * state. On the device that means the call must sit behind a q < NGLLEM guard: padding
 * threads clamp onto a real point and would otherwise update it several times over.
 * Their stress is discarded anyway -- every consumer of sigma in the force kernels is
 * already behind the same guard -- so nothing is lost by skipping them entirely.
 *
 * STORAGE, NEWMARK: att_eps does NOT hold the physical memory variable. It holds the
 * shifted variable b, defined per mechanism p by
 *
 *     b_n = att_n + r_p * s_n,        r_p = c1_p / c0_p  (derived, not stored)
 *
 * With that substitution the analytic recurrence
 *
 *     att_n+1 = c0 att_n + c1 s_n + c2 s_n+1
 *
 * loses its dependence on the PREVIOUS strain -- the c1*s_n term cancels exactly --
 * and becomes two lines driven by the current strain alone:
 *
 *     att_n+1 = c0 b_n + c2 s_n+1     (transient, this is what the stress uses)
 *     b_n+1   = att_n+1 + r s_n+1     (stored back into att_eps)
 *
 * so no previous-strain array exists to allocate, carry, or checkpoint. That last part
 * is the real payoff: att_eps alone is the COMPLETE attenuation state, whereas a
 * previous-strain buffer is not derivable from a restored wavefield and silently
 * corrupts a restart if a checkpoint forgets it. Zero-initialisation stays correct
 * because the wavefield starts quiescent (s_0 = 0, hence b_0 = 0).
 *
 * Should other code ever need the physical variable, recover it as att = b - r*s using
 * the strain of the SAME step (strain is recomputed from displ every step, so it is
 * always available). That is accurate to ~1e-6 of peak in float32 for a resolved
 * wavefield, but loses most of its precision wherever r*s >> att -- notably inside a
 * Q=9999 taper zone, where att is tiny by construction.
 *
 * STORAGE, RK: no substitution. att_eps is a slice of the integrator's state vector and
 * holds att itself; the integrator advances it. compute_stress only READS it and writes
 * the derivative d(att)/dt = -w_p att + s into att_eps_rhs, the matching slice of y_rhs.
 * att_eps_rhs is unused (and unallocated) under Newmark.
 *
 * Shapes use N for the trailing GLL extent: constants::NGLLEM on the host,
 * gpu::NGLL3PAD under gpu_mode.
 */
struct ViscoElastic {
    static constexpr const char* name = "ViscoElastic"; //!< tag of the kernels templated on it (Metal kernel names)

    View<const Real,2> scale_k, scale_m; //!< unrelaxed-modulus scaling, shape(nelmnts,N)
    View<const Real,2> xkappa;           //!< bulk modulus at f_ref, shape(nelmnts,N)
    View<const Real,2> xmu;              //!< shear modulus at f_ref, shape(nelmnts,N)
    View<const Real,3> Dfac_k; //!< per-mechanism bulk factor, shape(nelmnts,nsls,N);
                               //!< nsls is read from extent(1) of this view
    View<const Real,3> Dfac_m; //!< per-mechanism shear factor, same shape as Dfac_k
    View<Real,4> att_eps;      //!< memory variables, shape(nelmnts,nsls,6,N)
    View<Real,4> att_eps_rhs;  //!< RK only: d(att)/dt slot of y_rhs, same shape as
                               //!< att_eps. Empty under Newmark
    View<const Real,2> mem_coef; //!< (nsls,3) = (c0,c1,c2) Newmark; (nsls,1) = w_sls RK
    bool is_rk = false;          //!< selects Newmark vs RK handling of att_eps

    View<const Real,3> c21;      //!< Voigt moduli, shape(nelmnts,21,N); empty unless anisotropy
    bool anisotropy = false;     //!< selects the elastic backbone, exactly like LinearElastic

    /// the members in declaration order, for gpu::metal::launch: the MSL kernel
    /// rebuilds the model from buffers scale_k, scale_m, xkappa, xmu, Dfac_k,
    /// Dfac_m, att_eps, att_eps_rhs, mem_coef, c21 (in that order) and, in the
    /// params, the extents of the first nine (2,2,2,2,3,3,4,4,2 words), is_rk,
    /// the extents of c21 (3 words), anisotropy -- one word each
    auto args() const {
        return std::tie(scale_k, scale_m, xkappa, xmu, Dfac_k, Dfac_m, att_eps,
                        att_eps_rhs, mem_coef, is_rk, c21, anisotropy);
    }

    ViscoElastic();

    /**
     * @brief isotropic backbone: attenuation acts on the bulk and shear moduli directly
     *
     * @param scale_k_in,scale_m_in  unrelaxed-modulus scaling, shape(nelmnts,N)
     * @param xkappa_in,xmu_in       moduli at f_ref, shape(nelmnts,N)
     * @param Dfac_k_in,Dfac_m_in    per-mechanism factors, shape(nelmnts,nsls,N)
     * @param att_eps_in             memory-variable state, shape(nelmnts,nsls,6,N)
     * @param att_eps_rhs_in         RK only: derivative slot; pass an empty view for Newmark
     * @param mem_coef_in            (nsls,3)=(c0,c1,c2) for Newmark, (nsls,1)=w_sls for RK
     * @param is_rk_in               true when att_eps is owned by an RK state vector
     */
    ViscoElastic(View<const Real,2> scale_k_in,
             View<const Real,2> scale_m_in,
             View<const Real,2> xkappa_in,
             View<const Real,2> xmu_in,
             View<const Real,3> Dfac_k_in,
             View<const Real,3> Dfac_m_in,
             View<Real,4> att_eps_in,
             View<Real,4> att_eps_rhs_in,
             View<const Real,2> mem_coef_in,
             bool is_rk_in);

    /**
     * @brief anisotropic backbone: eq. (6.21), attenuation acts on the isotropic
     *        parts of c21 only
     *
     * Takes no kappa/mu: the moduli the relaxation acts on are the Voigt averages
     * Kbar/mubar formed from c21 per point, not the reporting-grade averages
     * MaterialSolid::create_voigt_average() leaves in xkappa/xmu.
     *
     * @param scale_k_in,scale_m_in  unrelaxed-modulus scaling, shape(nelmnts,N)
     * @param c21_in                 Voigt moduli, shape(nelmnts,21,N)
     * @param Dfac_k_in,Dfac_m_in    per-mechanism factors, shape(nelmnts,nsls,N)
     * @param att_eps_in             memory-variable state, shape(nelmnts,nsls,6,N)
     * @param att_eps_rhs_in         RK only: derivative slot; pass an empty view for Newmark
     * @param mem_coef_in            (nsls,3)=(c0,c1,c2) for Newmark, (nsls,1)=w_sls for RK
     * @param is_rk_in               true when att_eps is owned by an RK state vector
     */
    ViscoElastic(View<const Real,2> scale_k_in,
             View<const Real,2> scale_m_in,
             View<const Real,3> c21_in,
             View<const Real,3> Dfac_k_in,
             View<const Real,3> Dfac_m_in,
             View<Real,4> att_eps_in,
             View<Real,4> att_eps_rhs_in,
             View<const Real,2> mem_coef_in,
             bool is_rk_in);

    /// CPU only. As for LinearElastic, with one memory update per point and mechanism.
    void compute_stress_element(int ispec, const Real* __restrict strain,
                                Real (*__restrict stress)[constants::NGLLEM]) const;

    /// stress from strain at one point, ADVANCING the memory variables; see the
    /// class brief for the call-once-per-step requirement
    WAVESEM_INLINE
    void compute_stress(
      int ispec,int q,
        Real exx, Real eyy, Real ezz,
        Real eyz, Real exz, Real exy,
        Real& sxx, Real& syy, Real& szz,
        Real& syz, Real& sxz, Real& sxy) const;

private:
    /// isotropic backbone: relaxation acts on xkappa and xmu
    WAVESEM_INLINE
    void compute_stress_iso(
        int ispec,int q,
        Real exx, Real eyy, Real ezz,
        Real eyz, Real exz, Real exy,
        Real& sxx, Real& syy, Real& szz,
        Real& syz, Real& sxz, Real& sxy) const;

    /// anisotropic backbone: relaxation acts on the Voigt averages of c21, eq. (6.21)
    WAVESEM_INLINE
    void compute_stress_aniso(
        int ispec, int q,
        Real exx, Real eyy, Real ezz,
        Real eyz, Real exz, Real exy,
        Real& sxx, Real& syy, Real& szz,
        Real& syz, Real& sxz, Real& sxy) const;

    /// Instantaneous part of (6.21), including the Voigt averages used for relaxation.
#if defined(__GNUC__) && !defined(__CUDACC__) && !defined(__HIPCC__)
    [[gnu::always_inline]] // Expose the full product to the CPU point-loop vectorizer.
#endif
    WAVESEM_INLINE
    void instantaneous_aniso(
        int ispec, int q, Real& Kbar, Real& mubar,
        Real exx, Real eyy, Real ezz, Real eyz, Real exz, Real exy,
        Real& sxx, Real& syy, Real& szz, Real& syz, Real& sxz, Real& sxy) const;

    /// advance (Newmark) or differentiate (RK) mechanism p, returning its memory variable.
    /// Shared by the isotropic and anisotropic pointwise branches.
    WAVESEM_INLINE
    void step_memory(
        int ispec,int p,int q,
        Real exx, Real eyy, Real ezz,
        Real eyz, Real exz, Real exy,
        Real& mxx, Real& myy, Real& mzz,
        Real& myz, Real& mxz, Real& mxy) const;
};

/**
 * @brief advance (Newmark) or differentiate (RK) one relaxation mechanism
 *
 * Pointwise counterpart of the CPU element update. Under Newmark this is a
 * read-modify-write on att_eps and is NOT idempotent -- see the class brief.
 *
 * @param ispec  element index, local to this material
 * @param p      mechanism index, in [0,nsls)
 * @param q      GLL point within the element
 * @param exx,eyy,ezz,eyz,exz,exy  strain driving the mechanism, tensor convention
 * @param[out] mxx,myy,mzz,myz,mxz,mxy  the mechanism's memory variable for THIS
 *             step, i.e. att_n+1 under Newmark and att_n under RK. This is the
 *             physical variable in both cases, never the shifted b.
 */
WAVESEM_INLINE
void ViscoElastic::step_memory(
    int ispec,int p,int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& mxx, Real& myy, Real& mzz,
    Real& myz, Real& mxz, Real& mxy) const
{
    // The six Voigt components are written out as scalars rather than held in Real[6]
    // arrays: a runtime-indexed local array is addressable, so it lands in local memory
    // on the device instead of registers. Order matches att_eps: xx yy zz yz xz xy.
    if(!is_rk) {
        // Newmark: att_eps stores b, so att = c0*b + c2*s falls out of the same load
        // the recurrence needs -- no previous-strain buffer is involved at all.
        // mem_coef keeps the physical (c0,c1,c2); the shift r is derived here, once
        // per mechanism rather than per component, and is negligible against the
        // memory traffic this loop is bound by.
        const Real c0 = mem_coef(p,0), c1 = mem_coef(p,1), c2 = mem_coef(p,2);
        const Real r = c1 / c0;

        mxx = c0 * att_eps(ispec,p,0,q) + c2 * exx;
        myy = c0 * att_eps(ispec,p,1,q) + c2 * eyy;
        mzz = c0 * att_eps(ispec,p,2,q) + c2 * ezz;
        myz = c0 * att_eps(ispec,p,3,q) + c2 * eyz;
        mxz = c0 * att_eps(ispec,p,4,q) + c2 * exz;
        mxy = c0 * att_eps(ispec,p,5,q) + c2 * exy;

        att_eps(ispec,p,0,q) = mxx + r * exx;
        att_eps(ispec,p,1,q) = myy + r * eyy;
        att_eps(ispec,p,2,q) = mzz + r * ezz;
        att_eps(ispec,p,3,q) = myz + r * eyz;
        att_eps(ispec,p,4,q) = mxz + r * exz;
        att_eps(ispec,p,5,q) = mxy + r * exy;
    }
    else {
        // RK: att_eps IS att and is advanced by the integrator; only its derivative
        // is produced here.
        const Real w = mem_coef(p,0);

        mxx = att_eps(ispec,p,0,q);
        myy = att_eps(ispec,p,1,q);
        mzz = att_eps(ispec,p,2,q);
        myz = att_eps(ispec,p,3,q);
        mxz = att_eps(ispec,p,4,q);
        mxy = att_eps(ispec,p,5,q);

        att_eps_rhs(ispec,p,0,q) = -w * mxx + exx;
        att_eps_rhs(ispec,p,1,q) = -w * myy + eyy;
        att_eps_rhs(ispec,p,2,q) = -w * mzz + ezz;
        att_eps_rhs(ispec,p,3,q) = -w * myz + eyz;
        att_eps_rhs(ispec,p,4,q) = -w * mxz + exz;
        att_eps_rhs(ispec,p,5,q) = -w * mxy + exy;
    }
}

/**
 * @brief viscoelastic stress at a single quadrature point
 *
 * @warning Advances the memory variables as a side effect. Call exactly once per
 *          (element, GLL point) per step, and on the device only from threads with
 *          q < constants::NGLLEM. See the class brief.
 *
 * @param ispec  element index, local to this material
 * @param q      GLL point within the element, in [0,N)
 * @param exx,eyy,ezz  normal strain components
 * @param eyz,exz,exy  TENSOR shear strains (half the engineering shear)
 * @param[out] sxx,syy,szz  normal stress components
 * @param[out] syz,sxz,sxy  shear stress components
 */
WAVESEM_INLINE
void ViscoElastic::compute_stress(
    int ispec,int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz,
    Real& syz, Real& sxz, Real& sxy) const
{
    if(this->anisotropy) {
        this->compute_stress_aniso(ispec,q,exx,eyy,ezz,eyz,exz,exy,
                                   sxx,syy,szz,syz,sxz,sxy);
    }
    else {
        this->compute_stress_iso(ispec,q,exx,eyy,ezz,eyz,exz,exy,
                                 sxx,syy,szz,syz,sxz,sxy);
    }
}

/**
 * @brief isotropic viscoelastic stress
 *
 * The elastic stress built from the unrelaxed moduli (kappa*scale_k, mu*scale_m),
 * plus one correction per standard linear solid built from that mechanism's memory
 * variable with the same algebraic form and the per-mechanism factors Dfac_k/Dfac_m.
 * The mechanisms are advanced inside the same loop, so att_eps is touched once.
 *
 * @param ispec  element index, local to this material
 * @param q      GLL point within the element
 * @param exx,eyy,ezz  normal strain components
 * @param eyz,exz,exy  tensor shear strains
 * @param[out] sxx,syy,szz,syz,sxz,sxy  stress components
 */
WAVESEM_INLINE
void ViscoElastic::compute_stress_iso(
    int ispec,int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz,
    Real& syz, Real& sxz, Real& sxy) const
{
    const Real two = 2.0;
    const Real twothirds = 2.0 / 3.0;
    const Real tr = exx + eyy + ezz;

    const Real sk = scale_k(ispec, q);
    const Real sm = scale_m(ispec, q);
    const int nsls = static_cast<int>(Dfac_k.extent(1));

    {
        const Real kappa_q = this->xkappa(ispec, q);
        const Real mu_q = this->xmu(ispec, q);

        Real coef_iso = kappa_q * sk - twothirds * mu_q * sm;
        Real coef_shr = two * mu_q * sm;

        Real term_tr = coef_iso * tr;
        sxx = term_tr + coef_shr * exx;
        syy = term_tr + coef_shr * eyy;
        szz = term_tr + coef_shr * ezz;
        syz = coef_shr * eyz;
        sxz = coef_shr * exz;
        sxy = coef_shr * exy;

        // Each standard linear solid contributes an extra stress correction; the memory
        // variables are advanced in the same pass, so att_eps is touched once.
        for(int p = 0; p < nsls; p++) {
            const Real sk_p = Dfac_k(ispec,p,q);
            const Real sm_p = Dfac_m(ispec,p,q);

            Real mxx, myy, mzz, myz, mxz, mxy;
            this->step_memory(ispec,p,q,exx,eyy,ezz,eyz,exz,exy,mxx,myy,mzz,myz,mxz,mxy);
            const Real m_tr = mxx + myy + mzz;

            coef_iso = kappa_q * sk_p - twothirds * mu_q * sm_p;
            coef_shr = two * mu_q * sm_p;

            term_tr = coef_iso * m_tr;
            sxx += term_tr + coef_shr * mxx;
            syy += term_tr + coef_shr * myy;
            szz += term_tr + coef_shr * mzz;
            syz += coef_shr * myz;
            sxz += coef_shr * mxz;
            sxy += coef_shr * mxy;
        }
    }
}

/**
 * @brief anisotropic viscoelastic stress, eq. (6.21)
 *
 * Attenuation is applied only to the isotropic compression and shear parts of the
 * stiffness tensor (Carcione 1990), whose moduli are the Voigt sums
 *     Ebar = (c11+c22+c33)/3, mubar = (c44+c55+c66)/3, Kbar = Ebar - (4/3) mubar,
 * giving  c'_II = c_II - Ebar + Kbar M1 + (4/3) mubar M2,
 *         c'_IJ = c_IJ - Ebar + Kbar M1 + 2 mubar (1 - M2/3),  I != J in 1..3,
 *         c'_44 = c44 M2, c'_55 = c55 M2, c'_66 = c66 M2.
 * M1 and M2 are the SLS complex moduli of eq. (6.22); in the time domain each
 * becomes "instantaneous factor on the strain + sum_p factor_p on the memory
 * variable", which is exactly what scale_k/Dfac_k and scale_m/Dfac_m tabulate. So
 * the factors are the same arrays the isotropic branch uses -- only the moduli they
 * multiply differ (Kbar/mubar rather than kappa/mu).
 *
 * Regrouping the I,J in 1..3 block, the M-dependent part is Kbar M1 tr(e) plus the
 * deviator 2 mubar M2 (e_I - tr(e)/3) -- the same form as the isotropic law.
 *
 * NOTE eq. (6.21) is stated for an ORTHORHOMBIC c_ij and says nothing about the
 * c14..c36 coupling block or c45/c46/c56. Those are carried through purely
 * elastically here, which is the identity for an orthorhombic medium and the
 * natural reading otherwise: attenuation acts only on the isotropic parts.
 *
 * @param Kbar,mubar Voigt averages for the memory contributions
 * @param ispec  element index, local to this material
 * @param q      GLL point within the element
 * @param exx,eyy,ezz  normal strain components
 * @param eyz,exz,exy  TENSOR shear strains; doubled internally into gyz,gxz,gxy
 * @param[out] sxx,syy,szz,syz,sxz,sxy  stress components
 */
WAVESEM_INLINE
void ViscoElastic::instantaneous_aniso(
    int ispec, int q, Real& Kbar, Real& mubar,
    Real exx, Real eyy, Real ezz, Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz, Real& syz, Real& sxz, Real& sxy) const
{
    const Real two = 2.0;
    const Real third = (Real)(1./3.);
    const Real tr = exx + eyy + ezz;

    const Real sk = scale_k(ispec, q);
    const Real sm = scale_m(ispec, q);

    const StiffnessView C(&c21(ispec,0,0));
    const Real c11 = C(0,q), c12 = C(1,q), c13 = C(2,q);
    const Real c14 = C(3,q), c15 = C(4,q), c16 = C(5,q);
    const Real c22 = C(6,q), c23 = C(7,q), c24 = C(8,q);
    const Real c25 = C(9,q), c26 = C(10,q), c33 = C(11,q);
    const Real c34 = C(12,q), c35 = C(13,q), c36 = C(14,q);
    const Real c44 = C(15,q), c45 = C(16,q), c46 = C(17,q);
    const Real c55 = C(18,q), c56 = C(19,q), c66 = C(20,q);

    const Real Ebar  = (c11 + c22 + c33) * third;
    mubar = (c44 + c55 + c66) * third;
    Kbar  = Ebar - (Real)(4./3.) * mubar;

    // engineering shear strains, as the Voigt product expects
    const Real gyz = two * eyz, gxz = two * exz, gxy = two * exy;

    // purely elastic remainder: the I,J in 1..3 block with its isotropic part removed,
    // plus the coupling columns (6.21) leaves alone
    sxx = (c11 - Ebar) * exx + (c12 - Ebar + two*mubar) * eyy + (c13 - Ebar + two*mubar) * ezz
        + c14 * gyz + c15 * gxz + c16 * gxy;
    syy = (c12 - Ebar + two*mubar) * exx + (c22 - Ebar) * eyy + (c23 - Ebar + two*mubar) * ezz
        + c24 * gyz + c25 * gxz + c26 * gxy;
    szz = (c13 - Ebar + two*mubar) * exx + (c23 - Ebar + two*mubar) * eyy + (c33 - Ebar) * ezz
        + c34 * gyz + c35 * gxz + c36 * gxy;
    syz = c14 * exx + c24 * eyy + c34 * ezz + c45 * gxz + c46 * gxy;
    sxz = c15 * exx + c25 * eyy + c35 * ezz + c45 * gyz + c56 * gxy;
    sxy = c16 * exx + c26 * eyy + c36 * ezz + c46 * gyz + c56 * gxz;

    // instantaneous (unrelaxed) part of Kbar M1 and mubar M2
    {
        const Real tk = Kbar * sk * tr;
        const Real ts = two * mubar * sm;
        sxx += tk + ts * (exx - tr * third);
        syy += tk + ts * (eyy - tr * third);
        szz += tk + ts * (ezz - tr * third);
        syz += c44 * sm * gyz;
        sxz += c55 * sm * gxz;
        sxy += c66 * sm * gxy;
    }
}

WAVESEM_INLINE
void ViscoElastic::compute_stress_aniso(
    int ispec, int q,
    Real exx, Real eyy, Real ezz,
    Real eyz, Real exz, Real exy,
    Real& sxx, Real& syy, Real& szz,
    Real& syz, Real& sxz, Real& sxy) const
{
    Real Kbar, mubar;
    instantaneous_aniso(ispec, q, Kbar, mubar, exx, eyy, ezz, eyz, exz, exy,
                        sxx, syy, szz, syz, sxz, sxy);
    const Real two = 2.0, third = (Real)(1./3.);
    const StiffnessView C(&c21(ispec,0,0));
    const Real c44 = C(15,q), c55 = C(18,q), c66 = C(20,q);
    const int nsls = static_cast<int>(Dfac_k.extent(1));

    // memory-variable part, one mechanism at a time
    for(int p = 0; p < nsls; p++) {
        const Real sk_p = Dfac_k(ispec,p,q);
        const Real sm_p = Dfac_m(ispec,p,q);

        Real mxx, myy, mzz, myz, mxz, mxy;
        this->step_memory(ispec,p,q,exx,eyy,ezz,eyz,exz,exy,mxx,myy,mzz,myz,mxz,mxy);
        const Real m_tr = mxx + myy + mzz;

        const Real tk = Kbar * sk_p * m_tr;
        const Real ts = two * mubar * sm_p;
        sxx += tk + ts * (mxx - m_tr * third);
        syy += tk + ts * (myy - m_tr * third);
        szz += tk + ts * (mzz - m_tr * third);
        syz += c44 * sm_p * two * myz;
        sxz += c55 * sm_p * two * mxz;
        sxy += c66 * sm_p * two * mxy;
    }
}

} // namespace kernels

} // namespace WaveSem3D

#endif
