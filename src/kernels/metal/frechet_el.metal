// Metal counterpart of kernels/gpu/frechet_el.cu (gpu-portability plan 4.10):
// the MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal
// launchers (C++ compiler, -x c++), line for line with the CUDA ones.
// The element kernels run one threadgroup per element, NGLL3PAD threads, of
// which the first NGLLEM work; the boundary kernels one thread per (face,
// surface GLL point). See gpu/frechet_el.cu and frechet_el.cpp for the formulas.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

constant constexpr int NGLLSF = NGLL2;   // constants::NGLLSF, GLL points of a face

/// load the six Voigt strain components [xx, yy, zz, yz, xz, xy] at (ispec,q)
static inline void load_eps_voigt(device const float *eps, uint eps_e1, uint eps_e2,
                                  int ispec, int q,
                                  thread float &exx, thread float &eyy, thread float &ezz,
                                  thread float &eyz, thread float &exz, thread float &exy)
{
    exx = eps[(ispec * eps_e1 + 0) * eps_e2 + q];
    eyy = eps[(ispec * eps_e1 + 1) * eps_e2 + q];
    ezz = eps[(ispec * eps_e1 + 2) * eps_e2 + q];
    eyz = eps[(ispec * eps_e1 + 3) * eps_e2 + q];
    exz = eps[(ispec * eps_e1 + 4) * eps_e2 + q];
    exy = eps[(ispec * eps_e1 + 5) * eps_e2 + q];
}

// ---------------------------------------------------------------------------
//  density and Hessian
// ---------------------------------------------------------------------------

/// params of compute_rho_kl_el_kernel, in launcher order: dt, b_displ(2),
/// a_accel(2), conn(2), xrho(2), rho_kl(2) extents
struct rho_kl_el_params {
    float dt;
    uint b_displ_e0, b_displ_e1;
    uint a_accel_e0, a_accel_e1;
    uint conn_e0, conn_e1;
    uint xrho_e0, xrho_e1;
    uint rho_kl_e0, rho_kl_e1;
};

/** @brief density kernel, rho_kl += -dt rho (b_displ . a_accel) */
[[kernel]] void compute_rho_kl_el_kernel(
    device const float *b_displ_p [[buffer(0)]],
    device const float *a_accel_p [[buffer(1)]],
    device const int   *conn_p    [[buffer(2)]],
    device const float *xrho_p    [[buffer(3)]],
    device float       *rho_kl_p  [[buffer(4)]],
    constant rho_kl_el_params &p  [[buffer(5)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *b_displ = b_displ_p;
    const uint b_displ_e1 = p.b_displ_e1;
    device const float *a_accel = a_accel_p;
    const uint a_accel_e1 = p.a_accel_e1;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *xrho = xrho_p;
    const uint xrho_e1 = p.xrho_e1;
    device float *rho_kl = rho_kl_p;
    const uint rho_kl_e1 = p.rho_kl_e1;

    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;

    const int inode = conn[ispec * conn_e1 + q];
    const float x = xrho[ispec * xrho_e1 + q];

    float s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_displ[inode * b_displ_e1 + d] * a_accel[inode * a_accel_e1 + d];
    }
    rho_kl[ispec * rho_kl_e1 + q] += -p.dt * x * s;
}

/// params of compute_hess_kl_el_kernel, in launcher order: dt, conn(2),
/// b_accel(2), a_accel(2), hess_kl(2) extents
struct hess_kl_el_params {
    float dt;
    uint conn_e0, conn_e1;
    uint b_accel_e0, b_accel_e1;
    uint a_accel_e0, a_accel_e1;
    uint hess_kl_e0, hess_kl_e1;
};

/** @brief pseudo-Hessian kernel, hess_kl += dt (b_accel . a_accel) */
[[kernel]] void compute_hess_kl_el_kernel(
    device const int   *conn_p    [[buffer(0)]],
    device const float *b_accel_p [[buffer(1)]],
    device const float *a_accel_p [[buffer(2)]],
    device float       *hess_kl_p [[buffer(3)]],
    constant hess_kl_el_params &p [[buffer(4)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *b_accel = b_accel_p;
    const uint b_accel_e1 = p.b_accel_e1;
    device const float *a_accel = a_accel_p;
    const uint a_accel_e1 = p.a_accel_e1;
    device float *hess_kl = hess_kl_p;
    const uint hess_kl_e1 = p.hess_kl_e1;

    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;

    const int inode = conn[ispec * conn_e1 + q];

    float s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_accel[inode * b_accel_e1 + d] * a_accel[inode * a_accel_e1 + d] * p.dt;
    }
    hess_kl[ispec * hess_kl_e1 + q] += s;
}

// ---------------------------------------------------------------------------
//  stiffness kernels without attenuation
// ---------------------------------------------------------------------------

/// params of compute_noatt_kl_iso_el_kernel, in launcher order: dt, b_eps(3),
/// a_eps(3), xkappa(2), xmu(2), kappa_kl(2), mu_kl(2) extents
struct noatt_kl_iso_el_params {
    float dt;
    uint b_eps_e0, b_eps_e1, b_eps_e2;
    uint a_eps_e0, a_eps_e1, a_eps_e2;
    uint xkappa_e0, xkappa_e1;
    uint xmu_e0, xmu_e1;
    uint kappa_kl_e0, kappa_kl_e1;
    uint mu_kl_e0, mu_kl_e1;
};

/** @brief isotropic kappa and mu kernels without attenuation */
[[kernel]] void compute_noatt_kl_iso_el_kernel(
    device const float *b_eps_p    [[buffer(0)]],
    device const float *a_eps_p    [[buffer(1)]],
    device const float *xkappa_p   [[buffer(2)]],
    device const float *xmu_p      [[buffer(3)]],
    device float       *kappa_kl_p [[buffer(4)]],
    device float       *mu_kl_p    [[buffer(5)]],
    constant noatt_kl_iso_el_params &p [[buffer(6)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;
    const float dt = p.dt;

    float b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
    float a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
    load_eps_voigt(b_eps_p, p.b_eps_e1, p.b_eps_e2, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
    load_eps_voigt(a_eps_p, p.a_eps_e1, p.a_eps_e2, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

    const float mu = xmu_p[ispec * p.xmu_e1 + q];
    const float kappa = xkappa_p[ispec * p.xkappa_e1 + q];

    const float b_div = b_exx + b_eyy + b_ezz;
    const float a_div = a_exx + a_eyy + a_ezz;

    // isotropic split: the volumetric (kappa) term is the trace-strain product
    kappa_kl_p[ispec * p.kappa_kl_e1 + q] += -dt * kappa * b_div * a_div;

    // the deviatoric (mu) term, tensor inner product with engineering shears
    mu_kl_p[ispec * p.mu_kl_e1 + q] += -dt * 2.0f * mu *
        (a_exx * b_exx + a_eyy * b_eyy + a_ezz * b_ezz
        + 2.0f * (a_exz * b_exz + a_exy * b_exy + a_eyz * b_eyz)
        - (1.0f / 3.0f) * b_div * a_div);
}

/// params of compute_noatt_kl_aniso_el_kernel, in launcher order: dt, b_eps(3),
/// a_eps(3), cij_kl(3) extents
struct noatt_kl_aniso_el_params {
    float dt;
    uint b_eps_e0, b_eps_e1, b_eps_e2;
    uint a_eps_e0, a_eps_e1, a_eps_e2;
    uint cij_kl_e0, cij_kl_e1, cij_kl_e2;
};

/** @brief the 21 anisotropic C_ij kernels without attenuation */
[[kernel]] void compute_noatt_kl_aniso_el_kernel(
    device const float *b_eps_p  [[buffer(0)]],
    device const float *a_eps_p  [[buffer(1)]],
    device float       *cij_kl_p [[buffer(2)]],
    constant noatt_kl_aniso_el_params &p [[buffer(3)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;
    const float dt = p.dt;

    float b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
    float a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
    load_eps_voigt(b_eps_p, p.b_eps_e1, p.b_eps_e2, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
    load_eps_voigt(a_eps_p, p.a_eps_e1, p.a_eps_e2, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

    // cij_kl(ispec,c,q)
    device float *ck = cij_kl_p + (ispec * p.cij_kl_e1) * p.cij_kl_e2 + q;
    const uint cs = p.cij_kl_e2;

    // upper-triangular C_ij (6x6 Voigt), each the derivative of e_b^T C e_a with
    // engineering shears
    const float a_gyz = 2.0f * a_eyz, a_gxz = 2.0f * a_exz, a_gxy = 2.0f * a_exy;
    const float b_gyz = 2.0f * b_eyz, b_gxz = 2.0f * b_exz, b_gxy = 2.0f * b_exy;
    ck[0  * cs] += -dt * a_exx * b_exx;
    ck[1  * cs] += -dt * (a_eyy * b_exx + a_exx * b_eyy);
    ck[2  * cs] += -dt * (a_ezz * b_exx + a_exx * b_ezz);
    ck[3  * cs] += -dt * (a_gyz * b_exx + a_exx * b_gyz);
    ck[4  * cs] += -dt * (a_gxz * b_exx + a_exx * b_gxz);
    ck[5  * cs] += -dt * (a_gxy * b_exx + a_exx * b_gxy);
    ck[6  * cs] += -dt * a_eyy * b_eyy;
    ck[7  * cs] += -dt * (a_ezz * b_eyy + a_eyy * b_ezz);
    ck[8  * cs] += -dt * (a_gyz * b_eyy + a_eyy * b_gyz);
    ck[9  * cs] += -dt * (a_gxz * b_eyy + a_eyy * b_gxz);
    ck[10 * cs] += -dt * (a_gxy * b_eyy + a_eyy * b_gxy);
    ck[11 * cs] += -dt * a_ezz * b_ezz;
    ck[12 * cs] += -dt * (a_gyz * b_ezz + a_ezz * b_gyz);
    ck[13 * cs] += -dt * (a_gxz * b_ezz + a_ezz * b_gxz);
    ck[14 * cs] += -dt * (a_gxy * b_ezz + a_ezz * b_gxy);
    ck[15 * cs] += -dt * a_gyz * b_gyz;
    ck[16 * cs] += -dt * (a_gxz * b_gyz + a_gyz * b_gxz);
    ck[17 * cs] += -dt * (a_gxy * b_gyz + a_gyz * b_gxy);
    ck[18 * cs] += -dt * a_gxz * b_gxz;
    ck[19 * cs] += -dt * (a_gxy * b_gxz + a_gxz * b_gxy);
    ck[20 * cs] += -dt * a_gxy * b_gxy;
}

// ---------------------------------------------------------------------------
//  stiffness and Q kernels with attenuation
// ---------------------------------------------------------------------------

/// params of compute_att_kl_aniso_el_kernel, in launcher order: dt, NSLS,
/// b_eps(3), a_eps(3), xcij(3), scale_kappa(2), scale_mu(2), scale_kappa_dqi(2),
/// scale_mu_dqi(2), Dfac_k(3), Dfac_m(3), Dfac_k_dqi(3), Dfac_m_dqi(3), M_st(4),
/// cij_kl(3), Qk_kl(2), Qm_kl(2) extents
struct att_kl_aniso_el_params {
    float dt;
    int NSLS;
    uint b_eps_e0, b_eps_e1, b_eps_e2;
    uint a_eps_e0, a_eps_e1, a_eps_e2;
    uint xcij_e0, xcij_e1, xcij_e2;
    uint scale_kappa_e0, scale_kappa_e1;
    uint scale_mu_e0, scale_mu_e1;
    uint scale_kappa_dqi_e0, scale_kappa_dqi_e1;
    uint scale_mu_dqi_e0, scale_mu_dqi_e1;
    uint Dfac_k_e0, Dfac_k_e1, Dfac_k_e2;
    uint Dfac_m_e0, Dfac_m_e1, Dfac_m_e2;
    uint Dfac_k_dqi_e0, Dfac_k_dqi_e1, Dfac_k_dqi_e2;
    uint Dfac_m_dqi_e0, Dfac_m_dqi_e1, Dfac_m_dqi_e2;
    uint M_st_e0, M_st_e1, M_st_e2, M_st_e3;
    uint cij_kl_e0, cij_kl_e1, cij_kl_e2;
    uint Qk_kl_e0, Qk_kl_e1;
    uint Qm_kl_e0, Qm_kl_e1;
};

/** @brief anisotropic C_ij, Qk and Qm kernels with attenuation (compute_att_kl_aniso_el) */
[[kernel]] void compute_att_kl_aniso_el_kernel(
    device const float *b_eps_p           [[buffer(0)]],
    device const float *a_eps_p           [[buffer(1)]],
    device const float *xcij_p            [[buffer(2)]],
    device const float *scale_kappa_p     [[buffer(3)]],
    device const float *scale_mu_p        [[buffer(4)]],
    device const float *scale_kappa_dqi_p [[buffer(5)]],
    device const float *scale_mu_dqi_p    [[buffer(6)]],
    device const float *Dfac_k_p          [[buffer(7)]],
    device const float *Dfac_m_p          [[buffer(8)]],
    device const float *Dfac_k_dqi_p      [[buffer(9)]],
    device const float *Dfac_m_dqi_p      [[buffer(10)]],
    device const float *M_st_p            [[buffer(11)]],
    device float       *cij_kl_p          [[buffer(12)]],
    device float       *Qk_kl_p           [[buffer(13)]],
    device float       *Qm_kl_p           [[buffer(14)]],
    constant att_kl_aniso_el_params &p    [[buffer(15)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;
    const float dt = p.dt;

    float b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
    float a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
    load_eps_voigt(b_eps_p, p.b_eps_e1, p.b_eps_e2, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
    load_eps_voigt(a_eps_p, p.a_eps_e1, p.a_eps_e2, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

    const float two = 2.0f;
    const float third = 1.0f / 3.0f;
    const float four_ninths = 4.0f / 9.0f;

    const float a_tr = a_exx + a_eyy + a_ezz;
    const float b_tr = b_exx + b_eyy + b_ezz;

    // engineering shears, as the Voigt product expects
    const float a_gyz = two * a_eyz, a_gxz = two * a_exz, a_gxy = two * a_exy;
    const float b_gyz = two * b_eyz, b_gxz = two * b_exz, b_gxy = two * b_exy;

    // attenuated strain measures, and the same with the Q^-1 derivative factors
    float Tk = scale_kappa_p[ispec * p.scale_kappa_e1 + q] * a_tr;
    float Tk_dqi = scale_kappa_dqi_p[ispec * p.scale_kappa_dqi_e1 + q] * a_tr;
    const float sm = scale_mu_p[ispec * p.scale_mu_e1 + q];
    const float sm_dqi = scale_mu_dqi_p[ispec * p.scale_mu_dqi_e1 + q];
    float Dxx = sm * (a_exx - third * a_tr);
    float Dyy = sm * (a_eyy - third * a_tr);
    float Dzz = sm * (a_ezz - third * a_tr);
    float Gyz = sm * a_gyz, Gxz = sm * a_gxz, Gxy = sm * a_gxy;
    float Dxx_dqi = sm_dqi * (a_exx - third * a_tr);
    float Dyy_dqi = sm_dqi * (a_eyy - third * a_tr);
    float Dzz_dqi = sm_dqi * (a_ezz - third * a_tr);
    float Gyz_dqi = sm_dqi * a_gyz, Gxz_dqi = sm_dqi * a_gxz, Gxy_dqi = sm_dqi * a_gxy;

    const uint M1 = p.M_st_e1, M2 = p.M_st_e2, M3 = p.M_st_e3;
    for (int ip = 0; ip < p.NSLS; ++ip) {
        // M_st(ispec,ip,c,q)
        device const float *M = M_st_p + ((ispec * M1 + ip) * M2) * M3 + q;
        const float mxx = M[0 * M3], myy = M[1 * M3], mzz = M[2 * M3];
        const float myz = M[3 * M3], mxz = M[4 * M3], mxy = M[5 * M3];
        const float m_tr = mxx + myy + mzz;
        const float dk = Dfac_k_p[(ispec * p.Dfac_k_e1 + ip) * p.Dfac_k_e2 + q];
        const float dm = Dfac_m_p[(ispec * p.Dfac_m_e1 + ip) * p.Dfac_m_e2 + q];
        const float dk_dqi = Dfac_k_dqi_p[(ispec * p.Dfac_k_dqi_e1 + ip) * p.Dfac_k_dqi_e2 + q];
        const float dm_dqi = Dfac_m_dqi_p[(ispec * p.Dfac_m_dqi_e1 + ip) * p.Dfac_m_dqi_e2 + q];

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
    const float ebar_term = third * (Tk - a_tr) * b_tr;
    const float mubar_term = third * two * (a_tr * b_tr - (a_exx * b_exx + a_eyy * b_eyy + a_ezz * b_ezz)
                             + Dxx * b_exx + Dyy * b_eyy + Dzz * b_ezz)
                             - four_ninths * Tk * b_tr;

    device float *ck = cij_kl_p + (ispec * p.cij_kl_e1) * p.cij_kl_e2 + q;
    const uint cs = p.cij_kl_e2;
    ck[0  * cs] += -dt * (a_exx * b_exx + ebar_term);
    ck[1  * cs] += -dt * (a_eyy * b_exx + a_exx * b_eyy);
    ck[2  * cs] += -dt * (a_ezz * b_exx + a_exx * b_ezz);
    ck[3  * cs] += -dt * (a_gyz * b_exx + a_exx * b_gyz);
    ck[4  * cs] += -dt * (a_gxz * b_exx + a_exx * b_gxz);
    ck[5  * cs] += -dt * (a_gxy * b_exx + a_exx * b_gxy);
    ck[6  * cs] += -dt * (a_eyy * b_eyy + ebar_term);
    ck[7  * cs] += -dt * (a_ezz * b_eyy + a_eyy * b_ezz);
    ck[8  * cs] += -dt * (a_gyz * b_eyy + a_eyy * b_gyz);
    ck[9  * cs] += -dt * (a_gxz * b_eyy + a_eyy * b_gxz);
    ck[10 * cs] += -dt * (a_gxy * b_eyy + a_eyy * b_gxy);
    ck[11 * cs] += -dt * (a_ezz * b_ezz + ebar_term);
    ck[12 * cs] += -dt * (a_gyz * b_ezz + a_ezz * b_gyz);
    ck[13 * cs] += -dt * (a_gxz * b_ezz + a_ezz * b_gxz);
    ck[14 * cs] += -dt * (a_gxy * b_ezz + a_ezz * b_gxy);
    ck[15 * cs] += -dt * (Gyz * b_gyz + mubar_term);
    ck[16 * cs] += -dt * (a_gxz * b_gyz + a_gyz * b_gxz);
    ck[17 * cs] += -dt * (a_gxy * b_gyz + a_gyz * b_gxy);
    ck[18 * cs] += -dt * (Gxz * b_gxz + mubar_term);
    ck[19 * cs] += -dt * (a_gxy * b_gxz + a_gxz * b_gxy);
    ck[20 * cs] += -dt * (Gxy * b_gxy + mubar_term);

    // xcij(ispec,c,q)
    device const float *xc = xcij_p + (ispec * p.xcij_e1) * p.xcij_e2 + q;
    const uint xs = p.xcij_e2;
    const float c44 = xc[15 * xs], c55 = xc[18 * xs], c66 = xc[20 * xs];
    const float mubar = third * (c44 + c55 + c66);
    const float Kbar = third * (xc[0 * xs] + xc[6 * xs] + xc[11 * xs])
                     - (4.0f / 3.0f) * mubar;

    Qk_kl_p[ispec * p.Qk_kl_e1 + q] += -dt * Kbar * Tk_dqi * b_tr;
    Qm_kl_p[ispec * p.Qm_kl_e1 + q] += -dt * (two * mubar * (Dxx_dqi * b_exx + Dyy_dqi * b_eyy + Dzz_dqi * b_ezz)
                            + c44 * Gyz_dqi * b_gyz + c55 * Gxz_dqi * b_gxz + c66 * Gxy_dqi * b_gxy);
}

/// params of compute_att_kl_iso_el_kernel, in launcher order: dt, NSLS,
/// b_eps(3), a_eps(3), xkappa(2), xmu(2), scale_kappa(2), scale_mu(2),
/// scale_kappa_dqi(2), scale_mu_dqi(2), Dfac_k(3), Dfac_m(3), Dfac_k_dqi(3),
/// Dfac_m_dqi(3), M_st(4), kappa_kl(2), mu_kl(2), Qk_kl(2), Qm_kl(2) extents
struct att_kl_iso_el_params {
    float dt;
    int NSLS;
    uint b_eps_e0, b_eps_e1, b_eps_e2;
    uint a_eps_e0, a_eps_e1, a_eps_e2;
    uint xkappa_e0, xkappa_e1;
    uint xmu_e0, xmu_e1;
    uint scale_kappa_e0, scale_kappa_e1;
    uint scale_mu_e0, scale_mu_e1;
    uint scale_kappa_dqi_e0, scale_kappa_dqi_e1;
    uint scale_mu_dqi_e0, scale_mu_dqi_e1;
    uint Dfac_k_e0, Dfac_k_e1, Dfac_k_e2;
    uint Dfac_m_e0, Dfac_m_e1, Dfac_m_e2;
    uint Dfac_k_dqi_e0, Dfac_k_dqi_e1, Dfac_k_dqi_e2;
    uint Dfac_m_dqi_e0, Dfac_m_dqi_e1, Dfac_m_dqi_e2;
    uint M_st_e0, M_st_e1, M_st_e2, M_st_e3;
    uint kappa_kl_e0, kappa_kl_e1;
    uint mu_kl_e0, mu_kl_e1;
    uint Qk_kl_e0, Qk_kl_e1;
    uint Qm_kl_e0, Qm_kl_e1;
};

/** @brief isotropic kappa, mu, Qk and Qm kernels with attenuation, four channels */
[[kernel]] void compute_att_kl_iso_el_kernel(
    device const float *b_eps_p           [[buffer(0)]],
    device const float *a_eps_p           [[buffer(1)]],
    device const float *xkappa_p          [[buffer(2)]],
    device const float *xmu_p             [[buffer(3)]],
    device const float *scale_kappa_p     [[buffer(4)]],
    device const float *scale_mu_p        [[buffer(5)]],
    device const float *scale_kappa_dqi_p [[buffer(6)]],
    device const float *scale_mu_dqi_p    [[buffer(7)]],
    device const float *Dfac_k_p          [[buffer(8)]],
    device const float *Dfac_m_p          [[buffer(9)]],
    device const float *Dfac_k_dqi_p      [[buffer(10)]],
    device const float *Dfac_m_dqi_p      [[buffer(11)]],
    device const float *M_st_p            [[buffer(12)]],
    device float       *kappa_kl_p        [[buffer(13)]],
    device float       *mu_kl_p           [[buffer(14)]],
    device float       *Qk_kl_p           [[buffer(15)]],
    device float       *Qm_kl_p           [[buffer(16)]],
    constant att_kl_iso_el_params &p      [[buffer(17)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;
    const float dt = p.dt;

    float b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
    float a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
    load_eps_voigt(b_eps_p, p.b_eps_e1, p.b_eps_e2, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
    load_eps_voigt(a_eps_p, p.a_eps_e1, p.a_eps_e2, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

    const float mu = xmu_p[ispec * p.xmu_e1 + q];
    const float kappa = xkappa_p[ispec * p.xkappa_e1 + q];

    const float a_tr = a_exx + a_eyy + a_ezz;
    const float two_thirds = 2.0f / 3.0f;
    const float two = 2.0f;

    const uint M1 = p.M_st_e1, M2 = p.M_st_e2, M3 = p.M_st_e3;

    for (int istage = 0; istage < 4; ++istage) {
        float sk = 0;
        float sm = 0;

        // four accumulation channels: kappa, Qk (dQ^{-1}), mu, Qm (dQ^{-1})
        if (istage == 0) {
            sk = scale_kappa_p[ispec * p.scale_kappa_e1 + q];
        } else if (istage == 1) {
            sk = scale_kappa_dqi_p[ispec * p.scale_kappa_dqi_e1 + q];
        } else if (istage == 2) {
            sm = scale_mu_p[ispec * p.scale_mu_e1 + q];
        } else {
            sm = scale_mu_dqi_p[ispec * p.scale_mu_dqi_e1 + q];
        }

        float sxx = (sk * kappa - two_thirds * mu * sm) * a_tr + two * mu * sm * a_exx;
        float syy = (sk * kappa - two_thirds * mu * sm) * a_tr + two * mu * sm * a_eyy;
        float szz = (sk * kappa - two_thirds * mu * sm) * a_tr + two * mu * sm * a_ezz;
        float sxy = two * mu * sm * a_exy;
        float sxz = two * mu * sm * a_exz;
        float syz = two * mu * sm * a_eyz;

        // memory-variable (SLS) stress contributions of this stage
        for (int ip = 0; ip < p.NSLS; ++ip) {
            if (istage == 0) {
                sk = Dfac_k_p[(ispec * p.Dfac_k_e1 + ip) * p.Dfac_k_e2 + q];
                sm = 0;
            } else if (istage == 1) {
                sk = Dfac_k_dqi_p[(ispec * p.Dfac_k_dqi_e1 + ip) * p.Dfac_k_dqi_e2 + q];
                sm = 0;
            } else if (istage == 2) {
                sk = 0;
                sm = Dfac_m_p[(ispec * p.Dfac_m_e1 + ip) * p.Dfac_m_e2 + q];
            } else {
                sk = 0;
                sm = Dfac_m_dqi_p[(ispec * p.Dfac_m_dqi_e1 + ip) * p.Dfac_m_dqi_e2 + q];
            }

            // M_st(ispec,ip,c,q)
            device const float *M = M_st_p + ((ispec * M1 + ip) * M2) * M3 + q;
            const float m_tr = M[0 * M3]
                             + M[1 * M3]
                             + M[2 * M3];

            sxx += (sk * kappa - two_thirds * mu * sm) * m_tr + two * mu * sm * M[0 * M3];
            syy += (sk * kappa - two_thirds * mu * sm) * m_tr + two * mu * sm * M[1 * M3];
            szz += (sk * kappa - two_thirds * mu * sm) * m_tr + two * mu * sm * M[2 * M3];
            sxy += two * mu * sm * M[5 * M3];
            sxz += two * mu * sm * M[4 * M3];
            syz += two * mu * sm * M[3 * M3];
        }

        const float out_mu = -(sxx * b_exx + syy * b_eyy + szz * b_ezz
            + two * sxy * b_exy + two * sxz * b_exz + two * syz * b_eyz) * dt;
        const float out_kappa = -(sxx * b_exx + syy * b_eyy + szz * b_ezz) * dt;

        if (istage == 0) {
            kappa_kl_p[ispec * p.kappa_kl_e1 + q] += out_kappa;
        } else if (istage == 1) {
            Qk_kl_p[ispec * p.Qk_kl_e1 + q] += out_kappa;
        } else if (istage == 2) {
            mu_kl_p[ispec * p.mu_kl_e1 + q] += out_mu;
        } else {
            Qm_kl_p[ispec * p.Qm_kl_e1 + q] += out_mu;
        }
    }
}

// ---------------------------------------------------------------------------
//  boundary (interface) kernels
// ---------------------------------------------------------------------------

/// the arrays of one solid side read by bdry_scalar: pointers and the extents
/// the indexing needs (xrho_e0 is the element count)
struct bdry_side {
    device const float *norm; uint norm_e1, norm_e2;
    device const int *conn; uint conn_e1;
    device const float *xrho; uint xrho_e0, xrho_e1;
    device const float *xkappa; uint xkappa_e1;
    device const float *xmu; uint xmu_e1;
    device const float *xcij; uint xcij_e1, xcij_e2;
    device const float *b_displ; uint b_displ_e1;
    device const float *a_accel; uint a_accel_e1;
    device const float *b_ds; uint b_ds_e1, b_ds_e2, b_ds_e3;
    device const float *a_ds; uint a_ds_e1, a_ds_e2, a_ds_e3;
};

/// position of C_mn (m,n Voigt indices) in the 21 stored upper-triangular entries
static inline int find_index_in_c66(int m, int n)
{
    if(m > n) {
        int tmp = m;
        m = n;
        n = tmp;
    }
    return m * 6 + n - (m * (m + 1)) / 2;
}

/**
 * @brief compute_boundary_kernels_impl_scalar of gpu/frechet_el.cu: the
 *        contribution of one face GLL point (rho, stiffness and normal-derivative
 *        terms, eq 5.4) before the dt factor; 0 for a missing face (ielem -1)
 */
static inline float bdry_scalar(int ielem, int igll2, int iface,
                                device const int *gll_nodes, uint gll_nodes_e1,
                                thread const bdry_side &s, int offset, bool ENABLE_ANISO)
{
    float out = 0;
    const int nspec = int(s.xrho_e0);
    const int ispec = ielem - offset;

    if(ispec < 0 || ispec >= nspec) return out;

    // voigt mapping
    const int voigt_map[3][3] = {
        {0, 5, 4},
        {5, 1, 3},
        {4, 3, 2}
    };

    const int q = gll_nodes[iface * gll_nodes_e1 + igll2];
    const int inode = s.conn[ispec * s.conn_e1 + q];

    // b_ds(ispec,i,j,q), a_ds(ispec,i,j,q)
    #define B_DS(i,j) s.b_ds[((ispec * s.b_ds_e1 + (i)) * s.b_ds_e2 + (j)) * s.b_ds_e3 + q]
    #define A_DS(i,j) s.a_ds[((ispec * s.a_ds_e1 + (i)) * s.a_ds_e2 + (j)) * s.a_ds_e3 + q]

    // the rho term
    out += s.xrho[ispec * s.xrho_e1 + q] * (
        s.b_displ[inode * s.b_displ_e1 + 0] * s.a_accel[inode * s.a_accel_e1 + 0] +
        + s.b_displ[inode * s.b_displ_e1 + 1] * s.a_accel[inode * s.a_accel_e1 + 1] +
        + s.b_displ[inode * s.b_displ_e1 + 2] * s.a_accel[inode * s.a_accel_e1 + 2]
    );

    // normal vector
    const float n[NDIM] = {
        s.norm[(iface * s.norm_e1 + igll2) * s.norm_e2 + 0],
        s.norm[(iface * s.norm_e1 + igll2) * s.norm_e2 + 1],
        s.norm[(iface * s.norm_e1 + igll2) * s.norm_e2 + 2]
    };

    // T^b_ij and T^a_ij
    float T_b[NDIM][NDIM] = {{0}};
    float T_a[NDIM][NDIM] = {{0}};

    if(!ENABLE_ANISO) {
        const float kappa_q = s.xkappa[ispec * s.xkappa_e1 + q];
        const float mu_q = s.xmu[ispec * s.xmu_e1 + q];
        const float lambda_q = kappa_q - (2.0f / 3.0f) * mu_q;

        const float b_tr = B_DS(0,0) + B_DS(1,1) + B_DS(2,2);
        const float a_tr = A_DS(0,0) + A_DS(1,1) + A_DS(2,2);
        for(int i = 0; i < NDIM; ++i) {
        for(int j = 0; j < NDIM; ++j) {
            T_b[i][j] = lambda_q * b_tr + mu_q * (B_DS(j,i) + B_DS(i,j));
            T_a[i][j] = lambda_q * a_tr + mu_q * (A_DS(j,i) + A_DS(i,j));
        }}
    }
    else {
        for(int i = 0; i < NDIM; ++i) {
        for(int j = 0; j < NDIM; ++j) {
            const int voigt_idx1 = voigt_map[i][j];
            for(int i1 = 0; i1 < NDIM; ++i1) {
            for(int j1 = 0; j1 < NDIM; ++j1) {
                const int voigt_idx2 = voigt_map[i1][j1];
                const int cij_idx = find_index_in_c66(voigt_idx1, voigt_idx2);
                const float c = s.xcij[(ispec * s.xcij_e1 + cij_idx) * s.xcij_e2 + q];
                T_b[i][j] += c * B_DS(i1,j1);
                T_a[i][j] += c * A_DS(i1,j1);
            }}
        }}
    }

    for(int i = 0; i < NDIM; ++i) {
    for(int j = 0; j < NDIM; ++j) {
        // stiffness (potential) term: +C_kjpq u_{p,q} u^dagger_{k,j} (eq 5.4, line 1b)
        out += T_b[i][j] * A_DS(i,j);
        out -= T_a[i][j] * (
            n[0] * B_DS(i,0) +
            n[1] * B_DS(i,1) +
            n[2] * B_DS(i,2)) * n[j] +
            T_b[i][j] * (
            n[0] * A_DS(i,0) +
            n[1] * A_DS(i,1) +
            n[2] * A_DS(i,2)) * n[j];
    }}

    #undef B_DS
    #undef A_DS

    return out;
}

/// params of compute_bdry_kl_el_impl, in launcher order: nfaces1, nfaces2,
/// nfaces, faces1(1), faces2(1), gll_nodes1(2), gll_nodes2(2), norm(3), conn(2),
/// xrho(2), xkappa(2), xmu(2), xcij(3), b_displ(2), a_accel(2), b_ds(4), a_ds(4)
/// extents, dt, offset, ENABLE_ANISO, bdry_kl(2) extents
struct bdry_kl_el_params {
    int nfaces1, nfaces2, nfaces;
    uint faces1_e0;
    uint faces2_e0;
    uint gll_nodes1_e0, gll_nodes1_e1;
    uint gll_nodes2_e0, gll_nodes2_e1;
    uint norm_e0, norm_e1, norm_e2;
    uint conn_e0, conn_e1;
    uint xrho_e0, xrho_e1;
    uint xkappa_e0, xkappa_e1;
    uint xmu_e0, xmu_e1;
    uint xcij_e0, xcij_e1, xcij_e2;
    uint b_displ_e0, b_displ_e1;
    uint a_accel_e0, a_accel_e1;
    uint b_ds_e0, b_ds_e1, b_ds_e2, b_ds_e3;
    uint a_ds_e0, a_ds_e1, a_ds_e2, a_ds_e3;
    float dt;
    int offset;
    int ENABLE_ANISO;
    uint bdry_kl_e0, bdry_kl_e1;
};

/// boundary kernel over free-surface/interface faces: bdry_kl += (s_top - s_bot) dt
[[kernel]] void compute_bdry_kl_el_impl(
    device const int   *faces1_p     [[buffer(0)]],
    device const int   *faces2_p     [[buffer(1)]],
    device const int   *gll_nodes1_p [[buffer(2)]],
    device const int   *gll_nodes2_p [[buffer(3)]],
    device const float *norm_p       [[buffer(4)]],
    device const int   *conn_p       [[buffer(5)]],
    device const float *xrho_p       [[buffer(6)]],
    device const float *xkappa_p     [[buffer(7)]],
    device const float *xmu_p        [[buffer(8)]],
    device const float *xcij_p       [[buffer(9)]],
    device const float *b_displ_p    [[buffer(10)]],
    device const float *a_accel_p    [[buffer(11)]],
    device const float *b_ds_p       [[buffer(12)]],
    device const float *a_ds_p       [[buffer(13)]],
    device float       *bdry_kl_p    [[buffer(14)]],
    constant bdry_kl_el_params &p    [[buffer(15)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    const int idx = blockIdx_x * blockDim_x + threadIdx_x;

    // each thread handles one face point, on a boundary or an interface
    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;
    if (iface >= p.nfaces) return;

    const int ielem_bot = p.nfaces1 == 0 ? -1 : faces1_p[iface];
    const int ielem_top = p.nfaces2 == 0 ? -1 : faces2_p[iface];

    bdry_side s;
    s.norm = norm_p; s.norm_e1 = p.norm_e1; s.norm_e2 = p.norm_e2;
    s.conn = conn_p; s.conn_e1 = p.conn_e1;
    s.xrho = xrho_p; s.xrho_e0 = p.xrho_e0; s.xrho_e1 = p.xrho_e1;
    s.xkappa = xkappa_p; s.xkappa_e1 = p.xkappa_e1;
    s.xmu = xmu_p; s.xmu_e1 = p.xmu_e1;
    s.xcij = xcij_p; s.xcij_e1 = p.xcij_e1; s.xcij_e2 = p.xcij_e2;
    s.b_displ = b_displ_p; s.b_displ_e1 = p.b_displ_e1;
    s.a_accel = a_accel_p; s.a_accel_e1 = p.a_accel_e1;
    s.b_ds = b_ds_p; s.b_ds_e1 = p.b_ds_e1; s.b_ds_e2 = p.b_ds_e2; s.b_ds_e3 = p.b_ds_e3;
    s.a_ds = a_ds_p; s.a_ds_e1 = p.a_ds_e1; s.a_ds_e2 = p.a_ds_e2; s.a_ds_e3 = p.a_ds_e3;

    const bool aniso = p.ENABLE_ANISO != 0;
    const float s_bot = bdry_scalar(ielem_bot, igll2, iface, gll_nodes1_p, p.gll_nodes1_e1,
                                    s, p.offset, aniso);
    const float s_top = bdry_scalar(ielem_top, igll2, iface, gll_nodes2_p, p.gll_nodes2_e1,
                                    s, p.offset, aniso);

    bdry_kl_p[iface * p.bdry_kl_e1 + igll2] += (s_top - s_bot) * p.dt;
}

/// params of compute_bdry_kl_coupling_impl, in launcher order: nfaces,
/// faces_ac(1), faces_el(1), gll_nodes_ac(2), gll_nodes_el(2), norm(3),
/// conn_ac(2), conn_el(2), xrho_ac(2), xrho_el(2), xkappa_ac(2), xkappa_el(2),
/// xmu_el(2), xcij_el(3), b_chi(1), a_chi(1), a_ddci(1), b_displ_ac(3),
/// a_displ_ac(3), a_accel_ac(3), b_displ_el(2), a_displ_el(2), a_accel_el(2),
/// b_ds_ac(4), a_ds_ac(4), b_ds_el(4), a_ds_el(4) extents, dt, offset_el,
/// offset_ac, ENABLE_ANISO, bdry_kl(2) extents
struct bdry_kl_coupling_params {
    int nfaces;
    uint faces_ac_e0;
    uint faces_el_e0;
    uint gll_nodes_ac_e0, gll_nodes_ac_e1;
    uint gll_nodes_el_e0, gll_nodes_el_e1;
    uint norm_e0, norm_e1, norm_e2;
    uint conn_ac_e0, conn_ac_e1;
    uint conn_el_e0, conn_el_e1;
    uint xrho_ac_e0, xrho_ac_e1;
    uint xrho_el_e0, xrho_el_e1;
    uint xkappa_ac_e0, xkappa_ac_e1;
    uint xkappa_el_e0, xkappa_el_e1;
    uint xmu_el_e0, xmu_el_e1;
    uint xcij_el_e0, xcij_el_e1, xcij_el_e2;
    uint b_chi_e0;
    uint a_chi_e0;
    uint a_ddci_e0;
    uint b_displ_ac_e0, b_displ_ac_e1, b_displ_ac_e2;
    uint a_displ_ac_e0, a_displ_ac_e1, a_displ_ac_e2;
    uint a_accel_ac_e0, a_accel_ac_e1, a_accel_ac_e2;
    uint b_displ_el_e0, b_displ_el_e1;
    uint a_displ_el_e0, a_displ_el_e1;
    uint a_accel_el_e0, a_accel_el_e1;
    uint b_ds_ac_e0, b_ds_ac_e1, b_ds_ac_e2, b_ds_ac_e3;
    uint a_ds_ac_e0, a_ds_ac_e1, a_ds_ac_e2, a_ds_ac_e3;
    uint b_ds_el_e0, b_ds_el_e1, b_ds_el_e2, b_ds_el_e3;
    uint a_ds_el_e0, a_ds_el_e1, a_ds_el_e2, a_ds_el_e3;
    float dt;
    int offset_el;
    int offset_ac;
    int ENABLE_ANISO;
    uint bdry_kl_e0, bdry_kl_e1;
};

/// fluid-solid coupling boundary kernel: bdry_kl += (kl_el - kl_ac) dt
[[kernel]] void compute_bdry_kl_coupling_impl(
    device const int   *faces_ac_p     [[buffer(0)]],
    device const int   *faces_el_p     [[buffer(1)]],
    device const int   *gll_nodes_ac_p [[buffer(2)]],
    device const int   *gll_nodes_el_p [[buffer(3)]],
    device const float *norm_p         [[buffer(4)]],
    device const int   *conn_ac_p      [[buffer(5)]],
    device const int   *conn_el_p      [[buffer(6)]],
    device const float *xrho_ac_p      [[buffer(7)]],
    device const float *xrho_el_p      [[buffer(8)]],
    device const float *xkappa_ac_p    [[buffer(9)]],
    device const float *xkappa_el_p    [[buffer(10)]],
    device const float *xmu_el_p       [[buffer(11)]],
    device const float *xcij_el_p      [[buffer(12)]],
    device const float *b_chi_p        [[buffer(13)]],
    device const float *a_chi_p        [[buffer(14)]],
    device const float *a_ddci_p       [[buffer(15)]],
    device const float *b_displ_ac_p   [[buffer(16)]],
    device const float *a_displ_ac_p   [[buffer(17)]],
    device const float *a_accel_ac_p   [[buffer(18)]],
    device const float *b_displ_el_p   [[buffer(19)]],
    device const float *a_displ_el_p   [[buffer(20)]],
    device const float *a_accel_el_p   [[buffer(21)]],
    device const float *b_ds_ac_p      [[buffer(22)]],
    device const float *a_ds_ac_p      [[buffer(23)]],
    device const float *b_ds_el_p      [[buffer(24)]],
    device const float *a_ds_el_p      [[buffer(25)]],
    device float       *bdry_kl_p      [[buffer(26)]],
    constant bdry_kl_coupling_params &p [[buffer(27)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    // each thread handles one coupling face and one surface GLL point
    const int idx = blockIdx_x * blockDim_x + threadIdx_x;
    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;
    if(iface >= p.nfaces) return;

    const int ielem_ac = faces_ac_p[iface];
    const int ielem_el = faces_el_p[iface];
    const int ispec_ac = ielem_ac - p.offset_ac;
    const int ispec_el = ielem_el - p.offset_el;

    float b_u_el[NDIM], a_u_el[NDIM];
    float b_u_ac[NDIM], a_u_ac[NDIM];
    float n[NDIM];

    const int igll3_el = gll_nodes_el_p[iface * p.gll_nodes_el_e1 + igll2];
    const int igll3_ac = gll_nodes_ac_p[iface * p.gll_nodes_ac_e1 + igll2];
    const int inode_el = conn_el_p[ispec_el * p.conn_el_e1 + igll3_el];
    for(int d = 0; d < NDIM; ++d) {
        b_u_el[d] = b_displ_el_p[inode_el * p.b_displ_el_e1 + d];
        a_u_el[d] = a_accel_el_p[inode_el * p.a_accel_el_e1 + d];
    }

    for(int d = 0; d < NDIM; ++d) {
        n[d] = norm_p[(iface * p.norm_e1 + igll2) * p.norm_e2 + d];
    }

    // elastic-side boundary kernel (rho + stiffness + normal-derivative terms)
    bdry_side s;
    s.norm = norm_p; s.norm_e1 = p.norm_e1; s.norm_e2 = p.norm_e2;
    s.conn = conn_el_p; s.conn_e1 = p.conn_el_e1;
    s.xrho = xrho_el_p; s.xrho_e0 = p.xrho_el_e0; s.xrho_e1 = p.xrho_el_e1;
    s.xkappa = xkappa_el_p; s.xkappa_e1 = p.xkappa_el_e1;
    s.xmu = xmu_el_p; s.xmu_e1 = p.xmu_el_e1;
    s.xcij = xcij_el_p; s.xcij_e1 = p.xcij_el_e1; s.xcij_e2 = p.xcij_el_e2;
    s.b_displ = b_displ_el_p; s.b_displ_e1 = p.b_displ_el_e1;
    s.a_accel = a_accel_el_p; s.a_accel_e1 = p.a_accel_el_e1;
    s.b_ds = b_ds_el_p; s.b_ds_e1 = p.b_ds_el_e1; s.b_ds_e2 = p.b_ds_el_e2; s.b_ds_e3 = p.b_ds_el_e3;
    s.a_ds = a_ds_el_p; s.a_ds_e1 = p.a_ds_el_e1; s.a_ds_e2 = p.a_ds_el_e2; s.a_ds_e3 = p.a_ds_el_e3;
    float kl_el = bdry_scalar(ielem_el, igll2, iface, gll_nodes_el_p, p.gll_nodes_el_e1,
                              s, p.offset_el, p.ENABLE_ANISO != 0);

    // reload displacements for the tangential terms
    for(int d = 0; d < NDIM; ++d) {
        a_u_el[d] = a_displ_el_p[inode_el * p.a_displ_el_e1 + d];
        a_u_ac[d] = a_displ_ac_p[(ispec_ac * p.a_displ_ac_e1 + d) * p.a_displ_ac_e2 + igll3_ac];
        b_u_ac[d] = b_displ_ac_p[(ispec_ac * p.b_displ_ac_e1 + d) * p.b_displ_ac_e2 + igll3_ac];
    }

    // the fluid side has only the scalar potential and its acceleration
    const int inode_ac = conn_ac_p[ispec_ac * p.conn_ac_e1 + igll3_ac];
    const float rho_ac = xrho_ac_p[ispec_ac * p.xrho_ac_e1 + igll3_ac];
    float kl_ac = 0;
    // rho * b_u . a_accel
    for(int d = 0; d < NDIM; ++d) {
        kl_ac += rho_ac * (b_u_ac[d] * a_accel_ac_p[(ispec_ac * p.a_accel_ac_e1 + d) * p.a_accel_ac_e2 + igll3_ac]);
    }
    // + kappa^-1 * b_chi * a_ddci (eq 5.4 line 1b, eq 5.5)
    kl_ac += 1 / xkappa_ac_p[ispec_ac * p.xkappa_ac_e1 + igll3_ac] * b_chi_p[inode_ac] * a_ddci_p[inode_ac];

    // tangential term
    const float b_Tn = b_chi_p[inode_ac];
    const float a_Tn = a_chi_p[inode_ac];
    float b_Tn_sigma[NDIM], a_Tn_sigma[NDIM];
    const float b_un_ac = b_u_ac[0] * n[0] + b_u_ac[1] * n[1] + b_u_ac[2] * n[2];
    const float a_un_ac = a_u_ac[0] * n[0] + a_u_ac[1] * n[1] + a_u_ac[2] * n[2];
    for(int d = 0; d < NDIM; ++d) {
        // Tn_sigma = rho_ac (u - u_n)
        b_Tn_sigma[d] = rho_ac * (b_u_ac[d] - b_un_ac * n[d]);
        a_Tn_sigma[d] = rho_ac * (a_u_ac[d] - a_un_ac * n[d]);
    }

    // add the tangential term to kl_ac and kl_el
    for(int d = 0; d < NDIM; ++d) {
        kl_ac -= a_u_ac[d] * b_Tn_sigma[d] + b_u_ac[d] * a_Tn_sigma[d];
        kl_el -= a_u_el[d] * b_Tn_sigma[d] + b_u_el[d] * a_Tn_sigma[d];
    }

    // another tangential term (u_{i,i} - n_i n_j u_{i,j}) chi
    for(int i = 0; i < NDIM; i++) {
    for(int j = 0; j < NDIM; j++) {
        const float delta = (i == j) ? 1.0f : 0.0f;
        kl_ac -= b_ds_ac_p[((ispec_ac * p.b_ds_ac_e1 + i) * p.b_ds_ac_e2 + j) * p.b_ds_ac_e3 + igll3_ac] * (delta - n[i] * n[j]) * a_Tn +
                 a_ds_ac_p[((ispec_ac * p.a_ds_ac_e1 + i) * p.a_ds_ac_e2 + j) * p.a_ds_ac_e3 + igll3_ac] * (delta - n[i] * n[j]) * b_Tn;
        kl_el -= b_ds_el_p[((ispec_el * p.b_ds_el_e1 + i) * p.b_ds_el_e2 + j) * p.b_ds_el_e3 + igll3_el] * (delta - n[i] * n[j]) * a_Tn +
                 a_ds_el_p[((ispec_el * p.a_ds_el_e1 + i) * p.a_ds_el_e2 + j) * p.a_ds_el_e3 + igll3_el] * (delta - n[i] * n[j]) * b_Tn;
    }}

    bdry_kl_p[iface * p.bdry_kl_e1 + igll2] += (kl_el - kl_ac) * p.dt;
}

#else // the launchers

#include <algorithm>

#include "kernels/metal/common.h"
#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

using gpu::NGLL3PAD;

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

    gpu::metal::launch("compute_rho_kl_el_kernel", nelmnts, NGLL3PAD, 0)(
        dt, b_displ, a_accel, conn, xrho, rho_kl);
}

void compute_hess_kl_el_gpu(
    Real dt,
    View<const int,2> conn,
    View<const Real,2> b_accel,
    View<const Real,2> a_accel,
    View<Real,2> hess_kl)
{
    const int nelmnts = static_cast<int>(hess_kl.extent(0));
    if (nelmnts <= 0) return;

    gpu::metal::launch("compute_hess_kl_el_kernel", nelmnts, NGLL3PAD, 0)(
        dt, conn, b_accel, a_accel, hess_kl);
}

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

    gpu::metal::launch("compute_noatt_kl_iso_el_kernel", nelmnts, NGLL3PAD, 0)(
        dt, b_eps, a_eps, xkappa, xmu, kappa_kl, mu_kl);
}

void compute_noatt_kl_aniso_el_gpu(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<Real,3> cij_kl)
{
    const int nelmnts = static_cast<int>(cij_kl.extent(0));
    if (nelmnts <= 0) return;

    gpu::metal::launch("compute_noatt_kl_aniso_el_kernel", nelmnts, NGLL3PAD, 0)(
        dt, b_eps, a_eps, cij_kl);
}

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

    gpu::metal::launch("compute_att_kl_iso_el_kernel", nelmnts, NGLL3PAD, 0)(
        dt, NSLS, b_eps, a_eps, xkappa, xmu, scale_kappa, scale_mu,
        scale_kappa_dqi, scale_mu_dqi, Dfac_k, Dfac_m, Dfac_k_dqi, Dfac_m_dqi,
        M_st, kappa_kl, mu_kl, Qk_kl, Qm_kl);
}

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

    gpu::metal::launch("compute_att_kl_aniso_el_kernel", nelmnts, NGLL3PAD, 0)(
        dt, NSLS, b_eps, a_eps, xcij, scale_kappa, scale_mu,
        scale_kappa_dqi, scale_mu_dqi, Dfac_k, Dfac_m, Dfac_k_dqi, Dfac_m_dqi,
        M_st, cij_kl, Qk_kl, Qm_kl);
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
{
    using namespace constants;
    int nfaces1 = static_cast<int>(faces1.extent(0));
    int nfaces2 = static_cast<int>(faces2.extent(0));
    int nfaces = std::max(nfaces1, nfaces2);
    if(nfaces <= 0) return;

    // nfaces * NGLLSF threads, one per face and surface GLL point
    int threads_per_block = 256;
    int num_blocks = (nfaces * NGLLSF + threads_per_block - 1) / threads_per_block;
    if (num_blocks <= 0) return;

    gpu::metal::launch("compute_bdry_kl_el_impl", num_blocks, threads_per_block, 0)(
        nfaces1, nfaces2, nfaces,
        faces1, faces2,
        gll_nodes1, gll_nodes2,
        norm, conn, xrho, xkappa, xmu, xcij,
        b_displ, a_accel, b_ds, a_ds,
        dt, offset, ENABLE_ANISO, bdry_kl
    );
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
{
    using namespace constants;
    int nfaces = static_cast<int>(faces_ac.extent(0));
    if(nfaces <= 0) return;

    // nfaces * NGLLSF threads, one per face and surface GLL point
    int threads_per_block = 256;
    int num_blocks = (nfaces * NGLLSF + threads_per_block - 1) / threads_per_block;
    if (num_blocks <= 0) return;

    gpu::metal::launch("compute_bdry_kl_coupling_impl", num_blocks, threads_per_block, 0)(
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

#endif // __METAL_VERSION__
