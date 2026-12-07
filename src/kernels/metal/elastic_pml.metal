// Metal counterpart of kernels/gpu/elastic_pml.cu (gpu-portability plan 4.10):
// the MSL kernel (xcrun metal, __METAL_VERSION__ defined) and the Metal launcher
// (C++ compiler, -x c++), line for line with the CUDA ones.
//
// As in elastic.metal, the constitutive model reaches the kernel through args():
// the body is a template, and each instantiated model has a thin [[kernel]]
// (host name compute_pml_internal_force_from_strain_el_kernel_<Model>). Only LinearElastic is
// instantiated, as in CUDA.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

#include "elastic_pml_n.h"   // the strain-side PML helpers, shared with elastic.metal

// Voigt(a,b) -> packed index: diagonal (a==b) -> a, off-diagonal -> 6-a-b
static constexpr int voigt(int a, int b) { return (a == b) ? a : (6 - a - b); }

/// Newmark: advance this element's PML memory tensor (Me = c0*Me + c1*rhs_prev
/// + c2*rhs) and add its contribution to the force
static inline void update_pml_M_and_force_dev(
    int ie, int q,
    thread const float (&rhs)[NDIM][NDIM],
    device float *rhs_prev0, uint rhs_prev0_e1, uint rhs_prev0_e2, uint rhs_prev0_e3,
    device float *Me0, uint Me0_e1, uint Me0_e2, uint Me0_e3,
    device const float *coef0, uint coef0_e1, uint coef0_e2, uint coef0_e3,
    thread float &tempx, thread float &tempy, thread float &tempz)
{
    device float *Me = &Me0[((ie * Me0_e1) * Me0_e2) * Me0_e3];
    device float *rhsp = &rhs_prev0[((ie * rhs_prev0_e1) * rhs_prev0_e2) * rhs_prev0_e3];
    device const float *coef = &coef0[((ie * coef0_e1) * coef0_e2) * coef0_e3];
#ifndef WSEM_USE_CURVSYS
    // Cartesian: time-coef indexed by tensor column; force is the row-sum of Me
    for(int ii = 0; ii < NDIM; ii ++) {
    for(int jj = 0; jj < NDIM; jj ++) {
        const float g_cur  = rhs[ii][jj];
        const float g_prev = rhsp[(ii * NDIM + jj) * NGLL3PAD + q];
        Me[(ii * NDIM + jj) * NGLL3PAD + q] = coef[jj * NGLL3PAD + q] * Me[(ii * NDIM + jj) * NGLL3PAD + q]
                      + coef[(1 * NDIM + jj) * NGLL3PAD + q] * g_prev
                      + coef[(2 * NDIM + jj) * NGLL3PAD + q] * g_cur;
        rhsp[(ii * NDIM + jj) * NGLL3PAD + q] = g_cur;
    }}
    for(int jj = 0; jj < NDIM; jj ++) {
        tempx += Me[jj * NGLL3PAD + q];
        tempy += Me[(1 * NDIM + jj) * NGLL3PAD + q];
        tempz += Me[(2 * NDIM + jj) * NGLL3PAD + q];
    }
#else
    // curvilinear: time-coef indexed by tensor row; force is the column-sum of Me
    for(int l = 0; l < NDIM; l ++) {
    for(int ii = 0; ii < NDIM; ii ++) {
        const float g_cur  = rhs[l][ii];
        const float g_prev = rhsp[(l * NDIM + ii) * NGLL3PAD + q];
        Me[(l * NDIM + ii) * NGLL3PAD + q] = coef[l * NGLL3PAD + q] * Me[(l * NDIM + ii) * NGLL3PAD + q]
                     + coef[(1 * NDIM + l) * NGLL3PAD + q] * g_prev
                     + coef[(2 * NDIM + l) * NGLL3PAD + q] * g_cur;
        rhsp[(l * NDIM + ii) * NGLL3PAD + q] = g_cur;
    }}
    for(int l = 0; l < NDIM; l ++) {
        tempx += Me[(l * NDIM) * NGLL3PAD + q];
        tempy += Me[(l * NDIM + 1) * NGLL3PAD + q];
        tempz += Me[(l * NDIM + 2) * NGLL3PAD + q];
    }
#endif
}

/// RK counterpart: dMe/dt = -beta*Me + rhs; the force picks up the current Me
static inline void update_M_rhs_and_force(
    int ie, int q,
    thread const float (&rhs)[NDIM][NDIM],
    device float *rhs_prev0, uint rhs_prev0_e1, uint rhs_prev0_e2, uint rhs_prev0_e3,
    device float *Me0, uint Me0_e1, uint Me0_e2, uint Me0_e3,
    device const float *coef0, uint coef0_e1, uint coef0_e2, uint coef0_e3,
    thread float &tempx, thread float &tempy, thread float &tempz
)
{
    device float *Me = &Me0[((ie * Me0_e1) * Me0_e2) * Me0_e3];
    device float *rhsp = &rhs_prev0[((ie * rhs_prev0_e1) * rhs_prev0_e2) * rhs_prev0_e3];
    device const float *coef = &coef0[((ie * coef0_e1) * coef0_e2) * coef0_e3];
#ifndef WSEM_USE_CURVSYS
    // rhsp(ii,jj,q) = - coef(jj,q)* Me(ii,jj,q) + rhs[ii][jj]
    for(int ii = 0; ii < NDIM; ii ++) {
    for(int jj = 0; jj < NDIM; jj ++) {
        rhsp[(ii * NDIM + jj) * NGLL3PAD + q] = - coef[jj * NGLL3PAD + q] * Me[(ii * NDIM + jj) * NGLL3PAD + q] + rhs[ii][jj];
    }}
    for(int jj = 0; jj < NDIM; jj ++) {
        tempx += Me[jj * NGLL3PAD + q];
        tempy += Me[(1 * NDIM + jj) * NGLL3PAD + q];
        tempz += Me[(2 * NDIM + jj) * NGLL3PAD + q];
    }
#else
    // rhsp(l,ii,q) = - coef(l,q)* Me(l,ii,q) + rhs[l][ii]
    for(int l = 0; l < NDIM; l ++) {
    for(int ii = 0; ii < NDIM; ii ++) {
        rhsp[(l * NDIM + ii) * NGLL3PAD + q] = - coef[l * NGLL3PAD + q] * Me[(l * NDIM + ii) * NGLL3PAD + q] + rhs[l][ii];
    }}
    for(int l = 0; l < NDIM; l ++) {
        tempx += Me[(l * NDIM) * NGLL3PAD + q];
        tempy += Me[(l * NDIM + 1) * NGLL3PAD + q];
        tempz += Me[(l * NDIM + 2) * NGLL3PAD + q];
    }
#endif
}

/**
 * @brief elastic PML internal force: the body of compute_pml_internal_force_from_strain_el_kernel<Model>,
 *        line for line. One threadgroup per element, thread q owns GLL point q.
 * shmem: NSLAB slabs of NGLL3PAD (Cartesian 9, curvilinear 6*NDIM), then sh_hpT.
 */
template <typename ConstitutiveModel>
static inline void pml_internal_force_from_strain_el(
    ConstitutiveModel model,
    device const float *strain, uint strain_e1, uint strain_e2,
    device float *pml_M, uint pml_M_e1, uint pml_M_e2, uint pml_M_e3,
    device const float *pml_time_coef, uint pml_time_coef_e1, uint pml_time_coef_e2, uint pml_time_coef_e3,
    device const float *Rsum, uint Rsum_e1, uint Rsum_e2,
    device const float *Rtrans, uint Rtrans_e1, uint Rtrans_e2,
    device float *pml_M_rhs, uint pml_M_rhs_e1, uint pml_M_rhs_e2, uint pml_M_rhs_e3,
    device const float *jacodet, uint jacodet_e1,
    device const float *jacomat, uint jacomat_e1, uint jacomat_e2, uint jacomat_e3,
    device const int *conn, uint conn_e1,
    device float *force, uint force_e1,
    int ispec_start,
    int offset, int offset_pml,
    const bool is_rk,
    constant float *wgll_elem,
    constant float *hprimeT,
    threadgroup float *shmem, uint threadIdx_x, uint blockIdx_x
)
{
#ifdef WSEM_USE_CURVSYS
    constexpr int NSLAB = 6*NDIM;
#else
    constexpr int NSLAB = NDIM*NDIM;
#endif
    threadgroup float *sh_hpT = shmem + NSLAB*NGLL3PAD;

    const int ispec = blockIdx_x + ispec_start;
    const int ispec_abs = ispec - offset_pml;
    const int ielem = ispec + offset;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    if (q < NGLL2) sh_hpT[q] = hprimeT[q];

    // step 1: stress at this GLL point (per-thread registers)
    float sigma[6] = {0, 0, 0, 0, 0, 0};
    // padding threads clamp onto a real point: no law evaluation for them
    if (q < NGLLEM) {
        model.compute_stress(
            ispec, igll3,
            strain[(ispec * strain_e1) * strain_e2 + igll3], strain[(ispec * strain_e1 + 1) * strain_e2 + igll3], strain[(ispec * strain_e1 + 2) * strain_e2 + igll3],
            strain[(ispec * strain_e1 + 3) * strain_e2 + igll3], strain[(ispec * strain_e1 + 4) * strain_e2 + igll3], strain[(ispec * strain_e1 + 5) * strain_e2 + igll3],
            sigma[0], sigma[1], sigma[2], sigma[3], sigma[4], sigma[5]
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);   // publish sh_hpT

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;
    const float weight = wgll_elem[igll3] * jacodet[ielem * jacodet_e1 + q];

    // step 2: differentiate the weighted stress and contract Rtrans/Rsum into
    // Mrhs (RHS of the memory-tensor update) and fpml (volume force)
    float Mrhs[NDIM][NDIM];
    float fpml[NDIM];

    // this element's jacomat slab
    device const float *jm = &jacomat[((ielem * jacomat_e1) * jacomat_e2) * jacomat_e3];

#ifndef WSEM_USE_CURVSYS
    // Cartesian: differentiate sigma_ab*weight*jacomat(ic,b) into grad[a][b], then
    // contract the NDIM-component Rtrans/Rsum
    threadgroup float *sh_u = shmem;
    device const float *Rt = &Rtrans[(ispec_abs * Rtrans_e1) * Rtrans_e2];
    device const float *Rs = &Rsum[(ispec_abs * Rsum_e1) * Rsum_e2];
    for(int a = 0; a < NDIM; a ++)
    for(int b = 0; b < NDIM; b ++) Mrhs[a][b] = 0.0f;

    for(int ic = 0; ic < NDIM; ic ++) {
        if (q < NGLLEM) {
            for(int a = 0; a < NDIM; a ++)
            for(int b = 0; b < NDIM; b ++) {
                sh_u[(a * NDIM + b) * NGLL3PAD + q] = sigma[voigt(a,b)] * weight * jm[(ic * NDIM + b) * NGLL3PAD + q]; // NGLL3PAD-strided
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for(int a = 0; a < NDIM; a ++) {
            compute_dudxi_single(
                &sh_u[(a * NDIM) * NGLL3PAD], &sh_u[(a * NDIM + 1) * NGLL3PAD], &sh_u[(a * NDIM + 2) * NGLL3PAD],
                sh_hpT, i, j, k, ic,
                fpml[0], fpml[1], fpml[2]
            );
            Mrhs[a][0] += fpml[0];
            Mrhs[a][1] += fpml[1];
            Mrhs[a][2] += fpml[2];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    fpml[0] = fpml[1] = fpml[2] = 0.0f;
    for(int a = 0; a < NDIM; a ++) {
        float rs = Rs[a * NGLL3PAD + igll3];
        fpml[0] -= Mrhs[0][a] * rs;
        fpml[1] -= Mrhs[1][a] * rs;
        fpml[2] -= Mrhs[2][a] * rs;
    }
    if (q < NGLLEM) {
        for(int a = 0; a < NDIM; a ++)
        for(int b = 0; b < NDIM; b ++)
            Mrhs[a][b] = -Mrhs[a][b] * Rt[b * NGLL3PAD + igll3];
    }
#else
    // curvilinear (V2): differentiate the 6 unique Voigt stresses once into
    // d[I][c] = d(sigma_I)/dx_c (summed over ic), then contract the full
    // 27-component Rtrans / 9-component Rsum once
    //   Mrhs[l][a] = -sum_bc d[voigt(a,b)][c] Rtrans(l,b,c)
    //   fpml[a]    = -sum_bc d[voigt(a,b)][c] Rsum(b,c)
    threadgroup float *sh_op = shmem;
    float d[6][NDIM];
    for(int I = 0; I < 6; I ++)
    for(int c = 0; c < NDIM; c ++) d[I][c] = 0.0f;

    for(int ic = 0; ic < NDIM; ic ++) {
        if (q < NGLLEM) {
            for(int I = 0; I < 6; I ++) {
            for(int c = 0; c < NDIM; c ++) {
                sh_op[(I*NDIM+c) * NGLL3PAD + q] = sigma[I] * weight * jm[(ic * NDIM + c) * NGLL3PAD + q];
            }}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for(int I = 0; I < 6; I ++) {
        for(int c = 0; c < NDIM; c ++) {
            float dv;
            compute_dchidxi_single(&sh_op[(I*NDIM+c) * NGLL3PAD], sh_hpT, i, j, k, ic, dv);
            d[I][c] += dv;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for(int a = 0; a < NDIM; a ++) {
        Mrhs[0][a] = Mrhs[1][a] = Mrhs[2][a] = 0.0f;
        fpml[a] = 0.0f;
    }
    // element-local slabs of Rtrans and Rsum
    device const float *Rt = &Rtrans[(ispec_abs * Rtrans_e1) * Rtrans_e2];
    device const float *Rs3 = &Rsum[(ispec_abs * Rsum_e1) * Rsum_e2];
    for(int b = 0; b < NDIM; b ++) {
    for(int c = 0; c < NDIM; c ++) {
        const float R0 = Rt[(b * NDIM + c) * NGLL3PAD + igll3];
        const float R1 = Rt[((1 * NDIM + b) * NDIM + c) * NGLL3PAD + igll3];
        const float R2 = Rt[((2 * NDIM + b) * NDIM + c) * NGLL3PAD + igll3];
        const float rs = Rs3[(b * NDIM + c) * NGLL3PAD + igll3];
        for(int a = 0; a < NDIM; a ++) {
            const float dv = d[voigt(a, b)][c];
            Mrhs[0][a] -= dv * R0;
            Mrhs[1][a] -= dv * R1;
            Mrhs[2][a] -= dv * R2;
            fpml[a]    -= dv * rs;
        }
    }}
#endif

    // step 3 (common): advance the PML memory tensor and scatter the volume force
    if (q < NGLLEM) {
        // pml_M_rhs: the persistent previous-RHS buffer under Newmark, the rk
        // residual slot under RK
        if(!is_rk) {
            update_pml_M_and_force_dev(
                ispec_abs, q,
                Mrhs, pml_M_rhs, pml_M_rhs_e1, pml_M_rhs_e2, pml_M_rhs_e3, pml_M, pml_M_e1, pml_M_e2, pml_M_e3, pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3,
                fpml[0], fpml[1], fpml[2]
            );
        }
        else {
            update_M_rhs_and_force(
                ispec_abs, q,
                Mrhs, pml_M_rhs, pml_M_rhs_e1, pml_M_rhs_e2, pml_M_rhs_e3, pml_M, pml_M_e1, pml_M_e2, pml_M_e3, pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3,
                fpml[0], fpml[1], fpml[2]
            );
        }

        const int inode = conn[ispec * conn_e1 + igll3];
        bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);
        if(is_on_edge) {
            atomic_add(&force[inode * force_e1], fpml[0]);
            atomic_add(&force[inode * force_e1 + 1], fpml[1]);
            atomic_add(&force[inode * force_e1 + 2], fpml[2]);
        } else {
            force[inode * force_e1] += fpml[0];
            force[inode * force_e1 + 1] += fpml[1];
            force[inode * force_e1 + 2] += fpml[2];
        }
    }
}

/// params of compute_pml_internal_force_from_strain_el_kernel<LinearElastic>, in launcher order: the
/// model (mu(2), kappa(2), c21(3) extents, anisotropy), strain(3), pml_M(4),
/// pml_time_coef(4), Rsum(3), Rtrans(3), pml_M_rhs(4), jacodet(2), jacomat(4),
/// conn(2), force(2) extents, ispec_start, offset, offset_pml, is_rk
struct pml_internal_force_from_strain_el_LinearElastic_params {
    uint mu_e0, mu_e1;
    uint kappa_e0, kappa_e1;
    uint c21_e0, c21_e1, c21_e2;
    int anisotropy;
    uint strain_e0, strain_e1, strain_e2;
    uint pml_M_e0, pml_M_e1, pml_M_e2, pml_M_e3;
    uint pml_time_coef_e0, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3;
    uint Rsum_e0, Rsum_e1, Rsum_e2;
    uint Rtrans_e0, Rtrans_e1, Rtrans_e2;
    uint pml_M_rhs_e0, pml_M_rhs_e1, pml_M_rhs_e2, pml_M_rhs_e3;
    uint jacodet_e0, jacodet_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint force_e0, force_e1;
    int ispec_start;
    int offset, offset_pml;
    int is_rk;
};

/// compute_pml_internal_force_from_strain_el_kernel<LinearElastic>
[[max_total_threads_per_threadgroup(128)]] [[host_name("compute_pml_internal_force_from_strain_el_kernel_LinearElastic")]] [[kernel]]
void compute_pml_internal_force_from_strain_el_kernel_LinearElastic(
    device const float *mu_p            [[buffer(0)]],
    device const float *kappa_p         [[buffer(1)]],
    device const float *c21_p           [[buffer(2)]],
    device const float *strain_p        [[buffer(3)]],
    device float       *pml_M_p         [[buffer(4)]],
    device const float *pml_time_coef_p [[buffer(5)]],
    device const float *Rsum_p          [[buffer(6)]],
    device const float *Rtrans_p        [[buffer(7)]],
    device float       *pml_M_rhs_p     [[buffer(8)]],
    device const float *jacodet_p       [[buffer(9)]],
    device const float *jacomat_p       [[buffer(10)]],
    device const int   *conn_p          [[buffer(11)]],
    device float       *force_p         [[buffer(12)]],
    constant float     *wgll_elem       [[buffer(13)]],
    constant float     *hprimeT         [[buffer(14)]],
    constant pml_internal_force_from_strain_el_LinearElastic_params &p [[buffer(15)]],
    threadgroup float  *shmem           [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    static_assert(NGLL3PAD == 128, "max_total_threads_per_threadgroup above");
    const LinearElastic model{
        mu_p, p.mu_e1,
        kappa_p, p.kappa_e1,
        c21_p, p.c21_e1, p.c21_e2,
        p.anisotropy != 0};
    pml_internal_force_from_strain_el(model,
        strain_p, p.strain_e1, p.strain_e2,
        pml_M_p, p.pml_M_e1, p.pml_M_e2, p.pml_M_e3,
        pml_time_coef_p, p.pml_time_coef_e1, p.pml_time_coef_e2, p.pml_time_coef_e3,
        Rsum_p, p.Rsum_e1, p.Rsum_e2,
        Rtrans_p, p.Rtrans_e1, p.Rtrans_e2,
        pml_M_rhs_p, p.pml_M_rhs_e1, p.pml_M_rhs_e2, p.pml_M_rhs_e3,
        jacodet_p, p.jacodet_e1,
        jacomat_p, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3,
        conn_p, p.conn_e1,
        force_p, p.force_e1,
        p.ispec_start, p.offset, p.offset_pml, p.is_rk != 0,
        wgll_elem, hprimeT, shmem, threadIdx_x, blockIdx_x);
}

/**
 * @brief merged compute_pml_strain_el_kernel + compute_pml_internal_force_from_strain_el_kernel<Model>:
 *        the body of gpu/elastic_pml.cu's compute_pml_internal_force_el_kernel, line
 *        for line. The strain stage advances (Newmark) or differentiates (RK) N and
 *        writes the stretched strain; the force stage takes the stress from it in
 *        registers. jacomat and the weight are loaded once, before the first barrier.
 * shmem: NSLAB slabs of NGLL3PAD (the first NDIM hold the displacement during the
 *        strain stage), then sh_hp and sh_hpT.
 */
template <typename ConstitutiveModel>
static inline void pml_internal_force_el(
    ConstitutiveModel model,
    device const float *displ, uint displ_e1,
    device const float *jacodet, uint jacodet_e1,
    device const float *jacomat, uint jacomat_e1, uint jacomat_e2, uint jacomat_e3,
    device const int *conn, uint conn_e1,
    device const float *pml_time_coef, uint pml_time_coef_e1, uint pml_time_coef_e2, uint pml_time_coef_e3,
    device const float *Rsum, uint Rsum_e1, uint Rsum_e2,
    device const float *Rtrans, uint Rtrans_e1, uint Rtrans_e2,
    device float *strain, uint strain_e1, uint strain_e2,
    device float *pml_grad, uint pml_grad_e1, uint pml_grad_e2, uint pml_grad_e3,
    device float *pml_N, uint pml_N_e1, uint pml_N_e2, uint pml_N_e3,
    device float *pml_N_rhs, uint pml_N_rhs_e1, uint pml_N_rhs_e2, uint pml_N_rhs_e3,
    device float *pml_M, uint pml_M_e1, uint pml_M_e2, uint pml_M_e3,
    device float *pml_M_rhs, uint pml_M_rhs_e1, uint pml_M_rhs_e2, uint pml_M_rhs_e3,
    device float *force, uint force_e1,
    int ispec_start, int offset, int offset_pml,
    const bool is_rk,
    constant float *hprime,
    constant float *hprimeT,
    constant float *wgll_elem,
    threadgroup float *shmem, uint threadIdx_x, uint blockIdx_x)
{
#ifdef WSEM_USE_CURVSYS
    constexpr int NSLAB = 6*NDIM;
#else
    constexpr int NSLAB = NDIM*NDIM;
#endif
    threadgroup float *sh_hp  = shmem + NSLAB*NGLL3PAD;
    threadgroup float *sh_hpT = sh_hp + NGLL2;
    threadgroup float *sh_d = shmem;          // strain stage: displacement [NDIM][NGLL3PAD]

    const int ispec = blockIdx_x + ispec_start;
    const int ispec_abs = ispec - offset_pml;
    const int ielem = ispec + offset;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn[ispec * conn_e1 + igll3];

    // per-point geometry, loaded before the barrier and kept in registers
    float J[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a)
    for(int n = 0; n < NDIM; ++n) J[a][n] = jacomat[((ielem * jacomat_e1 + a) * jacomat_e2 + n) * jacomat_e3 + igll3];
    const float weight = wgll_elem[igll3] * jacodet[ielem * jacodet_e1 + q];

    // ---- strain stage (compute_pml_strain_el_kernel; no weak-discontinuity gather)
    if (q < NGLLEM) { for (int d = 0; d < NDIM; ++d) sh_d[d * NGLL3PAD + q] = displ[inode * displ_e1 + d]; }
    else            { for (int d = 0; d < NDIM; ++d) sh_d[d * NGLL3PAD + q] = 0; }
    if (q < NGLL2) { sh_hp[q] = hprime[q]; sh_hpT[q] = hprimeT[q]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    float dudxi[3][3];
    compute_dudxi(&sh_d[0], &sh_d[1 * NGLL3PAD], &sh_d[2 * NGLL3PAD], sh_hp, i, j, k, dudxi);

    float grad0[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a)
    for(int n = 0; n < NDIM; ++n)
        grad0[a][n] = dudxi[a][0] * J[0][n] + dudxi[a][1] * J[1][n] + dudxi[a][2] * J[2][n];

    // padding threads clamp onto igll3 = NGLLEM-1: they must not touch the memory variables
    if (q < NGLLEM) {
        if (!is_rk) {
            update_pml_N_dev(ispec_abs, q, pml_grad, pml_grad_e1, pml_grad_e2, pml_grad_e3, grad0,
                             pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3,
                             pml_N, pml_N_e1, pml_N_e2, pml_N_e3);
        }
        else {
            compute_N_rhs(ispec_abs, q, grad0, pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3,
                          pml_N, pml_N_e1, pml_N_e2, pml_N_e3, pml_N_rhs, pml_N_rhs_e1, pml_N_rhs_e2, pml_N_rhs_e3);
        }
        compute_pml_grad_dev(ispec_abs, q, pml_N, pml_N_e1, pml_N_e2, pml_N_e3,
                             &Rsum[(ispec_abs * Rsum_e1) * Rsum_e2], &Rtrans[(ispec_abs * Rtrans_e1) * Rtrans_e2],
                             grad0);
    }

    const float onehalf = 0.5f;   // `half` is a type in MSL
    const float exx = grad0[0][0];
    const float eyy = grad0[1][1];
    const float ezz = grad0[2][2];
    const float eyz = onehalf * (grad0[1][2] + grad0[2][1]);
    const float exz = onehalf * (grad0[0][2] + grad0[2][0]);
    const float exy = onehalf * (grad0[0][1] + grad0[1][0]);
    if (q < NGLLEM) {
        device float *st = &strain[(ispec * strain_e1) * strain_e2];
        st[q] = exx;
        st[1 * NGLL3PAD + q] = eyy;
        st[2 * NGLL3PAD + q] = ezz;
        st[3 * NGLL3PAD + q] = eyz;
        st[4 * NGLL3PAD + q] = exz;
        st[5 * NGLL3PAD + q] = exy;
    }

    // ---- force stage (compute_pml_internal_force_from_strain_el_kernel), stress from the strain in registers
    float sigma[6] = {0, 0, 0, 0, 0, 0};
    if (q < NGLLEM) {
        model.compute_stress(ispec, igll3, exx, eyy, ezz, eyz, exz, exy,
                             sigma[0], sigma[1], sigma[2], sigma[3], sigma[4], sigma[5]);
    }

    // every thread must be done reading sh_d before the slabs are overwritten
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float Mrhs[NDIM][NDIM];
    float fpml[NDIM];
#ifndef WSEM_USE_CURVSYS
    threadgroup float *sh_u = shmem;
    device const float *Rt = &Rtrans[(ispec_abs * Rtrans_e1) * Rtrans_e2];
    device const float *Rs = &Rsum[(ispec_abs * Rsum_e1) * Rsum_e2];
    for(int a = 0; a < NDIM; a ++)
    for(int b = 0; b < NDIM; b ++) Mrhs[a][b] = 0.0f;

    for(int ic = 0; ic < NDIM; ic ++) {
        if (q < NGLLEM) {
            for(int a = 0; a < NDIM; a ++)
            for(int b = 0; b < NDIM; b ++) {
                sh_u[(a * NDIM + b) * NGLL3PAD + q] = sigma[voigt(a,b)] * weight * J[ic][b];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for(int a = 0; a < NDIM; a ++) {
            compute_dudxi_single(
                &sh_u[(a * NDIM) * NGLL3PAD], &sh_u[(a * NDIM + 1) * NGLL3PAD], &sh_u[(a * NDIM + 2) * NGLL3PAD],
                sh_hpT, i, j, k, ic,
                fpml[0], fpml[1], fpml[2]
            );
            Mrhs[a][0] += fpml[0];
            Mrhs[a][1] += fpml[1];
            Mrhs[a][2] += fpml[2];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    fpml[0] = fpml[1] = fpml[2] = 0.0f;
    for(int a = 0; a < NDIM; a ++) {
        float rs = Rs[a * NGLL3PAD + igll3];
        fpml[0] -= Mrhs[0][a] * rs;
        fpml[1] -= Mrhs[1][a] * rs;
        fpml[2] -= Mrhs[2][a] * rs;
    }
    if (q < NGLLEM) {
        for(int a = 0; a < NDIM; a ++)
        for(int b = 0; b < NDIM; b ++)
            Mrhs[a][b] = -Mrhs[a][b] * Rt[b * NGLL3PAD + igll3];
    }
#else
    // curvilinear: the 6 unique Voigt stresses differentiated once, see pml_internal_force_from_strain_el
    threadgroup float *sh_op = shmem;
    float d[6][NDIM];
    for(int I = 0; I < 6; I ++)
    for(int c = 0; c < NDIM; c ++) d[I][c] = 0.0f;

    for(int ic = 0; ic < NDIM; ic ++) {
        if (q < NGLLEM) {
            for(int I = 0; I < 6; I ++) {
            for(int c = 0; c < NDIM; c ++) {
                sh_op[(I*NDIM+c) * NGLL3PAD + q] = sigma[I] * weight * J[ic][c];
            }}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for(int I = 0; I < 6; I ++) {
        for(int c = 0; c < NDIM; c ++) {
            float dv;
            compute_dchidxi_single(&sh_op[(I*NDIM+c) * NGLL3PAD], sh_hpT, i, j, k, ic, dv);
            d[I][c] += dv;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for(int a = 0; a < NDIM; a ++) {
        Mrhs[0][a] = Mrhs[1][a] = Mrhs[2][a] = 0.0f;
        fpml[a] = 0.0f;
    }
    device const float *Rt = &Rtrans[(ispec_abs * Rtrans_e1) * Rtrans_e2];
    device const float *Rs3 = &Rsum[(ispec_abs * Rsum_e1) * Rsum_e2];
    for(int b = 0; b < NDIM; b ++) {
    for(int c = 0; c < NDIM; c ++) {
        const float R0 = Rt[(b * NDIM + c) * NGLL3PAD + igll3];
        const float R1 = Rt[((1 * NDIM + b) * NDIM + c) * NGLL3PAD + igll3];
        const float R2 = Rt[((2 * NDIM + b) * NDIM + c) * NGLL3PAD + igll3];
        const float rs = Rs3[(b * NDIM + c) * NGLL3PAD + igll3];
        for(int a = 0; a < NDIM; a ++) {
            const float dv = d[voigt(a, b)][c];
            Mrhs[0][a] -= dv * R0;
            Mrhs[1][a] -= dv * R1;
            Mrhs[2][a] -= dv * R2;
            fpml[a]    -= dv * rs;
        }
    }}
#endif

    // advance the stress-side memory tensor and scatter the volume force
    if (q < NGLLEM) {
        if(!is_rk) {
            update_pml_M_and_force_dev(
                ispec_abs, q,
                Mrhs, pml_M_rhs, pml_M_rhs_e1, pml_M_rhs_e2, pml_M_rhs_e3, pml_M, pml_M_e1, pml_M_e2, pml_M_e3, pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3,
                fpml[0], fpml[1], fpml[2]
            );
        }
        else {
            update_M_rhs_and_force(
                ispec_abs, q,
                Mrhs, pml_M_rhs, pml_M_rhs_e1, pml_M_rhs_e2, pml_M_rhs_e3, pml_M, pml_M_e1, pml_M_e2, pml_M_e3, pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3,
                fpml[0], fpml[1], fpml[2]
            );
        }

        bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);
        if(is_on_edge) {
            atomic_add(&force[inode * force_e1], fpml[0]);
            atomic_add(&force[inode * force_e1 + 1], fpml[1]);
            atomic_add(&force[inode * force_e1 + 2], fpml[2]);
        } else {
            force[inode * force_e1] += fpml[0];
            force[inode * force_e1 + 1] += fpml[1];
            force[inode * force_e1 + 2] += fpml[2];
        }
    }
}

/// params of compute_pml_internal_force_el_kernel<LinearElastic>, in launcher order:
/// the model (mu(2), kappa(2), c21(3) extents, anisotropy), displ(2), jacodet(2),
/// jacomat(4), conn(2), pml_time_coef(4), Rsum(3), Rtrans(3), strain(3),
/// pml_grad(4), pml_N(4), pml_N_rhs(4), pml_M(4), pml_M_rhs(4), force(2) extents,
/// ispec_start, offset, offset_pml, is_rk
struct pml_internal_force_el_LinearElastic_params {
    uint mu_e0, mu_e1;
    uint kappa_e0, kappa_e1;
    uint c21_e0, c21_e1, c21_e2;
    int anisotropy;
    uint displ_e0, displ_e1;
    uint jacodet_e0, jacodet_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint pml_time_coef_e0, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3;
    uint Rsum_e0, Rsum_e1, Rsum_e2;
    uint Rtrans_e0, Rtrans_e1, Rtrans_e2;
    uint strain_e0, strain_e1, strain_e2;
    uint pml_grad_e0, pml_grad_e1, pml_grad_e2, pml_grad_e3;
    uint pml_N_e0, pml_N_e1, pml_N_e2, pml_N_e3;
    uint pml_N_rhs_e0, pml_N_rhs_e1, pml_N_rhs_e2, pml_N_rhs_e3;
    uint pml_M_e0, pml_M_e1, pml_M_e2, pml_M_e3;
    uint pml_M_rhs_e0, pml_M_rhs_e1, pml_M_rhs_e2, pml_M_rhs_e3;
    uint force_e0, force_e1;
    int ispec_start, offset, offset_pml;
    int is_rk;
};

/// compute_pml_internal_force_el_kernel<LinearElastic>
[[max_total_threads_per_threadgroup(128)]] [[host_name("compute_pml_internal_force_el_kernel_LinearElastic")]] [[kernel]]
void compute_pml_internal_force_el_kernel_LinearElastic(
    device const float *mu_p            [[buffer(0)]],
    device const float *kappa_p         [[buffer(1)]],
    device const float *c21_p           [[buffer(2)]],
    device const float *displ_p         [[buffer(3)]],
    device const float *jacodet_p       [[buffer(4)]],
    device const float *jacomat_p       [[buffer(5)]],
    device const int   *conn_p          [[buffer(6)]],
    device const float *pml_time_coef_p [[buffer(7)]],
    device const float *Rsum_p          [[buffer(8)]],
    device const float *Rtrans_p        [[buffer(9)]],
    device float       *strain_p        [[buffer(10)]],
    device float       *pml_grad_p      [[buffer(11)]],
    device float       *pml_N_p         [[buffer(12)]],
    device float       *pml_N_rhs_p     [[buffer(13)]],
    device float       *pml_M_p         [[buffer(14)]],
    device float       *pml_M_rhs_p     [[buffer(15)]],
    device float       *force_p         [[buffer(16)]],
    constant float     *hprime          [[buffer(17)]],
    constant float     *hprimeT         [[buffer(18)]],
    constant float     *wgll_elem       [[buffer(19)]],
    constant pml_internal_force_el_LinearElastic_params &p [[buffer(20)]],
    threadgroup float  *shmem           [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    static_assert(NGLL3PAD == 128, "max_total_threads_per_threadgroup above");
    const LinearElastic model{
        mu_p, p.mu_e1,
        kappa_p, p.kappa_e1,
        c21_p, p.c21_e1, p.c21_e2,
        p.anisotropy != 0};
    pml_internal_force_el(model,
        displ_p, p.displ_e1,
        jacodet_p, p.jacodet_e1,
        jacomat_p, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3,
        conn_p, p.conn_e1,
        pml_time_coef_p, p.pml_time_coef_e1, p.pml_time_coef_e2, p.pml_time_coef_e3,
        Rsum_p, p.Rsum_e1, p.Rsum_e2,
        Rtrans_p, p.Rtrans_e1, p.Rtrans_e2,
        strain_p, p.strain_e1, p.strain_e2,
        pml_grad_p, p.pml_grad_e1, p.pml_grad_e2, p.pml_grad_e3,
        pml_N_p, p.pml_N_e1, p.pml_N_e2, p.pml_N_e3,
        pml_N_rhs_p, p.pml_N_rhs_e1, p.pml_N_rhs_e2, p.pml_N_rhs_e3,
        pml_M_p, p.pml_M_e1, p.pml_M_e2, p.pml_M_e3,
        pml_M_rhs_p, p.pml_M_rhs_e1, p.pml_M_rhs_e2, p.pml_M_rhs_e3,
        force_p, p.force_e1,
        p.ispec_start, p.offset, p.offset_pml, p.is_rk != 0,
        hprime, hprimeT, wgll_elem, shmem, threadIdx_x, blockIdx_x);
}

#else // the launchers

#include "kernels/metal/common.h"
#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"

namespace WaveSem3D
{
namespace kernels
{

constexpr int NDIM = constants::NDIM;
using constants::NGLL;
using constants::NGLLEM;
using gpu::NGLL3PAD;

/** @brief elastic PML internal force (see gpu/elastic_pml.cu) */
template<typename ConstitutiveModel>
void compute_pml_internal_force_from_strain_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<Real,4> pml_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk
)
{
    static_assert(NDIM == 3, "compute_pml_internal_force_from_strain_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    // shared = operand buffer + sh_hpT (Cartesian: NDIM*NDIM slabs; curvilinear:
    // 6*NDIM slabs, ~9.1 KiB), under the 32 KiB of threadgroup memory
#ifndef WSEM_USE_CURVSYS
    size_t shmem_bytes = sizeof(Real) * (NDIM*NDIM*NGLL3PAD + NGLL*NGLL);
#else
    size_t shmem_bytes = sizeof(Real) * (6*NDIM*NGLL3PAD + NGLL*NGLL);
#endif
    gpu::metal::launch(gpu::metal::kernel_name<ConstitutiveModel>("compute_pml_internal_force_from_strain_el_kernel"), nspec_used, NGLL3PAD, shmem_bytes)(
        model, strain, pml_M, pml_time_coef,
        Rsum, Rtrans, pml_M_rhs, jacodet, jacomat,
        conn, force, ispec_start, offset, offset_pml, is_rk,
        libgll::d_wgll_elem.data_handle(),
        libgll::d_hprimeT.data_handle()
    );
}

// Only LinearElastic, as in gpu/elastic_pml.cu: the PML runs the elastic law
// even under attenuation (see solver/elastic/compute_forces.cpp)
template void compute_pml_internal_force_from_strain_el_gpu<LinearElastic>(
    const LinearElastic& model,
    View<const Real,3> strain,
    View<Real,4> pml_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml, const bool is_rk);

/** @brief strain and internal force of the PML elements in one kernel (see gpu/elastic_pml.cu) */
template<typename ConstitutiveModel>
void compute_pml_internal_force_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> strain,
    View<Real,4> pml_grad,
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    View<Real,4> pml_M,
    View<Real,4> pml_M_rhs,
    View<Real,2> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk
)
{
    static_assert(NDIM == 3, "compute_pml_internal_force_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    // operand slabs + sh_hp + sh_hpT (curvilinear ~9.4 KiB), under the 32 KiB of
    // threadgroup memory
#ifndef WSEM_USE_CURVSYS
    const size_t shmem_bytes = sizeof(Real) * (NDIM*NDIM*NGLL3PAD + 2*NGLL*NGLL);
#else
    const size_t shmem_bytes = sizeof(Real) * (6*NDIM*NGLL3PAD + 2*NGLL*NGLL);
#endif
    gpu::metal::launch(gpu::metal::kernel_name<ConstitutiveModel>("compute_pml_internal_force_el_kernel"), nspec_used, NGLL3PAD, shmem_bytes)(
        model, displ, jacodet, jacomat, conn,
        pml_time_coef, Rsum, Rtrans,
        strain, pml_grad, pml_N, pml_N_rhs, pml_M, pml_M_rhs, force,
        ispec_start, offset, offset_pml, is_rk,
        libgll::d_hprime.data_handle(),
        libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle()
    );
}

// LinearElastic only, as compute_pml_internal_force_from_strain_el_gpu
template void compute_pml_internal_force_el_gpu<LinearElastic>(
    const LinearElastic& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> strain,
    View<Real,4> pml_grad,
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    View<Real,4> pml_M,
    View<Real,4> pml_M_rhs,
    View<Real,2> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk);

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
