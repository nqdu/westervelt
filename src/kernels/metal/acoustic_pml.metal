// Metal counterpart of kernels/gpu/acoustic_pml.cu (gpu-portability plan 4.10):
// the MSL kernel (xcrun metal, __METAL_VERSION__ defined) and the Metal
// launcher (C++ compiler, -x c++), line for line with the CUDA ones.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// Newmark update of the PML memory variable M and its force contribution;
/// rhs holds the previous step's RHS (read g_prev, then overwrite with g_cur)
static inline void update_pml_M_and_force(
    int ispec_abs, int q,
    thread const float *m_cur,
    device float *rhs, uint rhs_e1, uint rhs_e2,
    device float *Me, uint Me_e1, uint Me_e2,
    device const float *coef, uint coef_e1, uint coef_e2, uint coef_e3,
    thread float &temp)
{
    for(int i = 0; i < NDIM; i ++) {
        float g_cur = m_cur[i];
        float g_prev = rhs[(ispec_abs * rhs_e1 + i) * rhs_e2 + q];
        Me[(ispec_abs * Me_e1 + i) * Me_e2 + q] = coef[((ispec_abs * coef_e1) * coef_e2 + i) * coef_e3 + q] * Me[(ispec_abs * Me_e1 + i) * Me_e2 + q] +
                            coef[((ispec_abs * coef_e1 + 1) * coef_e2 + i) * coef_e3 + q] * g_prev +
                            coef[((ispec_abs * coef_e1 + 2) * coef_e2 + i) * coef_e3 + q] * g_cur;
        rhs[(ispec_abs * rhs_e1 + i) * rhs_e2 + q] = g_cur;
    }
    temp += Me[(ispec_abs * Me_e1) * Me_e2 + q] + Me[(ispec_abs * Me_e1 + 1) * Me_e2 + q] + Me[(ispec_abs * Me_e1 + 2) * Me_e2 + q];
}

/// RK counterpart: dM_i/dt = -beta_i M_i + m_cur; the force picks up the current M
static inline void update_M_rhs_and_force(
    int ispec_abs, int q,
    thread const float *m_cur,
    device float *rhs, uint rhs_e1, uint rhs_e2,
    device float *Me, uint Me_e1, uint Me_e2,
    device const float *coef, uint coef_e1, uint coef_e2, uint coef_e3,
    thread float &temp)
{
    for(int i = 0; i < NDIM; i ++) {
        rhs[(ispec_abs * rhs_e1 + i) * rhs_e2 + q] = -coef[((ispec_abs * coef_e1) * coef_e2 + i) * coef_e3 + q] * Me[(ispec_abs * Me_e1 + i) * Me_e2 + q] + m_cur[i];
    }
    temp += Me[(ispec_abs * Me_e1) * Me_e2 + q] + Me[(ispec_abs * Me_e1 + 1) * Me_e2 + q] + Me[(ispec_abs * Me_e1 + 2) * Me_e2 + q];
}

/// params in launcher order (compute_pml_force_ac_gpu): pml_time_coef(4),
/// Rsum(3), Rtrans(3), jacodet(2), jacomat(4), conn(2), displ(3) extents,
/// wgll3d and hprimeT are buffers only, pml_M(3), pml_M_rhs(3), force(1)
/// extents, ispec_start, offset, offset_pml, is_rk
struct pml_force_ac_params {
    uint pml_time_coef_e0, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3;
    uint Rsum_e0, Rsum_e1, Rsum_e2;
    uint Rtrans_e0, Rtrans_e1, Rtrans_e2;
    uint jacodet_e0, jacodet_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint displ_e0, displ_e1, displ_e2;
    uint pml_M_e0, pml_M_e1, pml_M_e2;
    uint pml_M_rhs_e0, pml_M_rhs_e1, pml_M_rhs_e2;
    uint force_e0;
    int ispec_start, offset, offset_pml;
    int is_rk;
};

/**
 * @brief one threadgroup per element: acoustic PML force, advancing the M
 *        memory variable en route (CPML.pdf 3.20/3.22)
 * shmem: sh_force[NDIM][NGLL3PAD] then sh_hpT[NGLL][NGLL].
 */
[[max_total_threads_per_threadgroup(128)]] [[kernel]]
void compute_pml_force_ac_gpu_kernel(
    device const float *pml_time_coef_p [[buffer(0)]],
    device const float *Rsum_p          [[buffer(1)]],
    device const float *Rtrans_p        [[buffer(2)]],
    device const float *jacodet_p       [[buffer(3)]],
    device const float *jacomat_p       [[buffer(4)]],
    device const int   *conn_p          [[buffer(5)]],
    device const float *displ_p         [[buffer(6)]],
    constant float     *wgll3d          [[buffer(7)]],
    constant float     *hprimeT         [[buffer(8)]],
    device float       *pml_M_p         [[buffer(9)]],
    device float       *pml_M_rhs_p     [[buffer(10)]],
    device float       *force_p         [[buffer(11)]],
    constant pml_force_ac_params &p     [[buffer(12)]],
    threadgroup float  *shmem           [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    static_assert(NGLL3PAD == 128, "max_total_threads_per_threadgroup above");
    device const float *pml_time_coef = pml_time_coef_p;
    const uint pml_time_coef_e1 = p.pml_time_coef_e1, pml_time_coef_e2 = p.pml_time_coef_e2, pml_time_coef_e3 = p.pml_time_coef_e3;
    device const float *Rsum = Rsum_p;
    const uint Rsum_e1 = p.Rsum_e1, Rsum_e2 = p.Rsum_e2;
    device const float *Rtrans = Rtrans_p;
    const uint Rtrans_e1 = p.Rtrans_e1, Rtrans_e2 = p.Rtrans_e2;
    device const float *jacodet = jacodet_p;
    const uint jacodet_e1 = p.jacodet_e1;
    device const float *jacomat = jacomat_p;
    const uint jacomat_e1 = p.jacomat_e1, jacomat_e2 = p.jacomat_e2, jacomat_e3 = p.jacomat_e3;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *displ = displ_p;
    const uint displ_e1 = p.displ_e1, displ_e2 = p.displ_e2;
    device float *pml_M = pml_M_p;
    const uint pml_M_e1 = p.pml_M_e1, pml_M_e2 = p.pml_M_e2;
    device float *pml_M_rhs = pml_M_rhs_p;
    const uint pml_M_rhs_e1 = p.pml_M_rhs_e1, pml_M_rhs_e2 = p.pml_M_rhs_e2;
    device float *force = force_p;

    const int ispec = blockIdx_x + p.ispec_start;
    const int ielem = ispec + p.offset;
    const int ispec_pml = ispec - p.offset_pml;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    int k = igll3 / NGLL2;
    int ij = igll3  - k * NGLL2;
    int j = ij / NGLL;
    int i = ij - j * NGLL;

    threadgroup float *sh_force = shmem;
    threadgroup float *sh_hpT = shmem + NDIM * NGLL3PAD;
    float u[NDIM], grad[NDIM], temp[NDIM];
    float m_cur[NDIM];   // current-step RHS; pml_M_rhs holds the previous
    float temp_f;

    // fill shared memory hprime transpose
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int s = q % NGLL;
        sh_hpT[r * NGLL + s] = hprimeT[r * NGLL + s];
    }

    u[0] = displ[(ispec * displ_e1) * displ_e2 + q];
    u[1] = displ[(ispec * displ_e1 + 1) * displ_e2 + q];
    u[2] = displ[(ispec * displ_e1 + 2) * displ_e2 + q];

    for(int a = 0; a < NDIM; a ++) grad[a] = 0.0f;

#ifndef WSEM_USE_CURVSYS
    // loop over 3 comps
    for(int ic = 0; ic < NDIM; ic ++) {
        for(int a = 0; a < NDIM; a ++) {
            if(q < NGLLEM) {
                float BT = jacodet[ielem * jacodet_e1 + q] * wgll3d[q] * jacomat[((ielem * jacomat_e1 + ic) * jacomat_e2 + a) * jacomat_e3 + q];
                sh_force[a * NGLL3PAD + q] = u[a] * BT;
            }
            else {
                sh_force[a * NGLL3PAD + q] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // compute grad
        compute_dudxi_single(
            &sh_force[0], &sh_force[1 * NGLL3PAD], &sh_force[2 * NGLL3PAD],
            sh_hpT, i,j,k,ic,
            temp[0], temp[1], temp[2]
        );

        // add to grad
        grad[0] += temp[0];
        grad[1] += temp[1];
        grad[2] += temp[2];

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // current RHS -> registers
    if(q < NGLLEM) {
        for(int a = 0; a < NDIM; a ++) {
            m_cur[a] = -grad[a] * Rtrans[(ispec_pml * Rtrans_e1 + a) * Rtrans_e2 + q];
        }
    }

    temp_f = grad[0] * Rsum[(ispec_pml * Rsum_e1) * Rsum_e2 + q] +
             grad[1] * Rsum[(ispec_pml * Rsum_e1 + 1) * Rsum_e2 + q] +
             grad[2] * Rsum[(ispec_pml * Rsum_e1 + 2) * Rsum_e2 + q];
    temp_f = - temp_f;
#else
    temp_f = 0.0f;

    // jacodet*wgll3d once per thread; padding threads read nothing
    const float facq = (q < NGLLEM) ? jacodet[ielem * jacodet_e1 + q] * wgll3d[q] : 0.0f;

    // Rtrans(l,a,b) and Rsum(a,b) do not depend on ic: sum over ic first
    for(int a = 0; a < NDIM; a ++) {
        float Sab[NDIM];
        for(int b = 0; b < NDIM; b ++) Sab[b] = 0.0f;

        for(int ic = 0; ic < NDIM; ic ++) {
            for(int b = 0; b < NDIM; b ++) {
                if(q < NGLLEM) {
                    sh_force[b * NGLL3PAD + q] = u[a] * facq * jacomat[((ielem * jacomat_e1 + ic) * jacomat_e2 + b) * jacomat_e3 + q];
                }
                else {
                    sh_force[b * NGLL3PAD + q] = 0.0f;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            compute_dudxi_single(
                &sh_force[0], &sh_force[1 * NGLL3PAD], &sh_force[2 * NGLL3PAD],
                sh_hpT, i,j,k,ic,
                temp[0], temp[1], temp[2]
            );

            for(int b = 0; b < NDIM; b ++) Sab[b] += temp[b];

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // grad_l = -\sum_b Rtrans(l,a,b) Sab_b ; temp_f -= \sum_b Rsum(a,b) Sab_b
        for(int b = 0; b < NDIM; b ++) {
            float t = Sab[b];
            grad[0] -= t * Rtrans[(ispec_pml * Rtrans_e1 + ((0*NDIM+a)*NDIM+b)) * Rtrans_e2 + q];
            grad[1] -= t * Rtrans[(ispec_pml * Rtrans_e1 + ((1*NDIM+a)*NDIM+b)) * Rtrans_e2 + q];
            grad[2] -= t * Rtrans[(ispec_pml * Rtrans_e1 + ((2*NDIM+a)*NDIM+b)) * Rtrans_e2 + q];
            temp_f  -= t * Rsum[(ispec_pml * Rsum_e1 + (a*NDIM+b)) * Rsum_e2 + q];
        }
    }

    // current RHS -> registers
    if(q < NGLLEM) {
        for(int a = 0; a < NDIM; a ++) {
            m_cur[a] = grad[a];
        }
    }
#endif

    // scatter to global force
    if(q < NGLLEM) {
        int inode = conn[ispec * conn_e1 + q];

        // pml_M_rhs: the persistent buffer under Newmark, the rk residual slot under RK
        if(!p.is_rk) {
            update_pml_M_and_force(ispec_pml, q, m_cur, pml_M_rhs, pml_M_rhs_e1, pml_M_rhs_e2, pml_M, pml_M_e1, pml_M_e2,
                                   pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3, temp_f);
        }
        else {
            update_M_rhs_and_force(ispec_pml, q, m_cur, pml_M_rhs, pml_M_rhs_e1, pml_M_rhs_e2, pml_M, pml_M_e1, pml_M_e2,
                                   pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3, temp_f);
        }

        bool is_on_edge = (i == 0 || i == NGLL-1 || j == 0 || j == NGLL-1 || k == 0 || k == NGLL-1);
        if(!is_on_edge) {
            force[inode] += temp_f;
        }
        else {
            atomic_add(&force[inode], temp_f);
        }
    }
}

#else // the launchers

#include "kernels/metal/common.h"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
using gpu::NGLL3PAD;

/** @brief PML force of the acoustic wave equation, gpu version (see gpu/acoustic_pml.cu) */
void compute_pml_force_ac_gpu(
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,3> displ,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,const bool is_rk)
{
    if (nspec_used <= 0) return;

    // get shared memory size
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    // launch kernel (1-D: the dim3 grid/block of the CUDA launcher)
    const int grid = nspec_used;
    const int block = NGLL3PAD;

    gpu::metal::launch("compute_pml_force_ac_gpu_kernel", grid, block, shmem_bytes)(
        pml_time_coef, 
        Rsum, Rtrans, 
        jacodet,jacomat, conn,displ, 
        libgll::d_wgll_elem.data_handle(), 
        libgll::d_hprimeT.data_handle(),
        pml_M,
        pml_M_rhs,
        force, ispec_start, offset, offset_pml, is_rk
    );

}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
