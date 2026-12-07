#include "share/quadrature/libgll.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/gpu/mxm.cuh"
#include "kernels/gpu/common.cuh"
#include "kernels/gpu/acoustic_pml_n.cuh"

namespace WaveSem3D
{
namespace kernels
{
    

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
using gpu::NGLL3PAD;
constexpr int NGLL2 = NGLL * NGLL;


namespace {


/**
 * @brief Newmark update of the PML memory variable M and its contribution to the acoustic force
 *
 * The current RHS (m_cur) is held in registers; rhs is the single persistent
 * buffer holding the previous step's RHS (read g_prev, then overwrite with g_cur).
 */
__device__ __forceinline__ void
update_pml_M_and_force(
    int ispec_abs,int ie_glob,int q,
    const Real *__restrict__ m_cur,
    View<Real,3> rhs,
    View<Real,3> Me,
    const View<const Real,4> coef,
    Real &temp)
{
    for(int i = 0; i < NDIM; i ++) {
        Real g_cur = m_cur[i];
        Real g_prev = rhs(ispec_abs,i,q);
        Me(ispec_abs,i,q) = coef(ispec_abs,0,i,q) * Me(ispec_abs,i,q) +
                            coef(ispec_abs,1,i,q) * g_prev +
                            coef(ispec_abs,2,i,q) * g_cur;
        rhs(ispec_abs,i,q) = g_cur;
    }
    temp += Me(ispec_abs,0,q) + Me(ispec_abs,1,q) + Me(ispec_abs,2,q);
}

/**
 * @brief RK counterpart of update_pml_M_and_force
 *
 * The integrator advances Me itself, so only evaluate dM_i/dt = -beta_i M_i +
 * m_cur (CPML.pdf 3.20/3.22). The force still picks up the current M, exactly
 * as in the Newmark path.
 */
__device__ __forceinline__ void
update_M_rhs_and_force(
    int ispec_abs,int ie_glob,int q,
    const Real *__restrict__ m_cur,
    View<Real,3> rhs,
    View<Real,3> Me,
    const View<const Real,4> coef,
    Real &temp)
{
    for(int i = 0; i < NDIM; i ++) {
        rhs(ispec_abs,i,q) = -coef(ispec_abs,0,i,q) * Me(ispec_abs,i,q) + m_cur[i];
    }
    temp += Me(ispec_abs,0,q) + Me(ispec_abs,1,q) + Me(ispec_abs,2,q);
}


/**
 * @brief one block per element: acoustic PML force, advancing the M memory variable en route
 *
 * Reduces the weighted displacement gradient through Rsum/Rtrans (CPML.pdf
 * 3.20/3.22) to get the PML force contribution, updating the M memory
 * variable (Newmark or its RK right-hand side, depending on is_rk) at each
 * GLL point as a side effect.
 */
__global__ void WSEM_LAUNCH_BOUNDS(gpu::NGLL3PAD,4)
compute_pml_internal_force_from_displ_ac_gpu_kernel(
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,3> displ,
    const Real* __restrict__ wgll3d,
    const Real* __restrict__ hprimeT,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1>       force,
    int ispec_start,
    int offset, int offset_pml,const bool is_rk)
{
    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int ispec_pml = ispec - offset_pml;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    int k = igll3 / NGLL2;
    int ij = igll3  - k * NGLL2;
    int j = ij / NGLL;
    int i = ij - j * NGLL;

    extern __shared__ Real shmem[];
    auto sh_force = ViewFixed<Real, NDIM, NGLL3PAD>(shmem);
    auto sh_hpT = ViewFixed<Real, NGLL, NGLL>(shmem + sh_force.size());
    Real u[NDIM], grad[NDIM], temp[NDIM];
    Real m_cur[NDIM];   // current-step RHS (registers); pml_M_rhs holds the previous
    Real temp_f;

    // fill shared memory hprime transpose
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int s = q % NGLL;
        sh_hpT(r, s) = hprimeT[r * NGLL + s];
    }

    u[0] = displ(ispec,0,q);
    u[1] = displ(ispec,1,q);
    u[2] = displ(ispec,2,q);

    // now heavest computation for force
    for(int a = 0; a < NDIM; a ++) grad[a] = 0.0;

#ifndef WSEM_USE_CURVSYS
    // loop over 3 comps
    for(int ic = 0; ic < NDIM; ic ++) {
        for(int a = 0; a < NDIM; a ++) {
            if(q < NGLLEM) {
                Real BT = jacodet(ielem,q) * wgll3d[q] * jacomat(ielem,ic,a,q);
                sh_force(a, q) = u[a] * BT;
            }
            else {
                sh_force(a, q) = 0.0;
            }
        }

        __syncthreads();

        // compute grad
        detail::compute_dudxi_single(
            &sh_force(0,0), &sh_force(1,0), &sh_force(2,0),
            sh_hpT.data_handle(), i,j,k,ic,
            temp[0], temp[1], temp[2]
        );

        // add to grad
        grad[0] += temp[0];
        grad[1] += temp[1];
        grad[2] += temp[2];

        // synchronize before next iteration
        __syncthreads();
    }

    // current RHS -> registers
    if(q < NGLLEM) {
        for(int a = 0; a < NDIM; a ++) {
            m_cur[a] = -grad[a] * Rtrans(ispec_pml,a,q);
        }
    }

    // add to temp_f
    temp_f = grad[0] * Rsum(ispec_pml,0,q) +
             grad[1] * Rsum(ispec_pml,1,q) +
             grad[2] * Rsum(ispec_pml,2,q);
    temp_f = - temp_f;
#else
    temp_f = 0.0;

    // jacodet*wgll3d is invariant over (ic,a,b): compute once per thread. The
    // ternary avoids the out-of-range View/pointer read for padding threads
    // (q >= NGLLEM), matching the guard on the fill below.
    const Real facq = (q < NGLLEM) ? jacodet(ielem,q) * wgll3d[q] : Real(0);

    // Rtrans(l,a,b) and Rsum(a,b) do not depend on ic, so pull them out of the
    // ic sum: accumulate Sab[b] = sum_ic dudxi_b first (a outer, ic inner), then
    // reduce once per (a,b). This reads Rtrans/Rsum once per (a,b) instead of
    // once per (ic,a,b) -- ~3x fewer of the dominant global loads.
    for(int a = 0; a < NDIM; a ++) {
        Real Sab[NDIM];
        for(int b = 0; b < NDIM; b ++) Sab[b] = 0.0;

        for(int ic = 0; ic < NDIM; ic ++) {
            for(int b = 0; b < NDIM; b ++) {
                if(q < NGLLEM) {
                    sh_force(b,q) = u[a] * facq * jacomat(ielem,ic,b,q);
                }
                else {
                    sh_force(b,q) = 0.0;
                }
            }

            __syncthreads();

            detail::compute_dudxi_single(
                &sh_force(0,0), &sh_force(1,0), &sh_force(2,0),
                sh_hpT.data_handle(), i,j,k,ic,
                temp[0], temp[1], temp[2]
            );

            // accumulate the ic-derivative
            for(int b = 0; b < NDIM; b ++) Sab[b] += temp[b];

            // sync before the next ic iteration overwrites sh_force, otherwise
            // warps still reading sh_force in compute_dudxi_single above race
            // against the writes at the top of the loop (matches the non-curvsys
            // branch's trailing __syncthreads).
            __syncthreads();
        }

        // grad_l = -\sum_b Rtrans(l,a,b) Sab_b ; temp_f -= \sum_b Rsum(a,b) Sab_b
        for(int b = 0; b < NDIM; b ++) {
            Real t = Sab[b];
            grad[0] -= t * Rtrans(ispec_pml,(0*NDIM+a)*NDIM+b,q);
            grad[1] -= t * Rtrans(ispec_pml,(1*NDIM+a)*NDIM+b,q);
            grad[2] -= t * Rtrans(ispec_pml,(2*NDIM+a)*NDIM+b,q);
            temp_f  -= t * Rsum(ispec_pml,a*NDIM+b,q);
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
        int inode = conn(ispec, q);

        // update M memory and force; pml_M_rhs is the single persistent buffer
        // under Newmark, and the rk residual slot under RK
        if(!is_rk) {
            update_pml_M_and_force(
                ispec_pml, ielem, q,
                m_cur, pml_M_rhs, pml_M,
                pml_time_coef, temp_f
            );
        }
        else {
            update_M_rhs_and_force(
                ispec_pml, ielem, q,
                m_cur, pml_M_rhs, pml_M,
                pml_time_coef, temp_f
            );
        }

        bool is_on_edge = (i == 0 || i == NGLL-1 || j == 0 || j == NGLL-1 || k == 0 || k == NGLL-1);
        if(!is_on_edge) {
            force(inode) += temp_f;
        }
        else {
            atomicAdd(&force(inode), temp_f);
        }
    }

}


// displacement-side PML helpers, shared with compute_pml_displ_ac_kernel (acoustic.cu)
using pml_ac::update_pml_N;
using pml_ac::compute_N_rhs;
using pml_ac::compute_pml_displ;

/**
 * @brief Merged compute_pml_displ_ac_kernel (acoustic.cu) + compute_pml_internal_force_from_displ_ac_gpu_kernel.
 *
 * The displacement stage advances (Newmark) or differentiates (RK) the memory vector
 * N, forms the stretched u and writes it, exactly as the separate kernel; the force
 * stage takes u from the registers and continues as compute_pml_internal_force_from_displ_ac_gpu_kernel.
 * jacomat and the integration weight are loaded before the first barrier and reused.
 * (128,6) bounds (register cap 80) in both precisions: spill-free on sm_70..sm_90,
 * 1.24-1.57x over the separate kernels on H100.
 */
__global__ void WSEM_LAUNCH_BOUNDS(gpu::NGLL3PAD, 6)
compute_pml_internal_force_ac_kernel(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,2> chi_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> displ,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1> force,
    int ispec_start, int offset, int offset_pml,
    const bool is_rk,
    const Real* __restrict hprime,
    const Real* __restrict hprimeT,
    const Real* __restrict wgll3d
)
{
    extern __shared__ Real shmem[];
    Real* __restrict sh_chi = shmem;
    // separate from sh_chi, so the force stage needs no barrier before its first write
    auto sh_force = ViewFixed<Real, NDIM, NGLL3PAD>(shmem + NGLL3PAD);
    Real* __restrict sh_hp  = shmem + (1 + NDIM)*NGLL3PAD;
    Real* __restrict sh_hpT = sh_hp + NGLL2;

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int ispec_pml = ispec - offset_pml;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;
    const Real rhoinv = Real(1.) / (xrho(ispec, igll3));
    const int inode = conn(ispec, igll3);

    // per-point geometry, issued before the barrier and kept in registers
    Real J[NDIM][NDIM];
    #pragma unroll
    for (int a = 0; a < NDIM; ++a)
    #pragma unroll
    for (int n = 0; n < NDIM; ++n) J[a][n] = jacomat(ielem, a, n, igll3);
    const Real facq = (q < NGLLEM) ? jacodet(ielem, q) * wgll3d[q] : Real(0);

    // ---- displacement stage (compute_pml_displ_ac_kernel)
    if (q < NGLLEM) {
        sh_chi[q] = chi(inode);
        if (has_wd) {
            const int ispec_wd = elem_look_up_wd(ispec);
            const int idx = conn_wd(ispec_wd, q);
            if (idx >= 0) {
                const int iface0 = idx / NGLL2;
                const int igll2  = idx - iface0 * NGLL2;
                sh_chi[q] += chi_wd(iface0, igll2);
            }
        }
    }
    if (q < NGLL2) { sh_hp[q] = hprime[q]; sh_hpT[q] = hprimeT[q]; }
    __syncthreads();

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    Real dchidxi[NDIM], temp[NDIM];
    for (int a = 0; a < NDIM; ++a) detail::compute_dchidxi_single(sh_chi, sh_hp, i, j, k, a, dchidxi[a]);
    #pragma unroll
    for (int n = 0; n < NDIM; ++n) temp[n] = dchidxi[0] * J[0][n] + dchidxi[1] * J[1][n] + dchidxi[2] * J[2][n];

    Real u[NDIM] = {0, 0, 0};
    if (q < NGLLEM) {
        if (!is_rk) update_pml_N(ispec_pml, q, temp, pml_chi_grad, pml_time_coef, pml_N);
        else        compute_N_rhs(ispec_pml, q, temp, pml_time_coef, pml_N, pml_N_rhs);
        compute_pml_displ(ispec_pml, q, rhoinv, temp, Rsum, Rtrans, pml_N, u[0], u[1], u[2]);
        displ(ispec, 0, q) = u[0];
        displ(ispec, 1, q) = u[1];
        displ(ispec, 2, q) = u[2];
    }

    // ---- force stage (compute_pml_internal_force_from_displ_ac_gpu_kernel), u from the registers
    Real grad[NDIM] = {0, 0, 0}, tmp[NDIM], m_cur[NDIM], temp_f;
#ifndef WSEM_USE_CURVSYS
    #pragma unroll
    for (int ic = 0; ic < NDIM; ic ++) {
        #pragma unroll
        for (int a = 0; a < NDIM; a ++) sh_force(a, q) = (q < NGLLEM) ? u[a] * (facq * J[ic][a]) : Real(0);
        __syncthreads();
        detail::compute_dudxi_single(&sh_force(0,0), &sh_force(1,0), &sh_force(2,0), sh_hpT,
                                     i, j, k, ic, tmp[0], tmp[1], tmp[2]);
        grad[0] += tmp[0];
        grad[1] += tmp[1];
        grad[2] += tmp[2];
        __syncthreads();
    }
    if (q < NGLLEM) for (int a = 0; a < NDIM; a ++) m_cur[a] = -grad[a] * Rtrans(ispec_pml, a, q);
    temp_f = -(grad[0] * Rsum(ispec_pml,0,igll3) + grad[1] * Rsum(ispec_pml,1,igll3) +
               grad[2] * Rsum(ispec_pml,2,igll3));
#else
    temp_f = 0.0;
    for (int a = 0; a < NDIM; a ++) {
        Real Sab[NDIM] = {0, 0, 0};
        for (int ic = 0; ic < NDIM; ic ++) {
            for (int b = 0; b < NDIM; b ++) sh_force(b, q) = (q < NGLLEM) ? u[a] * facq * J[ic][b] : Real(0);
            __syncthreads();
            detail::compute_dudxi_single(&sh_force(0,0), &sh_force(1,0), &sh_force(2,0), sh_hpT,
                                         i, j, k, ic, tmp[0], tmp[1], tmp[2]);
            for (int b = 0; b < NDIM; b ++) Sab[b] += tmp[b];
            __syncthreads();
        }
        for (int b = 0; b < NDIM; b ++) {
            const Real t = Sab[b];
            grad[0] -= t * Rtrans(ispec_pml, (0*NDIM+a)*NDIM+b, igll3);
            grad[1] -= t * Rtrans(ispec_pml, (1*NDIM+a)*NDIM+b, igll3);
            grad[2] -= t * Rtrans(ispec_pml, (2*NDIM+a)*NDIM+b, igll3);
            temp_f  -= t * Rsum(ispec_pml, a*NDIM+b, igll3);
        }
    }
    if (q < NGLLEM) for (int a = 0; a < NDIM; a ++) m_cur[a] = grad[a];
#endif

    if (q < NGLLEM) {
        if (!is_rk) update_pml_M_and_force(ispec_pml, ielem, q, m_cur, pml_M_rhs, pml_M, pml_time_coef, temp_f);
        else        update_M_rhs_and_force(ispec_pml, ielem, q, m_cur, pml_M_rhs, pml_M, pml_time_coef, temp_f);
        const bool is_on_edge = (i == 0 || i == NGLL-1 || j == 0 || j == NGLL-1 || k == 0 || k == NGLL-1);
        if (!is_on_edge) force(inode) += temp_f;
        else             atomicAdd(&force(inode), temp_f);
    }
}


} // end anonymous namespace


/**
 * @brief compute PML force for acoustic wave equation, gpu version
 * 
 * @param xrho density at quadrature points, shape(nspec,NGLL3PAD)
 * @param pml_time_coef convolution coefficients for PML, shape(nspec_pml,3,NDIM,NGLL3PAD)
 * @param Rsum instaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD) 
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLL3PAD)
 * @param jacodet jacobian determinant at quadrature points, shape(nspec,NGLL3PAD)
 * @param conn connectivity of the mesh, shape(nspec,NGLL3PAD)
 * @param pml_chi_grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLL3PAD)  
 * @param pml_chi_grad_prev previous gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLL3PAD)
 * @param pml_N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD)
 * @param pml_M M variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD)
 * @param pml_M_rhs persistent previous-step RHS for PML, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD)
 * @param force output force, shape(nspec)
 * @param ispec_start starting element index
 * @param nspec_used number of elements to compute
 * @param offset offset for the element index in the global mesh
 * @param offset_pml offset for the element index in the PML region
 */
void compute_pml_internal_force_from_displ_ac_gpu(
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

    // get current stream for kernel launch
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // get shared memory size
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    // launch kernel
    dim3 grid(nspec_used);
    dim3 block(NGLL3PAD);

    compute_pml_internal_force_from_displ_ac_gpu_kernel<<<grid, block, shmem_bytes, stream>>>(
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


/**
 * @brief fluid displacement and internal force of the PML elements in one kernel, gpu
 *        version. Same result as compute_pml_displ_ac_gpu followed by
 *        compute_pml_internal_force_from_displ_ac_gpu (displ, pml_chi_grad, pml_N / pml_N_rhs are still
 *        written); arguments as there.
 */
void compute_pml_internal_force_ac_gpu(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,2> chi_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> displ,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk)
{
    if (nspec_used <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // sh_chi + sh_force[NDIM] + sh_hp + sh_hpT
    const size_t shmem_bytes = ((1 + NDIM) * NGLL3PAD + 2 * NGLL2) * sizeof(Real);

    compute_pml_internal_force_ac_kernel<<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        chi, xrho, jacodet, jacomat, conn,
        elem_look_up_wd, conn_wd, chi_wd,
        pml_time_coef, Rsum, Rtrans,
        displ, pml_chi_grad, pml_N, pml_N_rhs, pml_M, pml_M_rhs, force,
        ispec_start, offset, offset_pml, is_rk,
        libgll::d_hprime.data_handle(),
        libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle()
    );
}


} // namespace kernels
} // namespace WaveSem3D