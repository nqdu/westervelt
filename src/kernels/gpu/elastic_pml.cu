#include "kernels/constituitive.hpp"
#include "share/quadrature/libgll.hpp"
#include "kernels/gpu/mxm.cuh"
#include "share/gpu/gpu.hpp"
#include "kernels/gpu/common.cuh"
#include "kernels/gpu/elastic_pml_n.cuh"

namespace WaveSem3D
{
namespace kernels
{

namespace {

constexpr int NDIM = constants::NDIM;
using constants::NGLL;
using constants::NGLLEM;
using gpu::NGLL3PAD;
constexpr int NGLL2 = constants::NGLLSF;

// Voigt(a,b) -> packed index. Arithmetic form of the Voigt map: diagonal (a==b) -> a,
// off-diagonal -> 6-a-b (6-0-1=5, 6-0-2=4, 6-1-2=3). constexpr so that under unrolled
// a,b loops it folds to a compile-time index (keeps d[.][.] in registers, not local mem).
__host__ __device__ constexpr int voigt(int a, int b) { return (a == b) ? a : (6 - a - b); }

/**
 * @brief Advance this element's PML memory tensor one step (weighted analytical
 *        recurrence Me = c0*Me + c1*rhs_prev + c2*rhs) and add its contribution to
 *        the force. Shared by both coordinate systems: only the time-coef index and
 *        the force-reduction axis differ, gated on WSEM_USE_CURVSYS. rhs_prev is the
 *        single persistent previous-RHS buffer; Me the weighted memory tensor. Uses
 *        static-extent views of this element's slabs (compile-time strides, no
 *        dynamic-View metadata in registers).
 */
__device__ __forceinline__ void update_pml_M_and_force_dev(
    int ie, int q,
    const Real (&rhs)[NDIM][NDIM],
    View<Real,4> rhs_prev0,
    View<Real,4> Me0,
    View<const Real,4> coef0,
    Real &tempx, Real &tempy, Real &tempz)
{
    auto Me   = ViewFixed<Real, NDIM, NDIM, NGLL3PAD>(&Me0(ie, 0, 0, 0));
    auto rhsp = ViewFixed<Real, NDIM, NDIM, NGLL3PAD>(&rhs_prev0(ie, 0, 0, 0));
    auto coef = ViewFixed<const Real, 3, NDIM, NGLL3PAD>(&coef0(ie, 0, 0, 0));
#ifndef WSEM_USE_CURVSYS
    // Cartesian: time-coef indexed by tensor column (coef(.,jj,q)); force is the
    // row-sum of the memory tensor.
    #pragma unroll
    for(int ii = 0; ii < NDIM; ii ++) {
    #pragma unroll
    for(int jj = 0; jj < NDIM; jj ++) {
        const Real g_cur  = rhs[ii][jj];
        const Real g_prev = rhsp(ii, jj, q);
        Me(ii, jj, q) = coef(0, jj, q) * Me(ii, jj, q)
                      + coef(1, jj, q) * g_prev
                      + coef(2, jj, q) * g_cur;
        rhsp(ii, jj, q) = g_cur;
    }}
    #pragma unroll
    for(int jj = 0; jj < NDIM; jj ++) {
        tempx += Me(0, jj, q);
        tempy += Me(1, jj, q);
        tempz += Me(2, jj, q);
    }
#else
    // curvilinear: time-coef indexed by tensor row (coef(.,l,q)); force is the
    // column-sum of the memory tensor.
    #pragma unroll
    for(int l = 0; l < NDIM; l ++) {
    #pragma unroll
    for(int ii = 0; ii < NDIM; ii ++) {
        const Real g_cur  = rhs[l][ii];
        const Real g_prev = rhsp(l, ii, q);
        Me(l, ii, q) = coef(0, l, q) * Me(l, ii, q)
                     + coef(1, l, q) * g_prev
                     + coef(2, l, q) * g_cur;
        rhsp(l, ii, q) = g_cur;
    }}
    #pragma unroll
    for(int l = 0; l < NDIM; l ++) {
        tempx += Me(l, 0, q);
        tempy += Me(l, 1, q);
        tempz += Me(l, 2, q);
    }
#endif
}

/**
 * @brief RK counterpart of update_pml_M_and_force_dev
 *
 * The integrator advances Me itself, so only evaluate dMe/dt = -beta*Me + rhs
 * (CPML.pdf 3.20/3.22). The force still picks up the current Me, exactly as in
 * the Newmark path. rhs_prev0 is the RK residual slot; Me the weighted memory
 * tensor. Uses static-extent views of this element's slabs (compile-time
 * strides, no dynamic-View metadata in registers).
 * @param ie element-local index in the PML region
 * @param q GLL point index
 * @param rhs current-step right-hand side, shape(NDIM,NDIM)
 * @param rhs_prev0 RK right-hand side buffer, shape(nspec_pml,NDIM,NDIM,NGLL3PAD), receives dMe/dt
 * @param Me0 PML memory tensor, shape(nspec_pml,NDIM,NDIM,NGLL3PAD)
 * @param coef0 PML time coefficients, shape(nspec_pml,3,NDIM,NGLL3PAD)
 * @param tempx [in/out] x volume-force accumulator, adds the row/column sums of Me
 * @param tempy [in/out] y volume-force accumulator, adds the row/column sums of Me
 * @param tempz [in/out] z volume-force accumulator, adds the row/column sums of Me
 */
__device__ __forceinline__ void  update_M_rhs_and_force(
    int ie, int q,
    const Real (&rhs)[NDIM][NDIM],
    View<Real,4> rhs_prev0,
    View<Real,4> Me0,
    View<const Real,4> coef0,
    Real &tempx, Real &tempy, Real &tempz
)
{
    auto Me   = ViewFixed<Real, NDIM, NDIM, NGLL3PAD>(&Me0(ie, 0, 0, 0));
    auto rhsp = ViewFixed<Real, NDIM, NDIM, NGLL3PAD>(&rhs_prev0(ie, 0, 0, 0));
    auto coef = ViewFixed<const Real, NDIM, NGLL3PAD>(&coef0(ie, 0, 0, 0));
#ifndef WSEM_USE_CURVSYS
    // Cartesian: time-coef indexed by tensor column (coef(.,jj,q)); force is the
    // row-sum of the memory tensor.
    // rhsp(ii,jj,q) = - coef(jj,q)* Me(ii,jj,q) + rhs[ii][jj]
    #pragma unroll
    for(int ii = 0; ii < NDIM; ii ++) {
    #pragma unroll
    for(int jj = 0; jj < NDIM; jj ++) {
        rhsp(ii, jj, q) = - coef(jj, q) * Me(ii, jj, q) + rhs[ii][jj];
    }}
    #pragma unroll
    for(int jj = 0; jj < NDIM; jj ++) {
        tempx += Me(0, jj, q);
        tempy += Me(1, jj, q);
        tempz += Me(2, jj, q);
    }
#else
    // curvilinear: time-coef indexed by tensor row (coef(.,l,q)); force is the
    // column-sum of the memory tensor.
    // rhsp(l,ii,q) = - coef(l,q)* Me(l,ii,q) + rhs[l][ii]
    #pragma unroll
    for(int l = 0; l < NDIM; l ++) {
    #pragma unroll
    for(int ii = 0; ii < NDIM; ii ++) {
        rhsp(l, ii, q) = - coef(l, q) * Me(l, ii, q) + rhs[l][ii];
    }}
    #pragma unroll
    for(int l = 0; l < NDIM; l ++) {
        tempx += Me(l, 0, q);
        tempy += Me(l, 1, q);
        tempz += Me(l, 2, q);
    }
#endif
}

} // namespace

/**
 * @brief Assemble the elastic PML internal force. One GPU block per element;
 *        blockDim.x == gpu::NGLL3PAD with thread q owning GLL point q throughout.
 *
 * Two implementations, selected at compile time by WSEM_USE_CURVSYS (only one is ever
 * built), sharing the M-update helper + force scatter tail:
 *   - Cartesian (#ifndef WSEM_USE_CURVSYS): the original per-output-row contraction —
 *     stage sigma_ab*weight*jacomat(ic,b) into sh_u, differentiate to grad[a][b],
 *     then contract the NDIM-component Rtrans/Rsum. Simpler / lighter here.
 *   - curvilinear (#else): the reorganized ("V2") contraction — differentiate the 6
 *     UNIQUE Voigt stresses once (exploiting sigma symmetry) into d[I][c], then
 *     contract the full 27/9-component Rtrans/Rsum exactly once (each read a single
 *     time from global). Cuts __syncthreads 6 vs 18 and the redundant per-a derivative.
 */
template<typename ConstitutiveModel>
__global__ void WSEM_LAUNCH_BOUNDS(gpu::NGLL3PAD,4)
compute_pml_internal_force_from_strain_el_kernel(
    ConstitutiveModel model, // by value: a __global__ reference param would pass a host address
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
    int ispec_start,
    int offset, int offset_pml,
    const bool is_rk,
    const Real *__restrict wgll_elem,
    const Real *__restrict hprimeT
)
{
    extern __shared__ Real shmem[];

    // Shared layout is common bar one number: the operand-staging buffer at the front,
    // NSLAB slabs of width NGLL3PAD, followed by the hprime transpose. NSLAB is the sole
    // per-path difference (9 stress components vs 6 Voigt stresses x 3 dirs).
#ifdef WSEM_USE_CURVSYS
    constexpr int NSLAB = 6*NDIM;
#else
    constexpr int NSLAB = NDIM*NDIM;
#endif
    Real *__restrict sh_hpT = shmem + NSLAB*NGLL3PAD;

    const int ispec = blockIdx.x + ispec_start;
    const int ispec_abs = ispec - offset_pml;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    if (q < NGLL2) sh_hpT[q] = hprimeT[q];

    // step 1: stress at this GLL point (per-thread registers)
    Real sigma[6] = {0, 0, 0, 0, 0, 0};
    // Same padding guard as the regular force kernel: every read of sigma below sits
    // behind q < NGLLEM, so the clamped threads need not evaluate the law at all. Only
    // LinearElastic is instantiated here today (attenuation is tapered out before the
    // PML, see compute_forces.cpp), but the guard keeps this correct if a stateful law
    // is ever used in the layer.
    if (q < NGLLEM) {
        model.compute_stress(
            ispec, igll3,
            strain(ispec, 0, igll3), strain(ispec, 1, igll3), strain(ispec, 2, igll3),
            strain(ispec, 3, igll3), strain(ispec, 4, igll3), strain(ispec, 5, igll3),
            sigma[0], sigma[1], sigma[2], sigma[3], sigma[4], sigma[5]
        );
    }
    __syncthreads();   // publish sh_hpT

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;
    const Real weight = wgll_elem[igll3] * jacodet(ielem,q);

    // step 2: differentiate the weighted stress and contract Rtrans/Rsum into the two
    // outputs — Mrhs (RHS of the memory-tensor update) and fpml (volume force). How they
    // are formed is the one substantive per-path difference.
    Real Mrhs[NDIM][NDIM];
    Real fpml[NDIM];

// static-extent view of this element's jacomat slab (compile-time strides)
    auto jm = ViewFixed<const Real, NDIM, NDIM, NGLL3PAD>(&jacomat(ielem, 0, 0, 0));

#ifndef WSEM_USE_CURVSYS
    // Cartesian: differentiate sigma_ab*weight*jacomat(ic,b) into grad[a][b], then contract
    // the NDIM-component Rtrans/Rsum (the physical derivative dir coincides with column b).
    auto sh_u = ViewFixed<Real, NDIM, NDIM, NGLL3PAD>(shmem);
    auto Rt = ViewFixed<const Real, NDIM, NGLL3PAD>(&Rtrans(ispec_abs, 0, 0));
    auto Rs = ViewFixed<const Real, NDIM, NGLL3PAD>(&Rsum(ispec_abs, 0, 0));
    for(int a = 0; a < NDIM; a ++)
    for(int b = 0; b < NDIM; b ++) Mrhs[a][b] = Real(0);

    for(int ic = 0; ic < NDIM; ic ++) {
        if (q < NGLLEM) {
            #pragma unroll
            for(int a = 0; a < NDIM; a ++)
            #pragma unroll
            for(int b = 0; b < NDIM; b ++) {
                sh_u(a,b,q) = sigma[voigt(a,b)] * weight * jm(ic, b, q); // NGLL3PAD-strided
            }
        }
        __syncthreads();

        for(int a = 0; a < NDIM; a ++) {
            detail::compute_dudxi_single<Real>(
                &sh_u(a, 0, 0), &sh_u(a, 1, 0), &sh_u(a, 2, 0),
                sh_hpT, i, j, k, ic,
                fpml[0], fpml[1], fpml[2]
            );
            Mrhs[a][0] += fpml[0];
            Mrhs[a][1] += fpml[1];
            Mrhs[a][2] += fpml[2];
        }
        __syncthreads();
    }

    fpml[0] = fpml[1] = fpml[2] = Real(0);
    for(int a = 0; a < NDIM; a ++) {
        Real rs = Rs(a, igll3);
        fpml[0] -= Mrhs[0][a] * rs;
        fpml[1] -= Mrhs[1][a] * rs;
        fpml[2] -= Mrhs[2][a] * rs;
    }
    if (q < NGLLEM) {
        for(int a = 0; a < NDIM; a ++)
        for(int b = 0; b < NDIM; b ++)
            Mrhs[a][b] = -Mrhs[a][b] * Rt(b, igll3);
    }
#else
    // curvilinear (V2): differentiate the 6 unique Voigt stresses once into d[I][c] =
    // d(sigma_I)/dx_c (metric-inside, summed over ic; 6 syncs, no per-a redundancy; d
    // must stay register-resident so every loop touching it is unrolled), then contract
    // the full 27-component Rtrans / 9-component Rsum a single time.
    //   Mrhs[l][a] = -sum_bc d[voigt(a,b)][c] Rtrans(l,b,c)
    //   fpml[a]    = -sum_bc d[voigt(a,b)][c] Rsum(b,c)
    auto sh_op = ViewFixed<Real, 6*NDIM, NGLL3PAD>(shmem);
    Real d[6][NDIM];
    #pragma unroll
    for(int I = 0; I < 6; I ++)
    #pragma unroll
    for(int c = 0; c < NDIM; c ++) d[I][c] = Real(0);

    #pragma unroll
    for(int ic = 0; ic < NDIM; ic ++) {
        if (q < NGLLEM) {
            #pragma unroll
            for(int I = 0; I < 6; I ++) {
            #pragma unroll
            for(int c = 0; c < NDIM; c ++) {
                sh_op(I*NDIM+c, q) = sigma[I] * weight * jm(ic, c, q);
            }}
        }
        __syncthreads();

        #pragma unroll
        for(int I = 0; I < 6; I ++) {
        #pragma unroll
        for(int c = 0; c < NDIM; c ++) {
            Real dv;
            detail::compute_dchidxi_single<Real>(&sh_op(I*NDIM+c, 0), sh_hpT, i, j, k, ic, dv);
            d[I][c] += dv;
        }}
        __syncthreads();
    }

    #pragma unroll
    for(int a = 0; a < NDIM; a ++) {
        Mrhs[0][a] = Mrhs[1][a] = Mrhs[2][a] = Real(0);
        fpml[a] = Real(0);
    }
    // element-local static-extent views off the base pointer (compile-time strides)
    auto Rt = ViewFixed<const Real, NDIM, NDIM, NDIM, NGLL3PAD>(&Rtrans(ispec_abs, 0, 0));
    auto Rs = ViewFixed<const Real, NDIM, NDIM, NGLL3PAD>(&Rsum(ispec_abs, 0, 0));
    #pragma unroll
    for(int b = 0; b < NDIM; b ++) {
    #pragma unroll
    for(int c = 0; c < NDIM; c ++) {
        const Real R0 = Rt(0, b, c, igll3);
        const Real R1 = Rt(1, b, c, igll3);
        const Real R2 = Rt(2, b, c, igll3);
        const Real rs = Rs(b, c, igll3);
        #pragma unroll
        for(int a = 0; a < NDIM; a ++) {
            const Real dv = d[voigt(a, b)][c];
            Mrhs[0][a] -= dv * R0;
            Mrhs[1][a] -= dv * R1;
            Mrhs[2][a] -= dv * R2;
            fpml[a]    -= dv * rs;
        }
    }}
#endif

    // step 3 (common): advance the PML memory tensor and scatter the volume force.
    if (q < NGLLEM) {
        // pml_M_rhs is the single persistent previous-RHS buffer under Newmark, and
        // the rk residual slot under RK (matching the host in elastic_pml.cpp)
        if(!is_rk) {
            update_pml_M_and_force_dev(
                ispec_abs, q,
                Mrhs, pml_M_rhs, pml_M, pml_time_coef,
                fpml[0], fpml[1], fpml[2]
            );
        }
        else {
            update_M_rhs_and_force(
                ispec_abs, q,
                Mrhs, pml_M_rhs, pml_M, pml_time_coef,
                fpml[0], fpml[1], fpml[2]
            );
        }

        const int inode = conn(ispec, igll3);
        bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);
        if(is_on_edge) {
            atomicAdd(&force(inode, 0), fpml[0]);
            atomicAdd(&force(inode, 1), fpml[1]);
            atomicAdd(&force(inode, 2), fpml[2]);
        } else {
            force(inode, 0) += fpml[0];
            force(inode, 1) += fpml[1];
            force(inode, 2) += fpml[2];
        }
    }
}

// strain-side PML helpers, shared with compute_pml_strain_el_kernel (elastic.cu)
using pml_el::update_pml_N_dev;
using pml_el::compute_N_rhs;
using pml_el::compute_pml_grad_dev;

// Minimum resident blocks per SM of the merged PML kernel below, i.e. a register cap of
// 65536/(128*MINB): 80 in float, 128 in double. The register file is 64K on every
// NVIDIA architecture from sm_70 to sm_90, so this depends on the precision only.
// float: (128,6) is spill-free on sm_70..sm_90 (curvilinear: 4 B on sm_70) and ~1.25x
// over the separate kernels on H100; at (128,4) the merge gains nothing in float.
// double: (128,5)/(128,6) spill on most architectures (100-400 B curvilinear).
constexpr int PML_EL_FUSED_MINB = (sizeof(Real) == 4) ? 6 : 4;

/**
 * @brief Merged compute_pml_strain_el_kernel + compute_pml_internal_force_from_strain_el_kernel.
 *
 * The strain stage advances (Newmark) or differentiates (RK) the strain-side memory
 * tensor N, stretches du/dx and writes the strain, exactly as the separate kernel.
 * The force stage then takes the stress from that strain in registers instead of
 * reading it back, and continues as compute_pml_internal_force_from_strain_el_kernel (same Cartesian and
 * curvilinear contractions, same M update). jacomat and the integration weight are
 * loaded once, before the first barrier, and reused by both stages.
 * Shared memory: the NSLAB operand slabs of the force stage (whose first NDIM slabs
 * hold the displacement during the strain stage), then hprime and hprimeT.
 */
template<typename ConstitutiveModel>
__global__ void WSEM_LAUNCH_BOUNDS(gpu::NGLL3PAD, PML_EL_FUSED_MINB)
compute_pml_internal_force_el_kernel(
    ConstitutiveModel model, // by value: a __global__ reference param would pass a host address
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
    int ispec_start, int offset, int offset_pml,
    const bool is_rk,
    const Real* __restrict hprime,
    const Real* __restrict hprimeT,
    const Real* __restrict wgll_elem
)
{
    extern __shared__ Real shmem[];
#ifdef WSEM_USE_CURVSYS
    constexpr int NSLAB = 6*NDIM;
#else
    constexpr int NSLAB = NDIM*NDIM;
#endif
    Real* __restrict sh_hp  = shmem + NSLAB*NGLL3PAD;
    Real* __restrict sh_hpT = sh_hp + NGLL2;
    auto sh_d = ViewFixed<Real, NDIM, NGLL3PAD>(shmem);     // strain stage: displacement

    const int ispec = blockIdx.x + ispec_start;
    const int ispec_abs = ispec - offset_pml;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);

    // per-point geometry, issued before the barrier and kept in registers (J indexed
    // with compile-time constants only, so it stays out of local memory)
    Real J[NDIM][NDIM];
    #pragma unroll
    for (int a = 0; a < NDIM; ++a)
    #pragma unroll
    for (int n = 0; n < NDIM; ++n) J[a][n] = jacomat(ielem, a, n, igll3);
    const Real weight = wgll_elem[igll3] * jacodet(ielem, q);

    // ---- strain stage (compute_pml_strain_el_kernel; no weak-discontinuity gather in the PML)
    if (q < NGLLEM) { for (int d = 0; d < NDIM; ++d) sh_d(d,q) = displ(inode, d); }
    else            { for (int d = 0; d < NDIM; ++d) sh_d(d,q) = 0; }
    if (q < NGLL2) { sh_hp[q] = hprime[q]; sh_hpT[q] = hprimeT[q]; }
    __syncthreads();

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    Real dudxi[3][3];
    detail::compute_dudxi<Real>(&sh_d(0,0), &sh_d(1,0), &sh_d(2,0), sh_hp, i, j, k, dudxi);

    Real grad0[NDIM][NDIM];
    #pragma unroll
    for (int a = 0; a < NDIM; ++a)
    #pragma unroll
    for (int n = 0; n < NDIM; ++n)
        grad0[a][n] = dudxi[a][0] * J[0][n] + dudxi[a][1] * J[1][n] + dudxi[a][2] * J[2][n];

    // padding threads clamp onto igll3 = NGLLEM-1: they must not touch the memory variables
    if (q < NGLLEM) {
        if (!is_rk) update_pml_N_dev(ispec_abs, q, pml_grad, grad0, pml_time_coef, pml_N);
        else        compute_N_rhs(ispec_abs, q, grad0, pml_time_coef, pml_N, pml_N_rhs);
        compute_pml_grad_dev(ispec_abs, q, pml_N, &Rsum(ispec_abs,0,0), &Rtrans(ispec_abs,0,0), grad0);
    }

    constexpr Real half = 0.5;
    const Real exx = grad0[0][0];
    const Real eyy = grad0[1][1];
    const Real ezz = grad0[2][2];
    const Real eyz = half * (grad0[1][2] + grad0[2][1]);
    const Real exz = half * (grad0[0][2] + grad0[2][0]);
    const Real exy = half * (grad0[0][1] + grad0[1][0]);
    if (q < NGLLEM) {
        auto st = ViewFixed<Real,6,NGLL3PAD>(&strain(ispec, 0, 0));
        st(0,q) = exx; st(1,q) = eyy; st(2,q) = ezz;
        st(3,q) = eyz; st(4,q) = exz; st(5,q) = exy;
    }

    // ---- force stage (compute_pml_internal_force_from_strain_el_kernel), stress from the strain in registers
    Real sigma[6] = {0, 0, 0, 0, 0, 0};
    if (q < NGLLEM) {
        model.compute_stress(ispec, igll3, exx, eyy, ezz, eyz, exz, exy,
                             sigma[0], sigma[1], sigma[2], sigma[3], sigma[4], sigma[5]);
    }

    // every thread must be done reading sh_d before the slabs are overwritten
    __syncthreads();

    Real Mrhs[NDIM][NDIM];
    Real fpml[NDIM];
#ifndef WSEM_USE_CURVSYS
    auto sh_u = ViewFixed<Real, NDIM, NDIM, NGLL3PAD>(shmem);
    auto Rt = ViewFixed<const Real, NDIM, NGLL3PAD>(&Rtrans(ispec_abs, 0, 0));
    auto Rs = ViewFixed<const Real, NDIM, NGLL3PAD>(&Rsum(ispec_abs, 0, 0));
    for (int a = 0; a < NDIM; a ++)
    for (int b = 0; b < NDIM; b ++) Mrhs[a][b] = Real(0);

    #pragma unroll
    for (int ic = 0; ic < NDIM; ic ++) {
        if (q < NGLLEM) {
            #pragma unroll
            for (int a = 0; a < NDIM; a ++)
            #pragma unroll
            for (int b = 0; b < NDIM; b ++) sh_u(a,b,q) = sigma[voigt(a,b)] * weight * J[ic][b];
        }
        __syncthreads();

        for (int a = 0; a < NDIM; a ++) {
            detail::compute_dudxi_single<Real>(&sh_u(a,0,0), &sh_u(a,1,0), &sh_u(a,2,0),
                                               sh_hpT, i, j, k, ic, fpml[0], fpml[1], fpml[2]);
            Mrhs[a][0] += fpml[0];
            Mrhs[a][1] += fpml[1];
            Mrhs[a][2] += fpml[2];
        }
        __syncthreads();
    }

    fpml[0] = fpml[1] = fpml[2] = Real(0);
    for (int a = 0; a < NDIM; a ++) {
        const Real rs = Rs(a, igll3);
        fpml[0] -= Mrhs[0][a] * rs;
        fpml[1] -= Mrhs[1][a] * rs;
        fpml[2] -= Mrhs[2][a] * rs;
    }
    if (q < NGLLEM) {
        for (int a = 0; a < NDIM; a ++)
        for (int b = 0; b < NDIM; b ++)
            Mrhs[a][b] = -Mrhs[a][b] * Rt(b, igll3);
    }
#else
    // curvilinear: the 6 unique Voigt stresses differentiated once, see compute_pml_internal_force_from_strain_el_kernel
    auto sh_op = ViewFixed<Real, 6*NDIM, NGLL3PAD>(shmem);
    Real d[6][NDIM];
    #pragma unroll
    for (int I = 0; I < 6; I ++)
    #pragma unroll
    for (int c = 0; c < NDIM; c ++) d[I][c] = Real(0);

    #pragma unroll
    for (int ic = 0; ic < NDIM; ic ++) {
        if (q < NGLLEM) {
            #pragma unroll
            for (int I = 0; I < 6; I ++)
            #pragma unroll
            for (int c = 0; c < NDIM; c ++) sh_op(I*NDIM+c, q) = sigma[I] * weight * J[ic][c];
        }
        __syncthreads();

        #pragma unroll
        for (int I = 0; I < 6; I ++)
        #pragma unroll
        for (int c = 0; c < NDIM; c ++) {
            Real dv;
            detail::compute_dchidxi_single<Real>(&sh_op(I*NDIM+c, 0), sh_hpT, i, j, k, ic, dv);
            d[I][c] += dv;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int a = 0; a < NDIM; a ++) {
        Mrhs[0][a] = Mrhs[1][a] = Mrhs[2][a] = Real(0);
        fpml[a] = Real(0);
    }
    auto Rt = ViewFixed<const Real, NDIM, NDIM, NDIM, NGLL3PAD>(&Rtrans(ispec_abs, 0, 0));
    auto Rs = ViewFixed<const Real, NDIM, NDIM, NGLL3PAD>(&Rsum(ispec_abs, 0, 0));
    #pragma unroll
    for (int b = 0; b < NDIM; b ++)
    #pragma unroll
    for (int c = 0; c < NDIM; c ++) {
        const Real R0 = Rt(0, b, c, igll3);
        const Real R1 = Rt(1, b, c, igll3);
        const Real R2 = Rt(2, b, c, igll3);
        const Real rs = Rs(b, c, igll3);
        #pragma unroll
        for (int a = 0; a < NDIM; a ++) {
            const Real dv = d[voigt(a, b)][c];
            Mrhs[0][a] -= dv * R0;
            Mrhs[1][a] -= dv * R1;
            Mrhs[2][a] -= dv * R2;
            fpml[a]    -= dv * rs;
        }
    }
#endif

    // advance the stress-side memory tensor and scatter the volume force
    if (q < NGLLEM) {
        if (!is_rk) {
            update_pml_M_and_force_dev(ispec_abs, q, Mrhs, pml_M_rhs, pml_M, pml_time_coef,
                                       fpml[0], fpml[1], fpml[2]);
        }
        else {
            update_M_rhs_and_force(ispec_abs, q, Mrhs, pml_M_rhs, pml_M, pml_time_coef,
                                   fpml[0], fpml[1], fpml[2]);
        }

        const bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 ||
                                 i == 0 || i == NGLL-1);
        if (is_on_edge) {
            atomicAdd(&force(inode, 0), fpml[0]);
            atomicAdd(&force(inode, 1), fpml[1]);
            atomicAdd(&force(inode, 2), fpml[2]);
        }
        else {
            force(inode, 0) += fpml[0];
            force(inode, 1) += fpml[1];
            force(inode, 2) += fpml[2];
        }
    }
}


/**
 * @brief assemble the elastic PML internal force, gpu version
 * @tparam ConstitutiveModel constitutive law providing compute_stress(...)
 * @param model constitutive model instance (only LinearElastic today, see INSTANTIATE_MODEL)
 * @param strain strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param pml_M PML memory tensor, shape(nspec_pml,NDIM,NDIM,NGLL3PAD)
 * @param pml_time_coef PML time coefficients, shape(nspec_pml,3,NDIM,NGLL3PAD)
 * @param Rsum instantaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD)
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLL3PAD)
 * @param pml_M_rhs persistent previous-RHS buffer (Newmark) or RK residual slot, shape(nspec_pml,NDIM,NDIM,NGLL3PAD)
 * @param jacodet jacobian determinant, shape(nspec,NGLL3PAD)
 * @param jacomat jacobian matrix, shape(nspec,NDIM,NDIM,NGLL3PAD); jacomat(a,b) = d xi_a / d x_b
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param force [in/out] internal force at every node, shape(ndof,NDIM), accumulated into
 * @param ispec_start first element index handled by this grid
 * @param nspec_used number of elements to process
 * @param offset element offset (ispec + offset = global element index)
 * @param offset_pml PML region offset (ispec - offset_pml = element-local PML index)
 * @param is_rk true under the RK integrator (only the M right-hand side is computed)
 */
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

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // shared = operand buffer + sh_hpT. Both layouts stay under the default 48 KiB
    // carveout (Cartesian: NDIM*NDIM slabs; curvilinear V2: 6*NDIM slabs, ~9.1 KiB),
    // so no MaxShared attribute is needed. Rtrans/Rsum are read directly from global.
#ifndef WSEM_USE_CURVSYS
    size_t shmem_bytes = sizeof(Real) * (NDIM*NDIM*NGLL3PAD + NGLL*NGLL);
#else
    size_t shmem_bytes = sizeof(Real) * (6*NDIM*NGLL3PAD + NGLL*NGLL);
#endif
    compute_pml_internal_force_from_strain_el_kernel<ConstitutiveModel><<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        model, strain, pml_M, pml_time_coef,
        Rsum, Rtrans, pml_M_rhs, jacodet, jacomat,
        conn, force, ispec_start, offset, offset_pml, is_rk,
        libgll::d_wgll_elem.data_handle(),
        libgll::d_hprimeT.data_handle()
    );
}


// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(M) \
    template void compute_pml_internal_force_from_strain_el_gpu<M>( \
        const M& model, \
        View<const Real,3> strain, \
        View<Real,4> pml_M, \
        View<const Real,4> pml_time_coef, \
        View<const Real,3> Rsum, \
        View<const Real,3> Rtrans, \
        View<Real,4> pml_M_rhs, \
        View<const Real,2> jacodet, \
        View<const Real,4> jacomat, \
        View<const int,2>  conn, \
        View<Real,2>       force, \
        int ispec_start, int nspec_used,  \
        int offset, int offset_pml, const bool is_rk);

// Only LinearElastic: the PML runs the elastic law even under attenuation (see
// solver/elastic/compute_forces.cpp for why), so ViscoElastic is never instantiated
// here and the hot PML kernel stays free of the SLS loop and the att_eps traffic.
INSTANTIATE_MODEL(LinearElastic)


/**
 * @brief strain and internal force of the PML elements in one kernel, gpu version.
 *        Same result as compute_pml_strain_el_gpu followed by compute_pml_internal_force_from_strain_el_gpu
 *        (strain, pml_grad, pml_N / pml_N_rhs are still written); arguments as there.
 */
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

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // operand slabs + sh_hp + sh_hpT, under the default 48 KiB in both layouts
#ifndef WSEM_USE_CURVSYS
    const size_t shmem_bytes = sizeof(Real) * (NDIM*NDIM*NGLL3PAD + 2*NGLL*NGLL);
#else
    const size_t shmem_bytes = sizeof(Real) * (6*NDIM*NGLL3PAD + 2*NGLL*NGLL);
#endif
    compute_pml_internal_force_el_kernel<ConstitutiveModel><<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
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
