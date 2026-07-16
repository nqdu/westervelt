#include "kernels/constituitive.hpp"
#include "share/quadrature/libgll.hpp"
#include "kernels/gpu/mxm.cuh"
#include "share/gpu/gpu.hpp"
#include "kernels/gpu/common.cuh"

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

// Voigt(a,b) -> packed index
__constant__ int V[3][3] = {{0,5,4},{5,1,3},{4,3,2}};

/**
 * @brief update pml memory variable N using grad and grad_prev, then save grad
 *        to grad_prev for next time step. Touches only index (ie, *, *, q),
 *        so each GPU thread can call this independently for its own q.
 */
__device__ __forceinline__ void update_pml_N_dev(
    int ie, int q,
    View<Real,4> grad,
    View<Real,4> grad_prev,
    View<const Real,4> coef,
    View<Real,4> N
)
{
#ifndef USE_CURVSYS
    for(int i=0;i<NDIM;++i) {
    for(int j=0;j<NDIM;++j) {
        N(ie,i,j,q) = coef(ie,0,j,q) * N(ie,i,j,q) +
                      coef(ie,1,j,q) * grad_prev(ie,i,j,q) +
                      coef(ie,2,j,q) * grad(ie,i,j,q);
        grad_prev(ie,i,j,q) = grad(ie,i,j,q);
    }}
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        int idx = i*NDIM + j;
        N(ie,l,idx,q) =  coef(ie,0,l,q) * N(ie,l,idx,q) +
                         coef(ie,1,l,q) * grad_prev(ie,i,j,q) +
                         coef(ie,2,l,q) * grad(ie,i,j,q);
    }}}
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        grad_prev(ie,i,j,q) = grad(ie,i,j,q);
    }}
#endif
}

__device__ __forceinline__ void compute_pml_strain_dev(
    int ie, int q,
    View<Real,4> Ne,
    View<const Real,3> Rs,
    View<const Real,3> Rt,
    View<Real,4> grad,
    Real &exx,Real &exy,Real &exz,
    Real &eyx,Real &eyy,Real &eyz,
    Real &ezx,Real &ezy,Real &ezz
)
{
#ifndef USE_CURVSYS
    exx = grad(ie,0,0,q) * Rs(ie,0,q) + Ne(ie,0,0,q) * Rt(ie,0,q);
    exy = grad(ie,0,1,q) * Rs(ie,1,q) + Ne(ie,0,1,q) * Rt(ie,1,q);
    exz = grad(ie,0,2,q) * Rs(ie,2,q) + Ne(ie,0,2,q) * Rt(ie,2,q);

    eyx = grad(ie,1,0,q) * Rs(ie,0,q) + Ne(ie,1,0,q) * Rt(ie,0,q);
    eyy = grad(ie,1,1,q) * Rs(ie,1,q) + Ne(ie,1,1,q) * Rt(ie,1,q);
    eyz = grad(ie,1,2,q) * Rs(ie,2,q) + Ne(ie,1,2,q) * Rt(ie,2,q);

    ezx = grad(ie,2,0,q) * Rs(ie,0,q) + Ne(ie,2,0,q) * Rt(ie,0,q);
    ezy = grad(ie,2,1,q) * Rs(ie,1,q) + Ne(ie,2,1,q) * Rt(ie,1,q);
    ezz = grad(ie,2,2,q) * Rs(ie,2,q) + Ne(ie,2,2,q) * Rt(ie,2,q);
#else
    exx = Real(0); exy = Real(0); exz = Real(0);
    eyx = Real(0); eyy = Real(0); eyz = Real(0);
    ezx = Real(0); ezy = Real(0); ezz = Real(0);

    for(int p = 0; p < NDIM; p ++) {
        exx += Rs(ie,0*NDIM+p,q) * grad(ie,0,p,q);
        exy += Rs(ie,0*NDIM+p,q) * grad(ie,1,p,q);
        exz += Rs(ie,0*NDIM+p,q) * grad(ie,2,p,q);
        eyx += Rs(ie,1*NDIM+p,q) * grad(ie,0,p,q);
        eyy += Rs(ie,1*NDIM+p,q) * grad(ie,1,p,q);
        eyz += Rs(ie,1*NDIM+p,q) * grad(ie,2,p,q);
        ezx += Rs(ie,2*NDIM+p,q) * grad(ie,0,p,q);
        ezy += Rs(ie,2*NDIM+p,q) * grad(ie,1,p,q);
        ezz += Rs(ie,2*NDIM+p,q) * grad(ie,2,p,q);
    }
    for(int l = 0; l < NDIM; l ++) {
        for(int p = 0; p < NDIM; p ++) {
            int l0 = (l*NDIM + 0) * NDIM + p;
            int l1 = (l*NDIM + 1) * NDIM + p;
            int l2 = (l*NDIM + 2) * NDIM + p;

            exx += Rt(ie,l0,q) * Ne(ie,l,0*NDIM+p,q);
            exy += Rt(ie,l0,q) * Ne(ie,l,1*NDIM+p,q);
            exz += Rt(ie,l0,q) * Ne(ie,l,2*NDIM+p,q);
            eyx += Rt(ie,l1,q) * Ne(ie,l,0*NDIM+p,q);
            eyy += Rt(ie,l1,q) * Ne(ie,l,1*NDIM+p,q);
            eyz += Rt(ie,l1,q) * Ne(ie,l,2*NDIM+p,q);
            ezx += Rt(ie,l2,q) * Ne(ie,l,0*NDIM+p,q);
            ezy += Rt(ie,l2,q) * Ne(ie,l,1*NDIM+p,q);
            ezz += Rt(ie,l2,q) * Ne(ie,l,2*NDIM+p,q);
        }
    }
#endif

    constexpr Real half = 0.5;
    exy = half * (exy + eyx);
    exz = half * (exz + ezx);
    eyz = half * (eyz + ezy);
    eyx = exy;
    ezx = exz;
    ezy = eyz;
}

/**
 * @brief Add the surface-integral contribution from the physical faces of one
 *        PML element to pml_M_rhs. Called once per thread with tidx = q,
 *        striding over the 6*NGLLSF physical-face entries so the work is
 *        spread across the whole block (mirrors the original team-parallel
 *        Kokkos kernel).
 */
__device__ __forceinline__ void add_surface_integral_dev(
    int ispec_abs, int q,
    const Real *__restrict sh_sigma, // shape(NDIM,NDIM,NGLL3PAD), stress in Voigt notation, NGLL3PAD stride
    View<const int,1> pml_phy_elem_lookup,
    View<const int,2> pml_phy_conn,
    View<const int, 2> gll_nodes,
    View<const Real, 2> jacoSFw,
    View<const Real, 3> norm,
    View<const Real,3> Rt,
    View<Real,4> pml_M_rhs
)
{
    int ispec_phy = pml_phy_elem_lookup(ispec_abs);
    if(ispec_phy < 0) return; // not a physical element, skip

    int idx = pml_phy_conn(ispec_phy, q);
    if(idx >=0) {
        int iface = idx / NGLL2;
        int igll2 = idx - iface * NGLL2;
        Real jaco2Dw = jacoSFw(iface, igll2);
        int igll3 = gll_nodes(iface, igll2);
#ifndef USE_CURVSYS
        for(int i = 0; i < NDIM; i ++) {
        for(int j = 0; j < NDIM; j ++) {
            int id = (i * NDIM + j) * NGLL3PAD + igll3; // sh_sigma is NGLL3PAD-strided (padded), not NGLLEM
            Real coef = Rt(ispec_abs,j,igll3) * norm(iface,igll2,j) * jaco2Dw;
            atomicAdd(&pml_M_rhs(ispec_abs,i,j,igll3), sh_sigma[id] * coef);
        }}
#else
        for(int l = 0; l < NDIM; l ++) {
        for(int i = 0; i < NDIM; i ++) {
            Real s = 0.0;
            for(int j = 0; j < NDIM; j ++) {
                int idx = (i*NDIM+j)*NGLL3PAD+igll3; // sh_sigma is NGLL3PAD-strided (padded), not NGLLEM
                for(int k = 0; k < NDIM; k ++) {
                    int idx1 = (l*NDIM + j) * NDIM + k;
                    Real R = Rt(ispec_abs,idx1,igll3);
                    s += sh_sigma[idx] * R * norm(iface,igll2,k);
                }
            }
            atomicAdd(&pml_M_rhs(ispec_abs, l,i, igll3), s * jaco2Dw);
        }}
#endif
    }
}

__device__ __forceinline__ void update_pml_M_and_force_dev(
    int ie,int ie_glob, int q,
    View<Real,4> rhs,
    View<Real,4> rhs_prev,
    View<Real,4> Me,
    View<const Real,4> coef,
    View<const Real,2> jacodet,
    const Real *__restrict wgll_elem,
    Real &tempx, Real &tempy, Real &tempz
)
{
    Real fac = jacodet(ie_glob, q) * wgll_elem[q];

#ifndef USE_CURVSYS
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        Real g_cur = rhs(ie,i,j,q);
        Real g_prev = rhs_prev(ie,i,j,q);
        Me(ie,i,j,q) = coef(ie,0,j,q) * Me(ie,i,j,q) +
                      coef(ie,1,j,q) * g_prev +
                      coef(ie,2,j,q) * g_cur;
        rhs_prev(ie,i,j,q) = g_cur;
    }}

    for(int j = 0; j < NDIM; j ++) {
        tempx += Me(ie,0,j,q) * fac;
        tempy += Me(ie,1,j,q) * fac;
        tempz += Me(ie,2,j,q) * fac;
    }
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        Real g_cur = rhs(ie,l,i,q);
        Real g_prev = rhs_prev(ie,l,i,q);
        Me(ie,l,i,q) = coef(ie,0,l,q) * Me(ie,l,i,q) +
                      coef(ie,1,l,q) * g_prev +
                      coef(ie,2,l,q) * g_cur;
        rhs_prev(ie,l,i,q) = g_cur;
    }}

    for(int l = 0; l < NDIM; l ++) {
        tempx += Me(ie,l,0,q) * fac;
        tempy += Me(ie,l,1,q) * fac;
        tempz += Me(ie,l,2,q) * fac;
    }
#endif
}

} // namespace

/**
 * @brief Assemble the elastic PML internal force. One CUDA block per
 *        element; blockDim.x == gpu::NGLL3PAD with thread q owning GLL point
 *        q throughout, mirroring the layout of compute_internal_force_el's
 *        GPU kernel.
 */
template<typename ConstitutiveModel>
__global__ void compute_pml_force_el_kernel(
    ConstitutiveModel model, // by value: a __global__ reference param would pass a host address
    View<Real,4> pml_grad,
    View<Real,4> pml_grad_prev,
    View<Real,4> pml_mem_N,
    View<Real,4> pml_mem_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<Real,4> pml_M_rhs_prev,
    View<const int,1> pml_phy_elem_lookup,
    View<const int,2> pml_phy_conn,
    View<const int, 2> pml_phy_gll_nodes,
    View<const Real, 2> pml_phy_jacoSFw,
    View<const Real, 3> pml_phy_norm,
    View<const Real,2> jacodet,
    View<const Real,4> pml_BT,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start,
    int offset, int offset_pml,
    const Real *__restrict wgll_elem,
    const Real *__restrict hprimeT
)
{
    // only the two scratch buffers actually needed (matches the original
    // Kokkos scratch_u / scratch_h layout); sh_u is reused below to hold the
    // per-element stress field for the surface-integral step, exactly as the
    // original kernel reuses its single scratch_u buffer for that purpose.
    extern __shared__ Real shmem[];
    auto sh_u = ViewFixed<Real,NDIM,NDIM,NGLL3PAD>(shmem);
    auto sh_hpT = ViewFixed<Real,NGLL,NGLL>(shmem + sh_u.size());

    const int ispec = blockIdx.x + ispec_start;
    const int ispec_abs = ispec - offset_pml;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hpT(r, c) = hprimeT[r * NGLL + c];
    }

    // step 1: update PML memory and evaluate stress at this GLL point;
    // sigma stays in per-thread registers since only this thread's own GLL
    // point needs it until it is copied into shared memory further below.
    // update_pml_N_dev mutates pml_grad_prev/pml_mem_N in place at igll3, so
    // only the real (non-padding) thread that owns igll3 may call it; the
    // padding threads share that same igll3 with the real thread, so a
    // __syncthreads() makes the update visible to them before they read it.
    Real sigma[6];
    if (q < NGLLEM) {
        update_pml_N_dev(ispec_abs, igll3, pml_grad, pml_grad_prev, pml_time_coef, pml_mem_N);
    }

    Real grad0[NDIM][NDIM];
    compute_pml_strain_dev(
        ispec_abs, igll3, pml_mem_N, Rsum, Rtrans, pml_grad,
        grad0[0][0], grad0[0][1], grad0[0][2],
        grad0[1][0], grad0[1][1], grad0[1][2],
        grad0[2][0], grad0[2][1], grad0[2][2]
    );

    model.compute_stress(
        ispec, igll3,
        grad0[0][0], grad0[1][1], grad0[2][2], grad0[1][2], grad0[0][2], grad0[0][1],
        sigma[0], sigma[1], sigma[2], sigma[3], sigma[4], sigma[5]
    );
    __syncthreads();

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;
    const Real* hpT = &sh_hpT(0, 0);

    // step 2: heaviest part, contract stress with shape-function gradients
    Real grad[NDIM][NDIM];

#ifndef USE_CURVSYS
    for(int a = 0; a < NDIM; a ++) {
    for(int b = 0; b < NDIM; b ++) {
        grad[a][b] = Real(0);
    }}
    for(int ic = 0; ic < NDIM; ic ++) {
        if (q < NGLLEM) {
            for(int a = 0; a < NDIM; a ++) {
            for(int b = 0; b < NDIM; b ++) {
                int ii = V[a][b];
                sh_u(a,b,q) = sigma[ii] * pml_BT(ispec_abs, b, ic, igll3);
            }}
        }
        __syncthreads();

        for(int a = 0; a < NDIM; a ++) {
            Real tempx, tempy, tempz;
            detail::compute_dudxi_single<Real>(
                &sh_u(a, 0, 0), &sh_u(a, 1, 0), &sh_u(a, 2, 0),
                hpT, i, j, k, ic,
                tempx, tempy, tempz
            );
            grad[a][0] += tempx;
            grad[a][1] += tempy;
            grad[a][2] += tempz;
        }
        __syncthreads();
    }

    if (q < NGLLEM) {
        for(int a = 0; a < NDIM; a ++) {
            for(int b = 0; b < NDIM; b ++) {
                pml_M_rhs(ispec_abs, a, b, igll3) = -grad[a][b] * Rtrans(ispec_abs, b, igll3);
            }
        }
    }
    Real tempx = 0.0, tempy = 0.0, tempz = 0.0;
    for(int a = 0; a < NDIM; a ++) {
        Real Rt = Rsum(ispec_abs, a, igll3);
        tempx -= grad[0][a] * Rt;
        tempy -= grad[1][a] * Rt;
        tempz -= grad[2][a] * Rt;
    }
#else
    Real fpml[NDIM] = {Real(0), Real(0), Real(0)};
    for(int a = 0; a < NDIM; a ++) {
        for(int ic = 0; ic < NDIM; ic ++) {
        for(int b = 0; b < NDIM; b ++) {
            grad[ic][b] = Real(0);
        }}

        for(int ic = 0; ic < NDIM; ic ++) {
            if (q < NGLLEM) {
                for(int b = 0; b < NDIM; b ++) {
                    int ii = V[a][b];
                    for(int c = 0; c < NDIM; c ++) {
                        sh_u(b,c,q) = sigma[ii] * pml_BT(ispec_abs, c, ic, igll3);
                    }
                }
            }
            __syncthreads();

            Real tempx, tempy, tempz;
            for(int b = 0; b < NDIM; b ++) {
                detail::compute_dudxi_single<Real>(
                    &sh_u(b,0,0), &sh_u(b,1,0), &sh_u(b,2,0),
                    hpT, i, j, k, ic,
                    tempx, tempy, tempz
                );
                grad[0][b] += tempx;
                grad[1][b] += tempy;
                grad[2][b] += tempz;
            }
            __syncthreads();
        }

        Real tempx = 0., tempy = 0., tempz = 0.;
        for(int b = 0; b < NDIM; b ++) {
        for(int c = 0; c < NDIM; c ++) {
            tempx -= grad[b][c] * Rtrans(ispec_abs,(0*NDIM+b)*NDIM+c, igll3);
            tempy -= grad[b][c] * Rtrans(ispec_abs,(1*NDIM+b)*NDIM+c, igll3);
            tempz -= grad[b][c] * Rtrans(ispec_abs,(2*NDIM+b)*NDIM+c, igll3);
        }}
        if (q < NGLLEM) {
            pml_M_rhs(ispec_abs, 0, a, igll3) = tempx;
            pml_M_rhs(ispec_abs, 1, a, igll3) = tempy;
            pml_M_rhs(ispec_abs, 2, a, igll3) = tempz;
        }

        Real fa = Real(0);
        for(int b = 0; b < NDIM; b ++) {
        for(int c = 0; c < NDIM; c ++) {
            fa -= grad[b][c] * Rsum(ispec_abs, (b*NDIM+c), igll3);
        }}
        fpml[a] = fa;
    }
    Real tempx = fpml[0], tempy = fpml[1], tempz = fpml[2];
#endif

    // Save sigma into shared memory, reusing sh_u now that it is done holding
    // the per-stage contraction buffer, so the surface-integral step below
    // can read the full per-element stress field (matches the original
    // kernel's single-scratch-buffer reuse).
    if (q < NGLLEM) {
        for(int ii = 0; ii < NDIM; ii ++) {
        for(int jj = 0; jj < NDIM; jj ++) {
            sh_u(ii,jj,q) = sigma[V[ii][jj]];
        }}
    }
    __syncthreads();

    // Add surface integral contribution to pml_M_rhs (uses the full per-element
    // stress field just saved into sh_u). The striding inside
    // add_surface_integral_dev assumes exactly NGLLEM cooperating threads
    // (residues mod NGLLEM), so padding threads (q >= NGLLEM) must not call
    // it with their own q as tidx or they would double-count via atomicAdd.
    if (q < NGLLEM) {
        add_surface_integral_dev(
            ispec_abs, q, &sh_u(0,0,0),
            pml_phy_elem_lookup,pml_phy_conn, 
            pml_phy_gll_nodes, pml_phy_jacoSFw, pml_phy_norm,
            Rtrans, pml_M_rhs
        );
    }
    __syncthreads();

    if (q < NGLLEM) {
        for(int ii = 0; ii < NDIM; ii ++) {
        for(int jj = 0; jj < NDIM; jj ++) {
            pml_M_rhs(ispec_abs, ii, jj, igll3) /= (jacodet(ielem, igll3) * wgll_elem[igll3]);
        }}

        update_pml_M_and_force_dev(
            ispec_abs, ielem, igll3, pml_M_rhs, pml_M_rhs_prev,
            pml_mem_M, pml_time_coef, jacodet, wgll_elem,
            tempx, tempy, tempz
        );

        const int inode = conn(ispec, igll3);
        bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);

        if(is_on_edge) {
            atomicAdd(&force(inode, 0), tempx);
            atomicAdd(&force(inode, 1), tempy);
            atomicAdd(&force(inode, 2), tempz);
        } 
        else {
            // If the node is not on the edge, we can directly add the force
            // contribution from the volume integral.
            force(inode, 0) += tempx;
            force(inode, 1) += tempy;
            force(inode, 2) += tempz;
        }

    }
}

template<typename ConstitutiveModel>
void compute_pml_force_el_gpu(
    const ConstitutiveModel& model,
    View<Real,4> pml_grad,
    View<Real,4> pml_grad_prev,
    View<Real,4> pml_mem_N,
    View<Real,4> pml_mem_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<Real,4> pml_M_rhs_prev,
    View<const int,1> pml_phy_elem_lookup,
    View<const int,2> pml_phy_conn,
    View<const int, 2> pml_phy_gll_nodes,
    View<const Real, 2> pml_phy_jacoSFw,
    View<const Real, 3> pml_phy_norm,
    View<const Real,2> jacodet,
    View<const Real,4> pml_BT,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, 
    int offset, int offset_pml)
{
    static_assert(NDIM == 3, "compute_pml_force_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    auto stream = (cudaStream_t)(gpu::stream_compute);

    // compute bytes of shared memory needed for sh_hpT and sh_u
    size_t shmem_bytes = sizeof(Real) * (NDIM*NDIM*NGLL3PAD + NGLL*NGLL);

    compute_pml_force_el_kernel<ConstitutiveModel><<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        model, pml_grad, pml_grad_prev, pml_mem_N, pml_mem_M, pml_time_coef,
        Rsum, Rtrans, pml_M_rhs, pml_M_rhs_prev, pml_phy_elem_lookup, pml_phy_conn,
        pml_phy_gll_nodes, pml_phy_jacoSFw, pml_phy_norm, jacodet, pml_BT,
        conn, force, ispec_start, offset, offset_pml,
        libgll::d_wgll_elem.data_handle(),
        libgll::d_hprimeT.data_handle()
    );
}


// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(M) \
    template void compute_pml_force_el_gpu<M>( \
        const M& model, \
        View<Real,4> pml_grad, \
        View<Real,4> pml_grad_prev, \
        View<Real,4> pml_mem_N, \
        View<Real,4> pml_mem_M, \
        View<const Real,4> pml_time_coef, \
        View<const Real,3> Rsum, \
        View<const Real,3> Rtrans, \
        View<Real,4> pml_M_rhs, \
        View<Real,4> pml_M_rhs_prev, \
        View<const int,1> pml_phy_elem_lookup, \
        View<const int,2> pml_phy_conn, \
        View<const int, 2> pml_phy_gll_nodes, \
        View<const Real, 2> pml_phy_jacoSFw, \
        View<const Real, 3> pml_phy_norm, \
        View<const Real,2> jacodet, \
        View<const Real,4> pml_B, \
        View<const int,2>  conn, \
        View<Real,2>       force, \
        int ispec_start, int nspec_used,  \
        int offset, int offset_pml);

INSTANTIATE_MODEL(IsoLinearElastic)
INSTANTIATE_MODEL(AnisoLinearElastic)
INSTANTIATE_MODEL(ViscoElastic)

} // namespace kernels
} // namespace WaveSem3D
