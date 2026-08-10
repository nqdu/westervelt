#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"
#include "kernels/gpu/mxm.cuh"
#include "kernels/constituitive.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
using gpu::NGLL3PAD;
using constants::NGLLSF;

namespace 
{

/**
 * @brief update pml memory variable N using grad and grad_prev, then save grad
 *        to grad_prev for next time step. Touches only index (ie, *, *, q),
 *        so each GPU thread can call this independently for its own q.
 */
__device__ __forceinline__ void update_pml_N_dev(
    int ie, int q,
    View<Real,4> grad_prev,
    const Real grad[NDIM][NDIM],
    View<const Real,4> coef0,
    View<Real,4> N
)
{
    const auto coef = ViewFixed<const Real,3,NDIM,NGLL3PAD>(&coef0(ie,0,0,0));
    auto gview = ViewFixed<Real,NDIM,NDIM,NGLL3PAD>(&grad_prev(ie,0,0,0));

#ifndef USE_CURVSYS
    auto Nview = ViewFixed<Real,NDIM,NDIM,NGLL3PAD>(&N(ie,0,0,0));
    for(int i=0;i<NDIM;++i) {
    for(int j=0;j<NDIM;++j) {
        Nview(i,j,q) = coef(0,j,q) * Nview(i,j,q) +
                      coef(1,j,q) * gview(i,j,q) +
                      coef(2,j,q) * grad[i][j];
        gview(i,j,q) = grad[i][j];
    }}
#else
    auto Nview = ViewFixed<Real,NDIM,NDIM*NDIM,NGLL3PAD>(&N(ie,0,0,0));
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        int idx = i*NDIM + j;
        Nview(l,idx,q) =  coef(0,l,q) * Nview(l,idx,q) +
                         coef(1,l,q) * gview(i,j,q) +
                         coef(2,l,q) * grad[i][j];
    }}}
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        gview(i,j,q) = grad[i][j];
    }}
#endif
}

__device__ __forceinline__ void compute_pml_grad_dev(
    int ie, int q,
    View<Real,4> Ne,
    const Real* __restrict Rs,   // staged sh_Rs: row-major [comp][q], NGLL3PAD stride
    const Real* __restrict Rt,   // staged sh_Rt: row-major [comp][q], NGLL3PAD stride
    View<Real,4> grad,
    Real grad0[NDIM][NDIM]
)
{
#ifndef USE_CURVSYS
    grad0[0][0] = grad(ie,0,0,q) * Rs[0*NGLL3PAD+q] + Ne(ie,0,0,q) * Rt[0*NGLL3PAD+q];
    grad0[0][1] = grad(ie,0,1,q) * Rs[1*NGLL3PAD+q] + Ne(ie,0,1,q) * Rt[1*NGLL3PAD+q];
    grad0[0][2] = grad(ie,0,2,q) * Rs[2*NGLL3PAD+q] + Ne(ie,0,2,q) * Rt[2*NGLL3PAD+q];

    grad0[1][0] = grad(ie,1,0,q) * Rs[0*NGLL3PAD+q] + Ne(ie,1,0,q) * Rt[0*NGLL3PAD+q];
    grad0[1][1] = grad(ie,1,1,q) * Rs[1*NGLL3PAD+q] + Ne(ie,1,1,q) * Rt[1*NGLL3PAD+q];
    grad0[1][2] = grad(ie,1,2,q) * Rs[2*NGLL3PAD+q] + Ne(ie,1,2,q) * Rt[2*NGLL3PAD+q];

    grad0[2][0] = grad(ie,2,0,q) * Rs[0*NGLL3PAD+q] + Ne(ie,2,0,q) * Rt[0*NGLL3PAD+q];
    grad0[2][1] = grad(ie,2,1,q) * Rs[1*NGLL3PAD+q] + Ne(ie,2,1,q) * Rt[1*NGLL3PAD+q];
    grad0[2][2] = grad(ie,2,2,q) * Rs[2*NGLL3PAD+q] + Ne(ie,2,2,q) * Rt[2*NGLL3PAD+q];
#else
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        grad0[i][j] = Real(0);

        for(int l = 0; l < NDIM; l ++) {
            grad0[i][j] += Rs[(i*NDIM + l) * NGLL3PAD + q] * grad(ie,j,l,q);
            for(int p = 0; p < NDIM; p ++) {
                int l0 = (l*NDIM + i) * NDIM + p;
                grad0[i][j] += Rt[l0*NGLL3PAD+q] * Ne(ie,l,j*NDIM+p,q);
            }
        }
    }}


    // for(int p = 0; p < NDIM; p ++) {
    //     grad0[0][0] += Rs[(0*NDIM+p)*NGLL3PAD+q] * grad(ie,0,p,q);
    //     grad0[0][1] += Rs[(0*NDIM+p)*NGLL3PAD+q] * grad(ie,1,p,q);
    //     grad0[0][2] += Rs[(0*NDIM+p)*NGLL3PAD+q] * grad(ie,2,p,q);
    //     grad0[1][0] += Rs[(1*NDIM+p)*NGLL3PAD+q] * grad(ie,0,p,q);
    //     grad0[1][1] += Rs[(1*NDIM+p)*NGLL3PAD+q] * grad(ie,1,p,q);
    //     grad0[1][2] += Rs[(1*NDIM+p)*NGLL3PAD+q] * grad(ie,2,p,q);
    //     grad0[2][0] += Rs[(2*NDIM+p)*NGLL3PAD+q] * grad(ie,0,p,q);
    //     grad0[2][1] += Rs[(2*NDIM+p)*NGLL3PAD+q] * grad(ie,1,p,q);
    //     grad0[2][2] += Rs[(2*NDIM+p)*NGLL3PAD+q] * grad(ie,2,p,q);
    // }
    // for(int l = 0; l < NDIM; l ++) {
    //     for(int p = 0; p < NDIM; p ++) {
    //         int l0 = (l*NDIM + 0) * NDIM + p;
    //         int l1 = (l*NDIM + 1) * NDIM + p;
    //         int l2 = (l*NDIM + 2) * NDIM + p;

    //         grad0[0][0] += Rt[l0*NGLL3PAD+q] * Ne(ie,l,0*NDIM+p,q);
    //         grad0[0][1] += Rt[l0*NGLL3PAD+q] * Ne(ie,l,1*NDIM+p,q);
    //         grad0[0][2] += Rt[l0*NGLL3PAD+q] * Ne(ie,l,2*NDIM+p,q);
    //         grad0[1][0] += Rt[l1*NGLL3PAD+q] * Ne(ie,l,0*NDIM+p,q);
    //         grad0[1][1] += Rt[l1*NGLL3PAD+q] * Ne(ie,l,1*NDIM+p,q);
    //         grad0[1][2] += Rt[l1*NGLL3PAD+q] * Ne(ie,l,2*NDIM+p,q);
    //         grad0[2][0] += Rt[l2*NGLL3PAD+q] * Ne(ie,l,0*NDIM+p,q);
    //         grad0[2][1] += Rt[l2*NGLL3PAD+q] * Ne(ie,l,1*NDIM+p,q);
    //         grad0[2][2] += Rt[l2*NGLL3PAD+q] * Ne(ie,l,2*NDIM+p,q);
    //     }
    // }
#endif
}


/**
 * @brief Compute symmetric strain tensor (Voigt form) at every GLL point.
 * One CUDA block handles one element; blockDim.x == gpu::NGLL3PAD threads,
 * of which only the first NGLLEM participate (the rest are padding).
 */
template<bool PML>
__global__ void compute_strain_el_kernel(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,3> displ_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> strain,
    View<Real,4> pml_grad,
    View<Real,4> pml_mem_N,
    int ispec_start,int offset, int offset_pml,
    const Real* __restrict hprime)
{
    // shared memory buffers for displacements and hprime
    extern __shared__ Real shmem[];
    auto sh_u = ViewFixed<Real, 3, NGLL3PAD>(shmem);
    auto sh_hp = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());
    constexpr int NGLL2 = NGLL * NGLL;

    const int ispec = blockIdx.x + ispec_start;
    const int ispec_pml = ispec - offset_pml;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ielem) >= 0;

    // fill shared memory with displacements at every GLL point of this element
    if (q < NGLLEM) {
        const int inode = conn(ispec, q);
        for (int d = 0; d < NDIM; ++d) {
            sh_u(d,q) = displ(inode, d);
        }

        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ielem);
            const int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                for(int d = 0; d < NDIM; ++d) {
                    sh_u(d,q) += displ_wd(ispec_wd, igll2, d);
                }
            }
        }
    }
    else {
        for (int d = 0; d < NDIM; ++d) {
            sh_u(d,q) = 0;
        }
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp(r,c) = hprime[r * NGLL + c];
    }
    __syncthreads();

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    Real dudxi[3][3];

    detail::compute_dudxi<Real>(
        &sh_u(0,0), &sh_u(1,0), &sh_u(2,0), 
        sh_hp.data_handle(), 
        i, j, k, dudxi
    );

    Real grad0[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a) {
        for(int n = 0; n < NDIM; ++n) {
            grad0[a][n] = dudxi[a][0] * jacomat(ielem, 0, n, igll3) + 
                          dudxi[a][1] * jacomat(ielem, 1, n, igll3) + 
                          dudxi[a][2] * jacomat(ielem, 2, n, igll3);
        }
    }

    if constexpr (PML){
        if(q < NGLLEM) {

            // update pml memory variable N using grad and grad_prev, then save grad to grad_prev for next time step
            update_pml_N_dev(ispec_pml, q, pml_grad, grad0, pml_time_coef, pml_mem_N);

            // compute strain at every GLL point
            compute_pml_grad_dev(
                ispec_pml, q, pml_mem_N, 
                &Rsum(ispec_pml,0,0), &Rtrans(ispec_pml,0,0),
                pml_grad, grad0
            );
        }
    }

    // store strain in Voigt form at every GLL point
    if (q < NGLLEM) {
        constexpr Real half = 0.5;
        auto st = ViewFixed<Real,6,NGLL3PAD>(&strain(ispec, 0, 0));
        st(0, q) = grad0[0][0];
        st(1, q) = grad0[1][1];
        st(2, q) = grad0[2][2];
        st(3, q) = half * (grad0[1][2] + grad0[2][1]);
        st(4, q) = half * (grad0[0][2] + grad0[2][0]);
        st(5, q) = half * (grad0[0][1] + grad0[1][0]);
    }
}


/**
 * @brief Compute elastic internal force at GLL points and scatter to nodes.
 * One block per element; thread q owns GLL point q throughout the kernel and
 * accumulates tempx/tempy/tempz in registers across the three NDIM stages.
 */
template<typename ConstitutiveModel>
__global__ void compute_internal_force_el_kernel(
    ConstitutiveModel model, // by value: a __global__ reference param would pass a host address
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int offset,
    const Real* __restrict hprimeT,
    const Real* __restrict wgll3d
)
{
    // only the two scratch buffers actually needed (matches the original
    // Kokkos scratch_u / scratch_h layout); the stress components stay in
    // per-thread registers since each thread only ever needs its own GLL
    // point's stress.
    extern __shared__ Real shmem[];
    auto sh_u = ViewFixed<Real, 3, NGLL3PAD>(shmem);
    auto sh_hpT = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());
    constexpr int NGLL2 = NGLL * NGLL;

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    Real exx = strain(ispec, 0, igll3);
    Real eyy = strain(ispec, 1, igll3);
    Real ezz = strain(ispec, 2, igll3);
    Real eyz = strain(ispec, 3, igll3);
    Real exz = strain(ispec, 4, igll3);
    Real exy = strain(ispec, 5, igll3);
    Real sxx, syy, szz, syz, sxz, sxy;

    model.compute_stress(
        ispec, igll3,
        exx, eyy, ezz, eyz, exz, exy,
        sxx, syy, szz, syz, sxz, sxy
    );

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;
    const int inode = conn(ispec, igll3);

    // fill sh_hp with hprime_wgllT for this element
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hpT(r,c) = hprimeT[r * NGLL + c];
    }

    Real tempx = 0, tempy = 0, tempz = 0;
    Real weight = jacodet(ielem, igll3) * wgll3d[igll3];

    for (int ic = 0; ic < NDIM; ++ic) {
        const Real j0x = jacomat(ielem, ic, 0, igll3);
        const Real j0y = jacomat(ielem, ic, 1, igll3);
        const Real j0z = jacomat(ielem, ic, 2, igll3);

        if (q < NGLLEM) {
            sh_u(0,q) = (sxx * j0x + sxy * j0y + sxz * j0z) * weight;
            sh_u(1,q) = (sxy * j0x + syy * j0y + syz * j0z) * weight;
            sh_u(2,q) = (sxz * j0x + syz * j0y + szz * j0z) * weight;
        }
        __syncthreads();

        Real dx, dy, dz;
        detail::compute_dudxi_single<Real>(
            &sh_u(0,0), &sh_u(1,0), &sh_u(2,0), sh_hpT.data_handle(), i, j, k, ic, dx, dy, dz
        );
        tempx += dx;
        tempy += dy;
        tempz += dz;

        __syncthreads();
    }

    if (q < NGLLEM) {
        bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);

        if(is_on_edge) {
            // if this GLL point is on the edge of the element, we need to use
            // atomicAdd to avoid race conditions with neighboring elements
            atomicAdd(&force(inode, 0), -tempx);
            atomicAdd(&force(inode, 1), -tempy);
            atomicAdd(&force(inode, 2), -tempz);
        }
        else {
            // if this GLL point is not on the edge of the element, we can safely
            // write to the force array without atomic operations
            force(inode, 0) -= tempx;
            force(inode, 1) -= tempy;
            force(inode, 2) -= tempz;
        }
    }
}

} // namespace 


template<bool PML>
void compute_strain_el_gpu(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const int,1> elem_look_up_wd,
                       View<const int,2> conn_wd,
                       View<const Real,3> displ_wd,
                       View<const Real,4> pml_time_coef,
                       View<const Real,3> Rsum,
                       View<const Real,3> Rtrans,
                       View<Real,3> strain,
                       View<Real,4> pml_grad,
                       View<Real,4> pml_mem_N,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml
)
{

    if (nspec_used <= 0) return;

    auto stream = (cudaStream_t)(gpu::stream_compute);


    // compute bytes of shared memory needed for sh_u[3][NGLL3PAD] + sh_hp[NGLL][NGLL]
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    compute_strain_el_kernel<PML><<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        displ, jacomat, conn, 
        elem_look_up_wd, conn_wd, displ_wd, 
        pml_time_coef, Rsum, Rtrans, strain, pml_grad, pml_mem_N,
        ispec_start, offset, offset_pml,
        libgll::d_hprime.data_handle()
    );
}


template<typename ConstitutiveModel>
void compute_internal_force_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
{
    static_assert(NDIM == 3, "compute_internal_force_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    auto stream = (cudaStream_t)(gpu::stream_compute);

    size_t shmem_bytes = 3 * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    compute_internal_force_el_kernel<ConstitutiveModel><<<nspec_used, NGLL3PAD,shmem_bytes,stream>>>(
        model, strain, jacodet, jacomat, conn, force,
        ispec_start, offset, 
        libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle() // 1-D GLL weights wgll[i/j/k]; NOT the per-point d_wgll_elem products
    );
}

// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(M) \
    template void compute_internal_force_el_gpu<M>( \
    const M& model, \
    View<const Real,3> strain, \
    View<const Real,2> jacodet, \
    View<const Real,4> jacomat, \
    View<const int,2>  conn, \
    View<Real,2>       force, \
    int ispec_start, int nspec_used, int offset);

INSTANTIATE_MODEL(IsoLinearElastic)
INSTANTIATE_MODEL(AnisoLinearElastic)
INSTANTIATE_MODEL(ViscoElastic)

#undef INSTANTIATE_MODEL

#define INSTANTIATE_PML(P) \
    template void compute_strain_el_gpu<P>( \
        View<const Real,2> displ, \
        View<const Real,4> jacomat, \
        View<const int,2>  conn, \
        View<const int,1> elem_look_up_wd, \
        View<const int,2> conn_wd, \
        View<const Real,3> displ_wd, \
        View<const Real,4> pml_time_coef, \
        View<const Real,3> Rsum, \
        View<const Real,3> Rtrans, \
        View<Real,3> strain, \
        View<Real,4> pml_grad, \
        View<Real,4> pml_mem_N, \
        int ispec_start,int nspec_used,int offset,int offset_pml);
INSTANTIATE_PML(false)
INSTANTIATE_PML(true)

} // namespace kernels
} // namespace WaveSem3D
