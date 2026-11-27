#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"
#include "kernels/gpu/mxm.cuh"
#include "kernels/gpu/common.cuh"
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

#ifndef WSEM_USE_CURVSYS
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

/**
 * @brief RK counterpart of update_pml_N_dev: only evaluate dN/dt = -beta*N + du/dx
 *
 * The RK integrator advances N itself, so the persistent previous-gradient
 * buffer is not touched on this path. Touches only index (ie, *, *, q), so each
 * GPU thread can call this independently for its own q.
 * @param ie element-local index in the PML region
 * @param q GLL point index
 * @param grad current displacement gradient du_i/dx_j, shape(NDIM,NDIM)
 * @param coef0 PML time coefficients, shape(nspec_abs,3,NDIM,NGLL3PAD)
 * @param N PML memory tensor, shape(nspec_abs,NDIM,NDIM(^2),NGLL3PAD)
 * @param N_rhs [out] right-hand side of the memory-tensor ODE, same shape as N
 */
__device__ __forceinline__ void compute_N_rhs(
    int ie, int q,
    const Real grad[NDIM][NDIM],
    View<const Real,4> coef0,
    View<const Real,4> N,
    View<Real,4> N_rhs
)
{
    const auto coef = ViewFixed<const Real,NDIM,NGLL3PAD>(&coef0(ie,0,0,0));

#ifndef WSEM_USE_CURVSYS
    // dN{ij} = -beta_j N{ij} + u_{i,j}
    // beta_j = coef(ie,0,j,q)
    // N/N_rhs are shape(nspec_abs,NDIM,NDIM,N) here: the slab views must carry that
    // middle extent, not the curvilinear NDIM*NDIM one, or row i lands on element
    // ie + i's slab instead of its own
    auto Nview = ViewFixed<const Real,NDIM,NDIM,NGLL3PAD>(&N(ie,0,0,0));
    auto N_rhs_view = ViewFixed<Real,NDIM,NDIM,NGLL3PAD>(&N_rhs(ie,0,0,0));
    for(int i=0;i<NDIM;++i) {
    for(int j=0;j<NDIM;++j) {
        N_rhs_view(i,j,q) = -coef(j,q) * Nview(i,j,q) + grad[i][j];
    }}
#else
    // dN(l,i,j.:) = -beta(l,i,j) * N(l,i,j) + u_{i,j}
    auto Nview = ViewFixed<const Real,NDIM,NDIM*NDIM,NGLL3PAD>(&N(ie,0,0,0));
    auto N_rhs_view = ViewFixed<Real,NDIM,NDIM*NDIM,NGLL3PAD>(&N_rhs(ie,0,0,0));
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        for(int j = 0; j < NDIM; j ++) {
            int idx = i*NDIM + j;
            N_rhs_view(l,idx,q) = -coef(l,q) * Nview(l,idx,q) + grad[i][j];
        }
    }}
#endif
}

/**
 * @brief apply the stretched-coordinate transform to the gradient: grad0 = Rsum*du/dx + Rtrans*N
 *
 * grad0 carries the current du/dx in and the stretched gradient out. The
 * instantaneous term must come from that in-register value, never from the
 * persistent pml_grad: pml_grad only holds the previous step's du/dx for the
 * Newmark recurrence and is not written at all on the RK path.
 * @param ie element-local index in the PML region
 * @param q GLL point index
 * @param Ne PML memory tensor, shape(nspec_abs,NDIM,NDIM(^2),NGLL3PAD)
 * @param Rs staged Rsum, row-major [comp][q] with NGLL3PAD stride
 * @param Rt staged Rtrans, row-major [comp][q] with NGLL3PAD stride
 * @param grad0 [in/out] current displacement gradient on entry, stretched gradient on exit
 */
__device__ __forceinline__ void compute_pml_grad_dev(
    int ie, int q,
    View<Real,4> Ne,
    const Real* __restrict Rs,   // staged sh_Rs: row-major [comp][q], NGLL3PAD stride
    const Real* __restrict Rt,   // staged sh_Rt: row-major [comp][q], NGLL3PAD stride
    Real grad0[NDIM][NDIM]
)
{
    // every output component reads the whole input tensor, so snapshot it before
    // the first write to grad0 clobbers an entry still needed further down
    Real G[NDIM][NDIM];
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        G[i][j] = grad0[i][j];
    }}

#ifndef WSEM_USE_CURVSYS
    grad0[0][0] = G[0][0] * Rs[0*NGLL3PAD+q] + Ne(ie,0,0,q) * Rt[0*NGLL3PAD+q];
    grad0[0][1] = G[0][1] * Rs[1*NGLL3PAD+q] + Ne(ie,0,1,q) * Rt[1*NGLL3PAD+q];
    grad0[0][2] = G[0][2] * Rs[2*NGLL3PAD+q] + Ne(ie,0,2,q) * Rt[2*NGLL3PAD+q];

    grad0[1][0] = G[1][0] * Rs[0*NGLL3PAD+q] + Ne(ie,1,0,q) * Rt[0*NGLL3PAD+q];
    grad0[1][1] = G[1][1] * Rs[1*NGLL3PAD+q] + Ne(ie,1,1,q) * Rt[1*NGLL3PAD+q];
    grad0[1][2] = G[1][2] * Rs[2*NGLL3PAD+q] + Ne(ie,1,2,q) * Rt[2*NGLL3PAD+q];

    grad0[2][0] = G[2][0] * Rs[0*NGLL3PAD+q] + Ne(ie,2,0,q) * Rt[0*NGLL3PAD+q];
    grad0[2][1] = G[2][1] * Rs[1*NGLL3PAD+q] + Ne(ie,2,1,q) * Rt[1*NGLL3PAD+q];
    grad0[2][2] = G[2][2] * Rs[2*NGLL3PAD+q] + Ne(ie,2,2,q) * Rt[2*NGLL3PAD+q];
#else
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        grad0[i][j] = Real(0);

        for(int l = 0; l < NDIM; l ++) {
            grad0[i][j] += Rs[(i*NDIM + l) * NGLL3PAD + q] * G[j][l];
            for(int p = 0; p < NDIM; p ++) {
                int l0 = (l*NDIM + i) * NDIM + p;
                grad0[i][j] += Rt[l0*NGLL3PAD+q] * Ne(ie,l,j*NDIM+p,q);
            }
        }
    }}
#endif
}

/**
 * @brief Compute symmetric strain tensor (Voigt form) at every GLL point.
 * One GPU block handles one element; blockDim.x == gpu::NGLL3PAD threads,
 * of which only the first NGLLEM participate (the rest are padding).
 */
__global__ void compute_strain_el_kernel(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3> strain,
    int ispec_start,int offset,
    const Real* __restrict hprime)
{
    // shared memory buffers for displacements and hprime
    extern __shared__ Real shmem[];
    auto sh_u = ViewFixed<Real, 3, NGLL3PAD>(shmem);
    auto sh_hp = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());
    constexpr int NGLL2 = NGLL * NGLL;

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    // elem_lookup is sized nspec and keyed on ispec = ielem - offset, not on ielem
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;

    // fill shared memory with displacements at every GLL point of this element
    if (q < NGLLEM) {
        const int inode = conn(ispec, q);
        for (int d = 0; d < NDIM; ++d) {
            sh_u(d,q) = displ(inode, d);
        }

        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ispec);
            const int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
                // displ_wd is shape(nfaces,NGLLSF,ncomp): keyed on the face encoded
                // in conn_wd, not on ispec_wd
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                for(int d = 0; d < NDIM; ++d) {
                    sh_u(d,q) += displ_wd(iface0, igll2, d);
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
 * @brief Compute symmetric strain tensor (Voigt form) at every GLL point.
 * One GPU block handles one element; blockDim.x == gpu::NGLL3PAD threads,
 * of which only the first NGLLEM participate (the rest are padding).
 */
__global__ void compute_pml_strain_el_kernel(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> strain,
    View<Real,4> pml_grad,
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    int ispec_start,int offset, int offset_pml,
    const bool is_rk,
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
    // fill shared memory with displacements at every GLL point of this element
    if (q < NGLLEM) {
        const int inode = conn(ispec, q);
        for (int d = 0; d < NDIM; ++d) {
            sh_u(d,q) = displ(inode, d);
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

    if(q < NGLLEM) {
        if (!is_rk) {
            // update pml memory variable N using grad and grad_prev, then save grad to grad_prev for next time step
            update_pml_N_dev(ispec_pml, q, pml_grad, grad0, pml_time_coef, pml_N);
        }
        else {
            // compute the right hand side of the PML memory variable N, then compute the symmetrised strain from the updated N
            compute_N_rhs(ispec_pml, q, grad0, pml_time_coef, pml_N, pml_N_rhs);
        }

        // compute strain at every GLL point
        compute_pml_grad_dev(
            ispec_pml, q, pml_N,
            &Rsum(ispec_pml,0,0), &Rtrans(ispec_pml,0,0),
            grad0
        );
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
    Real sxx = 0, syy = 0, szz = 0, syz = 0, sxz = 0, sxy = 0;

    // Padding threads (q >= NGLLEM) clamp onto igll3 = NGLLEM-1, so letting them run a
    // stateful law would apply its memory-variable update several times to that one
    // point. Skip them outright: every consumer of the stress below is already behind
    // the same q < NGLLEM guard, so their sigma was never used anyway.
    if (q < NGLLEM) {
        model.compute_stress(
            ispec, igll3,
            exx, eyy, ezz, eyz, exz, exy,
            sxx, syy, szz, syz, sxz, sxy
        );
    }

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


/**
 * @brief compute the symmetric strain tensor (Voigt form) at every GLL point of the regular elements, gpu version
 * @param displ displacement at every node, shape(ndof,NDIM)
 * @param jacomat jacobian matrix, shape(nspec,NDIM,NDIM,NGLL3PAD); jacomat(a,b) = d xi_a / d x_b
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param elem_look_up_wd weak-discontinuity element lookup, shape(nspec)
 * @param conn_wd weak-discontinuity connectivity, shape(nspec_wd,NGLL3PAD)
 * @param displ_wd weak-discontinuity displacement jump, shape(nfaces,NGLLSF,NDIM)
 * @param strain [out] strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param ispec_start first element index handled by this grid
 * @param nspec_used number of elements to process
 * @param offset element offset (ispec + offset = global element index)
 */
void compute_strain_el_gpu(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const int,1> elem_look_up_wd,
                       View<const int,2> conn_wd,
                       View<const Real,3> displ_wd,
                       View<Real,3> strain,
                       int ispec_start, int nspec_used,
                       int offset
)
{

    if (nspec_used <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;


    // compute bytes of shared memory needed for sh_u[3][NGLL3PAD] + sh_hp[NGLL][NGLL]
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    compute_strain_el_kernel<<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        displ, jacomat, conn, 
        elem_look_up_wd, conn_wd, displ_wd, 
        strain,
        ispec_start, offset,
        libgll::d_hprime.data_handle()
    );
}

/**
 * @brief compute the symmetric strain tensor (Voigt form) at every GLL point of the PML elements, gpu version
 *
 * Also advances the PML memory tensor N (Newmark recurrence or its RK
 * right-hand side, depending on is_rk) at each GLL point en route.
 * @param displ displacement at every node, shape(ndof,NDIM)
 * @param jacomat jacobian matrix, shape(nspec,NDIM,NDIM,NGLL3PAD); jacomat(a,b) = d xi_a / d x_b
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param pml_time_coef PML time coefficients, shape(nspec_pml,3,NDIM,NGLL3PAD)
 * @param Rsum instantaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD)
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLL3PAD)
 * @param strain [out] strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param pml_grad previous displacement gradient, shape(nspec_pml,NDIM,NDIM,NGLL3PAD)
 * @param pml_N PML memory tensor, shape(nspec_pml,NDIM,NDIM(^2),NGLL3PAD)
 * @param pml_N_rhs RK right-hand side buffer for N, shape(nspec_pml,NDIM,NDIM(^2),NGLL3PAD)
 * @param ispec_start first element index handled by this grid
 * @param nspec_used number of elements to process
 * @param offset element offset (ispec + offset = global element index)
 * @param offset_pml PML region offset (ispec - offset_pml = element-local PML index)
 * @param is_rk true under the RK integrator (only the N right-hand side is computed)
 */
void compute_pml_strain_el_gpu(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const Real,4> pml_time_coef,
                       View<const Real,3> Rsum,
                       View<const Real,3> Rtrans,
                       View<Real,3> strain,
                       View<Real,4> pml_grad,
                       View<Real,4> pml_N,
                       View<Real,4> pml_N_rhs,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml,
                       const bool is_rk)
{
    if (nspec_used <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // compute bytes of shared memory needed for sh_u[3][NGLL3PAD] + sh_hp[NGLL][NGLL]
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    compute_pml_strain_el_kernel<<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        displ, jacomat, conn, 
        pml_time_coef, Rsum, Rtrans, strain, pml_grad, pml_N, pml_N_rhs,
        ispec_start, offset, offset_pml, is_rk,
        libgll::d_hprime.data_handle()
    );
}


/**
 * @brief compute the elastic internal force at each dof, gpu version
 * @tparam ConstitutiveModel constitutive law providing compute_stress(...)
 * @param model constitutive model instance (LinearElastic or ViscoElastic)
 * @param strain strain in Voigt form, shape(nspec,6,NGLL3PAD)
 * @param jacodet jacobian determinant, shape(nspec,NGLL3PAD)
 * @param jacomat jacobian matrix, shape(nspec,NDIM,NDIM,NGLL3PAD); jacomat(a,b) = d xi_a / d x_b
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param force [in/out] internal force at every node, shape(ndof,NDIM), accumulated into
 * @param ispec_start first element index handled by this grid
 * @param nspec_used number of elements to process
 * @param offset element offset (ispec + offset = global element index)
 */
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

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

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

INSTANTIATE_MODEL(LinearElastic)
INSTANTIATE_MODEL(ViscoElastic)

#undef INSTANTIATE_MODEL


} // namespace kernels
} // namespace WaveSem3D
