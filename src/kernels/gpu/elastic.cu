#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"
#include "kernels/gpu/mxm.cuh"
#include "kernels/gpu/common.cuh"
#include "kernels/gpu/elastic_pml_n.cuh"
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

// PML N-side helpers, in kernels/gpu/elastic_pml_n.cuh
using pml_el::update_pml_N_dev;
using pml_el::compute_N_rhs;
using pml_el::compute_pml_grad_dev;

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
__global__ void compute_internal_force_from_strain_el_kernel(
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


/**
 * @brief Merged compute_strain_el_kernel + compute_internal_force_from_strain_el_kernel: the
 *        strain of each GLL point is written out as before, and its stress is then
 *        taken from the registers instead of being read back from global memory.
 *
 * One block per element, thread q owns GLL point q throughout. The inverse Jacobian
 * and the integration weight are loaded once, before the first barrier, so their
 * latency hides behind the displacement gather, and are reused by both stages.
 * No launch bounds: on NVIDIA they made the regular kernels slower (nvcc then
 * takes more registers), and the register count without them is spill-free on
 * sm_70 .. sm_90 in both precisions.
 */
template<typename ConstitutiveModel>
__global__ void compute_internal_force_el_kernel(
    ConstitutiveModel model, // by value: a __global__ reference param would pass a host address
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3>       strain,
    View<Real,2>       force,
    int ispec_start, int offset,
    const Real* __restrict hprime,
    const Real* __restrict hprimeT,
    const Real* __restrict wgll3d
)
{
    extern __shared__ Real shmem[];
    auto sh_u   = ViewFixed<Real, 3, NGLL3PAD>(shmem);
    auto sh_hp  = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());
    auto sh_hpT = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size() + sh_hp.size());
    constexpr int NGLL2 = NGLL * NGLL;

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    // elem_lookup is keyed on ispec, see compute_strain_el_kernel
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;
    const int inode = conn(ispec, igll3);

    // per-point geometry, issued before the barrier and kept in registers. J must be
    // indexed with compile-time constants only (unrolled loops) to stay out of local memory
    Real J[NDIM][NDIM];
    #pragma unroll
    for (int a = 0; a < NDIM; ++a)
    #pragma unroll
    for (int n = 0; n < NDIM; ++n) J[a][n] = jacomat(ielem, a, n, igll3);
    const Real weight = jacodet(ielem, igll3) * wgll3d[igll3];

    // ---- strain stage (compute_strain_el_kernel)
    if (q < NGLLEM) {
        for (int d = 0; d < NDIM; ++d) sh_u(d,q) = displ(inode, d);
        if (has_wd) {
            const int ispec_wd = elem_look_up_wd(ispec);
            const int idx = conn_wd(ispec_wd, q);
            if (idx >= 0) {
                // conn_wd stores iface0*NGLLSF + igll2; displ_wd is keyed on the face
                const int iface0 = idx / NGLL2;
                const int igll2  = idx - iface0 * NGLL2;
                for (int d = 0; d < NDIM; ++d) sh_u(d,q) += displ_wd(iface0, igll2, d);
            }
        }
    }
    else {
        for (int d = 0; d < NDIM; ++d) sh_u(d,q) = 0;
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp(r,c)  = hprime[r * NGLL + c];
        sh_hpT(r,c) = hprimeT[r * NGLL + c];
    }
    __syncthreads();

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    Real dudxi[3][3];
    detail::compute_dudxi<Real>(&sh_u(0,0), &sh_u(1,0), &sh_u(2,0),
                                sh_hp.data_handle(), i, j, k, dudxi);

    Real grad0[NDIM][NDIM];
    #pragma unroll
    for (int a = 0; a < NDIM; ++a)
    #pragma unroll
    for (int n = 0; n < NDIM; ++n)
        grad0[a][n] = dudxi[a][0] * J[0][n] + dudxi[a][1] * J[1][n] + dudxi[a][2] * J[2][n];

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

    // ---- force stage (compute_internal_force_from_strain_el_kernel), stress from the registers.
    // Padding threads skip the law, as there: a stateful law would otherwise update
    // the memory variables of point NGLLEM-1 several times.
    Real sxx = 0, syy = 0, szz = 0, syz = 0, sxz = 0, sxy = 0;
    if (q < NGLLEM) {
        model.compute_stress(
            ispec, igll3,
            exx, eyy, ezz, eyz, exz, exy,
            sxx, syy, szz, syz, sxz, sxy
        );
    }

    // every thread must be done reading sh_u before it is overwritten
    __syncthreads();

    Real tempx = 0, tempy = 0, tempz = 0;
    #pragma unroll
    for (int ic = 0; ic < NDIM; ++ic) {
        if (q < NGLLEM) {
            sh_u(0,q) = (sxx * J[ic][0] + sxy * J[ic][1] + sxz * J[ic][2]) * weight;
            sh_u(1,q) = (sxy * J[ic][0] + syy * J[ic][1] + syz * J[ic][2]) * weight;
            sh_u(2,q) = (sxz * J[ic][0] + syz * J[ic][1] + szz * J[ic][2]) * weight;
        }
        __syncthreads();

        Real dx, dy, dz;
        detail::compute_dudxi_single<Real>(&sh_u(0,0), &sh_u(1,0), &sh_u(2,0),
                                           sh_hpT.data_handle(), i, j, k, ic, dx, dy, dz);
        tempx += dx;
        tempy += dy;
        tempz += dz;

        __syncthreads();
    }

    if (q < NGLLEM) {
        const bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 ||
                                 i == 0 || i == NGLL-1);
        if (is_on_edge) {
            atomicAdd(&force(inode, 0), -tempx);
            atomicAdd(&force(inode, 1), -tempy);
            atomicAdd(&force(inode, 2), -tempz);
        }
        else {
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
void compute_internal_force_from_strain_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
{
    static_assert(NDIM == 3, "compute_internal_force_from_strain_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    size_t shmem_bytes = 3 * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    compute_internal_force_from_strain_el_kernel<ConstitutiveModel><<<nspec_used, NGLL3PAD,shmem_bytes,stream>>>(
        model, strain, jacodet, jacomat, conn, force,
        ispec_start, offset, 
        libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle() // 1-D GLL weights wgll[i/j/k]; NOT the per-point d_wgll_elem products
    );
}

// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(M) \
    template void compute_internal_force_from_strain_el_gpu<M>( \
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

/**
 * @brief strain and internal force of the regular elements in one kernel, gpu version.
 *        Same result as compute_strain_el_gpu followed by compute_internal_force_from_strain_el_gpu
 *        (strain is still written); arguments as there.
 */
template<typename ConstitutiveModel>
void compute_internal_force_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3>       strain,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
{
    static_assert(NDIM == 3, "compute_internal_force_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // sh_u[3][NGLL3PAD] + sh_hp + sh_hpT
    const size_t shmem_bytes = (3 * NGLL3PAD + 2 * NGLL * NGLL) * sizeof(Real);

    compute_internal_force_el_kernel<ConstitutiveModel><<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        model, displ, jacodet, jacomat, conn,
        elem_look_up_wd, conn_wd, displ_wd,
        strain, force, ispec_start, offset,
        libgll::d_hprime.data_handle(),
        libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle()
    );
}

#define INSTANTIATE_MODEL(M) \
    template void compute_internal_force_el_gpu<M>( \
    const M& model, \
    View<const Real,2> displ, \
    View<const Real,2> jacodet, \
    View<const Real,4> jacomat, \
    View<const int,2>  conn, \
    View<const int,1>  elem_look_up_wd, \
    View<const int,2>  conn_wd, \
    View<const Real,3> displ_wd, \
    View<Real,3>       strain, \
    View<Real,2>       force, \
    int ispec_start, int nspec_used, int offset);

INSTANTIATE_MODEL(LinearElastic)
INSTANTIATE_MODEL(ViscoElastic)

#undef INSTANTIATE_MODEL




} // namespace kernels
} // namespace WaveSem3D
