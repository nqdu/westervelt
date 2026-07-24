#include "share/quadrature/libgll.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/gpu/mxm.cuh"
#include "kernels/gpu/common.cuh"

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
 * @brief update PML N. dN_i /dt = -beta_i N_i + grad_i, or d N_{li} / dt = -b_l N_{li} + grad_{i} for curvilinear system.
 * @param ie current element index
 * @param q current quadrature point index
 * @param grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)
 * @param grad_prev previous gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)
 * @param coef convolution coefficients for PML, shape(nspec_pml,3,NDIM,NGLLEM)
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 */
__device__ __forceinline__ void
update_pml_N(
    int ie, int q,
    View<Real,3> grad,
    View<Real,3> grad_prev,
    View<const Real,4> coef,
    View<Real,3> N
)
{
#ifndef USE_CURVSYS
    for(int i=0;i<NDIM;++i) {
        N(ie,i,q) = coef(ie,0,i,q) * N(ie,i,q) +
                    coef(ie,1,i,q) * grad_prev(ie,i,q) +
                    coef(ie,2,i,q) * grad(ie,i,q);
        grad_prev(ie,i,q) = grad(ie,i,q);
    }
#else 
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N(ie,idx,q) = coef(ie,0,l,q) * N(ie,idx,q) +
                    coef(ie,1,l,q) * grad_prev(ie,i,q) +
                    coef(ie,2,l,q) * grad(ie,i,q);
    }}
    for(int i = 0; i < NDIM; i ++) {
        grad_prev(ie,i,q) = grad(ie,i,q);
    }
#endif
}

/**
 * @brief compute displacement in PML. u_i = 1/rho (Rsum_i grad_i + Rtrans_i N_i) for cartesian system, or u_{i} = 1/rho (Rsum_{ij} grad_j + \sum_l Rtrans_{lij} N_{lj}) for curvilinear system.
 * 
 * @param ie current element index
 * @param q current quadrature point index
 * @param xrho current density at the quadrature point, shape(nspec_pml,NGLLEM)
 * @param grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)
 * @param Rsum instaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLLEM) 
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLLEM)
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param ux/y/z displacement in PML, output
 */
__device__ __forceinline__ void
compute_pml_displ(
    int ie,int q,
    const Real rhoinv,
    View<const Real,3> grad,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,3> N,
    Real &ux, Real &uy, Real &uz
)
{
#ifndef USE_CURVSYS
    ux = Rsum(ie,0,q) * grad(ie,0,q) + Rtrans(ie,0,q) * N(ie,0,q);
    uy = Rsum(ie,1,q) * grad(ie,1,q) + Rtrans(ie,1,q) * N(ie,1,q);
    uz = Rsum(ie,2,q) * grad(ie,2,q) + Rtrans(ie,2,q) * N(ie,2,q);
#else
    ux = 0; uy = 0; uz = 0;
    for(int j = 0; j < NDIM; j ++) {
        ux += Rsum(ie,0*NDIM+j,q) * grad(ie,j,q);
        uy += Rsum(ie,1*NDIM+j,q) * grad(ie,j,q);
        uz += Rsum(ie,2*NDIM+j,q) * grad(ie,j,q);
    }
    // NOTE: the DEVICE Rtrans is padded to NGLL3PAD on its last axis (see
    // gpu_init.cpp), so this reinterpret must stride by NGLL3PAD, not NGLLEM,
    // or every (l,i,j)>0 slice reads the wrong element. (The CPU array is
    // unpadded, so the host version of this kernel correctly uses NGLLEM.)
    auto Rt = ViewFixed<const Real,NDIM,NDIM,NDIM,NGLL3PAD>(&Rtrans(ie,0,0));
    for(int l = 0; l < NDIM; l ++) {
        for(int j = 0; j < NDIM; j ++) {
            ux += Rt(l,0,j,q) * N(ie,l*NDIM+j,q);
            uy += Rt(l,1,j,q) * N(ie,l*NDIM+j,q);
            uz += Rt(l,2,j,q) * N(ie,l*NDIM+j,q);
        }
    }
#endif

    // multiply by 1/rho
    ux *= rhoinv;
    uy *= rhoinv;
    uz *= rhoinv;
}

__device__ __forceinline__ void
update_pml_M_and_force(
    int ispec_abs,int ie_glob,int q, 
    const Real fac,
    View<Real,3> rhs,
    View<Real,3> rhs_prev,
    View<Real,3> Me,
    const View<const Real,4> coef,
    Real &temp)
{
    for(int i = 0; i < NDIM; i ++) {
        Real g_cur = rhs(ispec_abs,i,q);
        Real g_prev = rhs_prev(ispec_abs,i,q);
        Me(ispec_abs,i,q) = coef(ispec_abs,0,i,q) * Me(ispec_abs,i,q) +
                            coef(ispec_abs,1,i,q) * g_prev +
                            coef(ispec_abs,2,i,q) * g_cur;
        rhs_prev(ispec_abs,i,q) = g_cur;
    }
    temp += fac * (Me(ispec_abs,0,q) + Me(ispec_abs,1,q) + Me(ispec_abs,2,q));
}


__global__ void 
compute_pml_force_ac_gpu_kernel(
    View<const Real,2> xrho,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    const Real* __restrict__ wgll3d,
    const Real* __restrict__ hprimeT,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_chi_grad_prev,
    View<Real,3> pml_mem_N,
    View<Real,3> pml_mem_M,
    View<Real,3> pml_M_rhs,
    View<Real,3> pml_M_rhs_prev,
    View<Real,1>       force,
    int ispec_start,
    int offset, int offset_pml)
{
    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int ispec_pml = ispec - offset_pml;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const Real xrhoinv = 1.0 / xrho(ielem, igll3);
    int k = igll3 / NGLL2;
    int ij = igll3  - k * NGLL2;
    int j = ij / NGLL;
    int i = ij - j * NGLL;

    extern __shared__ Real shmem[];
    auto sh_force = ViewFixed<Real, NDIM, NGLL3PAD>(shmem);
    auto sh_hpT = ViewFixed<Real, NGLL, NGLL>(shmem + sh_force.size());
    Real u[NDIM], grad[NDIM], temp[NDIM];
    Real temp_f;

    // fill shared memory hprime transpose
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int s = q % NGLL;
        sh_hpT(r, s) = hprimeT[r * NGLL + s];
    }

    if(q < NGLLEM) {
        update_pml_N(
            ispec_pml, q, 
            pml_chi_grad, 
            pml_chi_grad_prev, 
            pml_time_coef, 
            pml_mem_N
        );
    }

    compute_pml_displ(
        ispec_pml, q, xrhoinv,
        pml_chi_grad, Rsum, Rtrans, pml_mem_N,
        u[0], u[1], u[2]
    );

    // now heavest computation for force
    for(int a = 0; a < NDIM; a ++) grad[a] = 0.0;

#ifndef USE_CURVSYS
    // loop over 3 comps
    for(int ic = 0; ic < NDIM; ic ++) {
        for(int a = 0; a < NDIM; a ++) {
            if(q < NGLLEM) {
                Real BT = jacodet(ielem,q) * wgll3d[q] * jacomat(ispec_pml,ic,a,q);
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

    // add to pml_M_rhs
    if(q < NGLLEM) {
        for(int a = 0; a < NDIM; a ++) {
            pml_M_rhs(ispec_pml, a, q) = -grad[a] * Rtrans(ispec_pml,a,q);
        }
    }

    // add to temp_f
    temp_f = grad[0] * Rsum(ispec_pml,0,q) +
             grad[1] * Rsum(ispec_pml,1,q) +
             grad[2] * Rsum(ispec_pml,2,q);
    temp_f = - temp_f;
#else
    temp_f = 0.0;

    for(int ic = 0; ic < NDIM; ic ++) {
    for(int a = 0; a < NDIM; a ++) {
        for(int b = 0; b < NDIM; b ++) {
            if(q < NGLLEM) {
                Real BT = jacodet(ielem,q) * wgll3d[q] * jacomat(ispec_pml,ic,b,q);
                // sh_force(b,q) = u[a] * pml_BT(ispec_pml,b,ic,q);
                sh_force(b,q) = u[a] * BT;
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

        // grad_l = -\sum Rtrans(l,a,b) dudxi_b
        for(int b = 0; b < NDIM; b ++) {
            Real t = temp[b];
            grad[0] -= t * Rtrans(ispec_pml,(0*NDIM+a)*NDIM+b,q);
            grad[1] -= t * Rtrans(ispec_pml,(1*NDIM+a)*NDIM+b,q);
            grad[2] -= t * Rtrans(ispec_pml,(2*NDIM+a)*NDIM+b,q);
        }

        // temp_f = - \sum_{ab} Rsum(a,b) dudxi_b
        for(int b = 0; b < NDIM; b ++) {
            Real t = temp[b];
            temp_f -= t * Rsum(ispec_pml,a*NDIM+b,q);
        }

        // sync before the next (ic,a) iteration overwrites sh_force, otherwise
        // warps still reading sh_force in compute_dudxi_single above race against
        // the writes at the top of the loop (matches the non-curvsys branch's
        // trailing __syncthreads).
        __syncthreads();
    }}

    // copy grad to pml_M_rhs
    if(q < NGLLEM) {
        for(int a = 0; a < NDIM; a ++) {
            pml_M_rhs(ispec_pml, a, q) = grad[a];
        }
    }
#endif


    // scatter to global force
    if(q < NGLLEM) {
        int inode = conn(ispec, q);

        // get fac
        Real fac = jacodet(ielem, q) * wgll3d[q];

        // divide fac to pml_M_rhs
        for(int a = 0; a < NDIM; a ++) {
            pml_M_rhs(ispec_pml, a, q) /= fac;
        }

        // update pml_M_rhs and force
        update_pml_M_and_force(
            ispec_pml, ielem, q, fac,
            pml_M_rhs, pml_M_rhs_prev, pml_mem_M,
            pml_time_coef, temp_f
        );

        bool is_on_edge = (i == 0 || i == NGLL-1 || j == 0 || j == NGLL-1 || k == 0 || k == NGLL-1);
        if(!is_on_edge) {
            force(inode) += temp_f;
        }
        else {
            atomicAdd(&force(inode), temp_f);
        }
    }

}

} // end anonymous namespace


/**
 * @brief compute PML force for acoustic wave equation, gpu version
 * 
 * @param xrho density at quadrature points, shape(nspec,NGLLEM)
 * @param pml_time_coef convolution coefficients for PML, shape(nspec_pml,3,NDIM,NGLLEM)
 * @param Rsum instaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLLEM) 
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLLEM)
 * @param jacodet jacobian determinant at quadrature points, shape(nspec,NGLLEM)
 * @param pml_BT transpose of the basis function matrix, shape(nspec_pml,NDIM,NGLLEM,NGLLEM)
 * @param conn connectivity of the mesh, shape(nspec,NDIM+1)
 * @param pml_chi_grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)  
 * @param pml_chi_grad_prev previous gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)
 * @param pml_mem_N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param pml_mem_M M variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param pml_M_rhs M variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param pml_M_rhs_prev previous M variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLEM)
 * @param force output force, shape(nspec)
 * @param ispec_start starting element index
 * @param nspec_used number of elements to compute
 * @param offset offset for the element index in the global mesh
 * @param offset_pml offset for the element index in the PML region
 */
void compute_pml_force_ac_gpu(
    View<const Real,2> xrho,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> pml_BT,
    View<const int,2>  conn,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_chi_grad_prev,
    View<Real,3> pml_mem_N,
    View<Real,3> pml_mem_M,
    View<Real,3> pml_M_rhs,
    View<Real,3> pml_M_rhs_prev,
    View<Real,1>       force,
    int ispec_start, int nspec_used, 
    int offset, int offset_pml)
{
    if (nspec_used <= 0) return;

    // get current stream for kernel launch
    auto stream = (cudaStream_t)(gpu::stream_compute);

    // get shared memory size
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    // launch kernel
    dim3 grid(nspec_used);
    dim3 block(NGLL3PAD);
    compute_pml_force_ac_gpu_kernel<<<grid, block, shmem_bytes, stream>>>(
        xrho, pml_time_coef, 
        Rsum, Rtrans, 
        jacodet,pml_BT, conn, 
        libgll::d_wgll_elem.data_handle(), 
        libgll::d_hprimeT.data_handle(),
        pml_chi_grad, pml_chi_grad_prev, pml_mem_N, pml_mem_M, 
        pml_M_rhs, pml_M_rhs_prev,
        force, ispec_start, offset, offset_pml
    );

}

} // namespace kernels
} // namespace WaveSem3D