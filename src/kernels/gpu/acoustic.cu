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
 * @param grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLL3PAD)
 * @param grad_prev previous gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLL3PAD)
 * @param coef convolution coefficients for PML, shape(nspec_pml,3,NDIM,NGLL3PAD)
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD)
 */
__device__ __forceinline__ void
update_pml_N(
    int ie, int q,
    const Real *__restrict__ grad,
    View<Real,3> grad_prev,
    View<const Real,4> coef,
    View<Real,3> N
)
{
#ifndef WSEM_USE_CURVSYS
    for(int i=0;i<NDIM;++i) {
        N(ie,i,q) = coef(ie,0,i,q) * N(ie,i,q) +
                    coef(ie,1,i,q) * grad_prev(ie,i,q) +
                    coef(ie,2,i,q) * grad[i];
        grad_prev(ie,i,q) = grad[i];
    }
#else 
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N(ie,idx,q) = coef(ie,0,l,q) * N(ie,idx,q) +
                    coef(ie,1,l,q) * grad_prev(ie,i,q) +
                    coef(ie,2,l,q) * grad[i];
    }}
    for(int i = 0; i < NDIM; i ++) {
        grad_prev(ie,i,q) = grad[i];
    }
#endif
}

/**
 * @brief compute displacement in PML. u_i = 1/rho (Rsum_i grad_i + Rtrans_i N_i) for cartesian system, or u_{i} = 1/rho (Rsum_{ij} grad_j + \sum_l Rtrans_{lij} N_{lj}) for curvilinear system.
 * 
 * @param ie current element index
 * @param q current quadrature point index
 * @param xrho current density at the quadrature point, shape(nspec_pml,NGLL3PAD)
 * @param grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLL3PAD)
 * @param Rsum instaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD) 
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLL3PAD)
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD)
 * @param ux/y/z displacement in PML, output
 */
// RK counterpart of update_pml_N: the integrator advances N itself, so only
// evaluate dN_i/dt = -beta_i N_i + grad_i (CPML.pdf 3.20/3.22).
__device__ __forceinline__ void
compute_N_rhs(
    int ie, int q,
    const Real *__restrict__ grad,
    View<const Real,4> coef,
    View<const Real,3> N,
    View<Real,3> N_rhs
)
{
#ifndef WSEM_USE_CURVSYS
    for(int i = 0; i < NDIM; ++i) {
        N_rhs(ie,i,q) = -coef(ie,0,i,q) * N(ie,i,q) + grad[i];
    }
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N_rhs(ie,idx,q) = -coef(ie,0,l,q) * N(ie,idx,q) + grad[i];
    }}
#endif
}

/** @brief evaluate the PML displacement u_i = (Rsum_i grad_i + Rtrans_i N_i) / rho, device version of compute_N_rhs's companion */
__device__ __forceinline__ void
compute_pml_displ(
    int ie,int q,
    const Real rhoinv,
    const Real* __restrict__ grad,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,3> N,
    Real &ux, Real &uy, Real &uz
)
{
#ifndef WSEM_USE_CURVSYS
    ux = Rsum(ie,0,q) * grad[0] + Rtrans(ie,0,q) * N(ie,0,q);
    uy = Rsum(ie,1,q) * grad[1] + Rtrans(ie,1,q) * N(ie,1,q);
    uz = Rsum(ie,2,q) * grad[2] + Rtrans(ie,2,q) * N(ie,2,q);
#else
    ux = 0; uy = 0; uz = 0;
    for(int j = 0; j < NDIM; j ++) {
        ux += Rsum(ie,0*NDIM+j,q) * grad[j];
        uy += Rsum(ie,1*NDIM+j,q) * grad[j];
        uz += Rsum(ie,2*NDIM+j,q) * grad[j];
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

/**
 * @brief fluid displacement u = grad(chi)/rho at the regular (non-PML) elements.
 *        Device counterpart of kernels::compute_displ_ac, same structure.
 */
__global__ void
compute_displ_ac_kernel(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    const Real* __restrict__ hprime,
    View<Real,3> displ,
    int ispec_start,
    int offset
)
{
    // shared memory buffers for displacements and hprime
    extern __shared__ Real shmem[];
    auto sh_chi = ViewFixed<Real, NGLL3PAD>(shmem);
    auto sh_hp = ViewFixed<Real, NGLL, NGLL>(shmem + sh_chi.size());

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    // elem_lookup is sized nspec and keyed on ispec = ielem - offset, not on ielem
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;
    const Real rhoinv = Real(1.) / (xrho(ispec,igll3));
    if (q < NGLLEM) {
        sh_chi[q] = chi(conn(ispec, q));

        // add discontinuity
        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ispec);
            const int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
                // conn_wd stores iface0*NGLLSF + igll2, and chi_wd is
                // shape(nfaces,NGLLSF) -- keyed on the FACE, not on ispec_wd
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                sh_chi[q] += chi_wd(iface0, igll2);
            }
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

    const Real* __restrict chi_ptr = sh_chi.data_handle();
    const Real* __restrict hp = sh_hp.data_handle();
    Real dchidxi[NDIM],temp[NDIM];
    for(int a = 0; a < NDIM; ++a) {
        detail::compute_dchidxi_single(
            chi_ptr,hp,i,j,k,a,dchidxi[a]);
    }

    temp[0] = dchidxi[0] * jacomat(ielem,0,0,igll3) + 
              dchidxi[1] * jacomat(ielem,1,0,igll3) + 
              dchidxi[2] * jacomat(ielem,2,0,igll3);
    temp[1] = dchidxi[0] * jacomat(ielem,0,1,igll3) +
              dchidxi[1] * jacomat(ielem,1,1,igll3) +
              dchidxi[2] * jacomat(ielem,2,1,igll3);
    temp[2] = dchidxi[0] * jacomat(ielem,0,2,igll3) +
              dchidxi[1] * jacomat(ielem,1,2,igll3) +
              dchidxi[2] * jacomat(ielem,2,2,igll3);

    if(q < NGLLEM) {
        displ(ispec, 0, q) = temp[0] * rhoinv;
        displ(ispec, 1, q) = temp[1] * rhoinv;
        displ(ispec, 2, q) = temp[2] * rhoinv;
    }
}

/**
 * @brief fluid displacement inside the PML, also advancing the memory vector N.
 *        Device counterpart of kernels::compute_pml_displ_ac, same structure.
 */
__global__ void
compute_pml_displ_ac_kernel(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    const Real* __restrict__ hprime,
    View<Real,3> displ,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    int ispec_start,
    int offset, 
    int offset_pml,
    const bool is_rk
)
{
    // shared memory buffers for displacements and hprime
    extern __shared__ Real shmem[];
    auto sh_chi = ViewFixed<Real, NGLL3PAD>(shmem);
    auto sh_hp = ViewFixed<Real, NGLL, NGLL>(shmem + sh_chi.size());
    
    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    // elem_lookup is sized nspec and keyed on ispec = ielem - offset, not on ielem
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;
    const Real rhoinv = Real(1.) / (xrho(ispec,igll3));
    if (q < NGLLEM) {
        sh_chi[q] = chi(conn(ispec, q));

        // add discontinuity
        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ispec);
            const int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
                // conn_wd stores iface0*NGLLSF + igll2, and chi_wd is
                // shape(nfaces,NGLLSF) -- keyed on the FACE, not on ispec_wd
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                sh_chi[q] += chi_wd(iface0, igll2);
            }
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

    const Real* __restrict chi_ptr = sh_chi.data_handle();
    const Real* __restrict hp = sh_hp.data_handle();
    Real dchidxi[NDIM],temp[NDIM];
    for(int a = 0; a < NDIM; ++a) {
        detail::compute_dchidxi_single(
            chi_ptr,hp,i,j,k,a,dchidxi[a]);
    }

    // compute displacements ad chi_grad
    temp[0] = dchidxi[0] * jacomat(ielem,0,0,igll3) + 
              dchidxi[1] * jacomat(ielem,1,0,igll3) + 
              dchidxi[2] * jacomat(ielem,2,0,igll3);
    temp[1] = dchidxi[0] * jacomat(ielem,0,1,igll3) +
              dchidxi[1] * jacomat(ielem,1,1,igll3) +
              dchidxi[2] * jacomat(ielem,2,1,igll3);
    temp[2] = dchidxi[0] * jacomat(ielem,0,2,igll3) +
              dchidxi[1] * jacomat(ielem,1,2,igll3) +
              dchidxi[2] * jacomat(ielem,2,2,igll3);

    // padding threads clamp onto igll3 = NGLLEM-1, so they must not run the
    // memory-variable update: it is a read-modify-write on a real point
    const int ispec_pml = ispec - offset_pml;
    if(q < NGLLEM) {
        if(!is_rk) {
            update_pml_N(
                ispec_pml,q,temp,pml_chi_grad,
                pml_time_coef,pml_N
            );
        }
        else {
            // the rk integrator advances pml_N itself, so only evaluate dN/dt
            compute_N_rhs(
                ispec_pml,q,temp,
                pml_time_coef,pml_N,pml_N_rhs
            );
        }

        compute_pml_displ(
            ispec_pml,q,rhoinv,temp,Rsum,Rtrans,pml_N,
            dchidxi[0],dchidxi[1],dchidxi[2]
        );

        displ(ispec, 0, q) = dchidxi[0];
        displ(ispec, 1, q) = dchidxi[1];
        displ(ispec, 2, q) = dchidxi[2];
    }
}

/**
 * @brief one block per element: f_p = -sum_q sum_a h'_a(p,q) u_a(q), the weak
 *        form -int grad(phi).s dV, accumulated into force
 *
 * u_a(q) = J(q) w(q) sum_b s_b(q) dxi_a/dx_b(q) is formed at the QUADRATURE
 * point, jacomat included, before the transposed derivative sums over q --
 * exactly as compute_internal_force_ac() in acoustic.cpp. Applying jacomat
 * after that sum, at the output node p, is only the same when jacomat is
 * constant over the element (a regular Cartesian grid); on a tilted or curved
 * mesh it made the GPU fluid force differ from the CPU one by several percent.
 */
__global__ void compute_internal_force_ac_kernel(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    const Real* __restrict__ hprimeT,
    const Real* __restrict__ wgll3d,
    View<Real,1>       force,
    int ispec_start, int offset)
{
    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    extern __shared__ Real shmem[];
    auto sh_u = ViewFixed<Real, NDIM, NGLL3PAD>(shmem);
    auto sh_hpT = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());

    // fill shared memory with the weighted flux u_a(q) and hprime transpose
    if (q < NGLLEM) {
        const Real J = jacodet(ielem, q) * wgll3d[q];
        const Real u0 = displ(ispec, 0, q);
        const Real u1 = displ(ispec, 1, q);
        const Real u2 = displ(ispec, 2, q);
        for(int a = 0; a < NDIM; ++a) {
            sh_u(a, q) = J * (u0 * jacomat(ielem, a, 0, q) +
                              u1 * jacomat(ielem, a, 1, q) +
                              u2 * jacomat(ielem, a, 2, q));
        }
    }
    else {
        sh_u(0, q) = sh_u(1, q) = sh_u(2, q) = Real(0);
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hpT(r,c) = hprimeT[r * NGLL + c];
    }
    __syncthreads();

    int k = igll3 / NGLL2;
    int ij = igll3 - k * NGLL2;
    int j = ij / NGLL;
    int i = ij - j * NGLL;

    // f0 = -sum_a (transposed d/dxi_a of u_a)
    Real f0 = 0.;
    for(int a = 0; a < NDIM; ++a) {
        Real part;
        detail::compute_dchidxi_single(
            &sh_u(a,0), sh_hpT.data_handle(), i,j,k,a, part);
        f0 -= part;
    }

    // scatter to global force array
    if(q < NGLLEM) {
        const int inode = conn(ispec, q);
        bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);
        if(is_on_edge) {
            atomicAdd(&force(inode), f0);
        }
        else{
            force(inode) += f0;
        }
    }
}

/**
 * @brief interface jump of CPML.pdf (8.17) at element-local node q, or 0
 *
 * Mirrors wd_jump_() in acoustic.cpp: conn_wd holds iface0*NGLLSF + igll2 and
 * the wd fields are keyed on the FACE. ncomp is 1 for the fluid, so component
 * 0 is the only one.
 * @param ispec_wd element-local index of the weak-discontinuity neighbor, or -1
 * @param q element-local GLL point index
 * @param conn_wd weak-discontinuity connectivity, shape(nspec_wd,NGLL3PAD)
 * @param field_wd weak-discontinuity field, shape(nfaces,NGLLSF,ncomp)
 * @return the jump value at (ispec_wd,q), or 0 when not on a discontinuity
 */
__device__ __forceinline__ Real wd_jump_dev(
    int ispec_wd, int q,
    const View<const int,2> &conn_wd,
    const View<const Real,3> &field_wd)
{
    if(ispec_wd < 0) return (Real)0;
    const int idx = conn_wd(ispec_wd, q);
    if(idx < 0) return (Real)0;
    const int iface0 = idx / NGLL2;
    const int igll2  = idx - iface0 * NGLL2;
    return field_wd(iface0, igll2, 0);
}

/**
 * @brief both interface jumps in a single conn_wd decode; mirrors wd_jump2_() in acoustic.cpp
 *
 * The Newmark recurrence wants Delta chi..Gamma at step n and n+1 at the same
 * point, so the element, node and decode are shared and only the field differs.
 * @param ispec_wd element-local index of the weak-discontinuity neighbor, or -1
 * @param q element-local GLL point index
 * @param conn_wd weak-discontinuity connectivity, shape(nspec_wd,NGLL3PAD)
 * @param field_a previous-step weak-discontinuity field, shape(nfaces,NGLLSF,ncomp)
 * @param field_b current-step weak-discontinuity field, shape(nfaces,NGLLSF,ncomp)
 * @param ja [out] jump from field_a
 * @param jb [out] jump from field_b
 */
__device__ __forceinline__ void wd_jump2_dev(
    int ispec_wd, int q,
    const View<const int,2> &conn_wd,
    const View<const Real,3> &field_a,
    const View<const Real,3> &field_b,
    Real &ja, Real &jb)
{
    ja = (Real)0; jb = (Real)0;
    if(ispec_wd < 0) return;
    const int idx = conn_wd(ispec_wd, q);
    if(idx < 0) return;
    const int iface0 = idx / NGLL2;
    const int igll2  = idx - iface0 * NGLL2;
    ja = field_a(iface0, igll2, 0);
    jb = field_b(iface0, igll2, 0);
}

/**
 * @brief attenuation memory force of CPML.pdf (7.18); see compute_att_force_ac() in acoustic.cpp
 *
 * Pointwise in the element -- no derivatives, so no shared memory and no halo --
 * one block per element, one thread per GLL point. Interior points belong to a
 * single element and can use a plain accumulate; only the element faces need an
 * atomic.
 * @param att_ddchi memory variables, shape(nspec,nsls,NGLL3PAD)
 * @param ddchi_prev acceleration at the previous step, shape(ndof)
 * @param mem_coef memory-variable recurrence coefficients, shape(nsls,3)
 * @param Dfactor_k attenuation factors, shape(nspec,nsls,NGLL3PAD)
 * @param xkappa bulk modulus, shape(nspec,NGLL3PAD)
 * @param jacodet jacobian determinant, shape(nspec,NGLL3PAD)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param elem_look_up_wd weak-discontinuity element lookup, shape(nspec)
 * @param conn_wd weak-discontinuity connectivity, shape(nspec_wd,NGLL3PAD)
 * @param ddchi_wd_prev previous weak-discontinuity acceleration, shape(nfaces,NGLLSF,1)
 * @param wgll3d 3-D GLL weights
 * @param force [in/out] force at every node, shape(ndof), accumulated into
 * @param ispec_start first element index handled by this grid
 * @param offset element offset (ispec + offset = global element index)
 * @param nsls number of standard-linear-solid mechanisms
 * @param is_rk 1 under the RK integrator (uses the stage value straight), 0 under Newmark
 * @param has_wd 1 when weak discontinuities are enabled
 */
__global__ void compute_att_force_ac_kernel(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,2> mem_coef,
    View<const Real,3> Dfactor_k,
    View<const Real,2> xkappa,
    View<const Real,2> jacodet,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd_prev,
    const Real* __restrict__ wgll3d,
    View<Real,1>       force,
    int ispec_start, int offset, int nsls, int is_rk, int has_wd)
{
    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;

    const int inode = conn(ispec, q);
    const int ispec_wd = has_wd ? elem_look_up_wd(ispec) : -1;

    // rk uses the stage value g^p straight, (7.14); newmark its explicit predictor
    // alpha_p g^p_n + beta~_p chi..n, (7.18). is_rk is uniform across the grid, so
    // the branch never diverges.
    Real acc = 0.;
    if(is_rk) {
        for(int p = 0; p < nsls; ++p) {
            acc += Dfactor_k(ispec,p,q) * att_ddchi(ispec,p,q);
        }
    }
    else {
        // chi..n as the negative side sees it, (8.17)
        const Real gprev = ddchi_prev(inode) +
                           wd_jump_dev(ispec_wd, q, conn_wd, ddchi_wd_prev);
        for(int p = 0; p < nsls; ++p) {
            const Real v = mem_coef(p,0) * att_ddchi(ispec,p,q) + mem_coef(p,1) * gprev;
            acc += Dfactor_k(ispec,p,q) * v;
        }
    }

    const Real f0 = -wgll3d[q] * jacodet(ielem, q) * acc / xkappa(ispec,q);

    const int k = q / NGLL2;
    const int ij = q - k * NGLL2;
    const int j = ij / NGLL;
    const int i = ij - j * NGLL;
    const bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 ||
                             i == 0 || i == NGLL-1);
    if(is_on_edge) {
        atomicAdd(&force(inode), f0);
    }
    else {
        force(inode) += f0;
    }
}

/**
 * @brief memory-variable update of CPML.pdf (7.15) line 4; see update_att_ddchi_ac() in acoustic.cpp
 *
 * One block per element, one thread per GLL point -- the same mapping as
 * compute_att_force_ac_kernel, now that g^p is element-wise. Each (ispec,q) slot
 * belongs to exactly one thread, so no atomics; the shared dofs are read, not
 * written.
 * @param att_ddchi memory variables, updated in place, shape(nspec,nsls,NGLL3PAD)
 * @param ddchi_prev acceleration at the previous step, shape(ndof)
 * @param ddchi acceleration at the current step, shape(ndof)
 * @param mem_coef memory-variable recurrence coefficients, shape(nsls,3)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param elem_look_up_wd weak-discontinuity element lookup, shape(nspec)
 * @param conn_wd weak-discontinuity connectivity, shape(nspec_wd,NGLL3PAD)
 * @param ddchi_wd_prev previous weak-discontinuity acceleration, shape(nfaces,NGLLSF,1)
 * @param ddchi_wd current weak-discontinuity acceleration, shape(nfaces,NGLLSF,1)
 * @param nsls number of standard-linear-solid mechanisms
 * @param has_wd 1 when weak discontinuities are enabled
 */
__global__ void update_att_ddchi_ac_kernel(
    View<Real,3>       att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd_prev,
    View<const Real,3> ddchi_wd,
    int nsls, int has_wd)
{
    const int ispec = blockIdx.x;
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;

    const int inode = conn(ispec, q);
    const int ispec_wd = has_wd ? elem_look_up_wd(ispec) : -1;

    // both accelerations are the negative-side ones on the interface, (8.17);
    // one conn_wd decode serves both, the point being the same
    Real jp, jc;
    wd_jump2_dev(ispec_wd, q, conn_wd, ddchi_wd_prev, ddchi_wd, jp, jc);
    const Real a_prev = ddchi_prev(inode) + jp;
    const Real a_cur  = ddchi(inode)      + jc;

    for(int p = 0; p < nsls; ++p) {
        att_ddchi(ispec,p,q) = mem_coef(p,0) * att_ddchi(ispec,p,q)
                             + mem_coef(p,1) * a_prev
                             + mem_coef(p,2) * a_cur;
    }
}

/**
 * @brief RK right-hand side of the memory ODE (7.12); see compute_att_ddchi_rhs_ac() in acoustic.cpp
 *
 * Same thread mapping as the Newmark update above. The integrator advances the
 * memory variables itself, so only d(g^p)/dt = -beta_p g^p + chi.. is computed.
 * @param att_ddchi memory variables, shape(nspec,nsls,NGLL3PAD)
 * @param ddchi acceleration at the current step, shape(ndof)
 * @param mem_coef memory-variable recurrence coefficients, shape(nsls,3)
 * @param conn connectivity, shape(nspec,NGLL3PAD)
 * @param elem_look_up_wd weak-discontinuity element lookup, shape(nspec)
 * @param conn_wd weak-discontinuity connectivity, shape(nspec_wd,NGLL3PAD)
 * @param ddchi_wd current weak-discontinuity acceleration, shape(nfaces,NGLLSF,1)
 * @param att_ddchi_rhs [out] memory-variable right-hand side, shape(nspec,nsls,NGLL3PAD)
 * @param nsls number of standard-linear-solid mechanisms
 * @param has_wd 1 when weak discontinuities are enabled
 */
__global__ void compute_att_ddchi_rhs_ac_kernel(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd,
    View<Real,3>       att_ddchi_rhs,
    int nsls, int has_wd)
{
    const int ispec = blockIdx.x;
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;

    const int ispec_wd = has_wd ? elem_look_up_wd(ispec) : -1;
    const Real a = ddchi(conn(ispec,q)) +
                   wd_jump_dev(ispec_wd, q, conn_wd, ddchi_wd);

    for(int p = 0; p < nsls; ++p) {
        att_ddchi_rhs(ispec,p,q) = -mem_coef(p,0) * att_ddchi(ispec,p,q) + a;
    }
}

} // end anonymous namespace

/**
 * @brief rk memory-variable right-hand side of (7.12), GPU version.
 *        Parameters mirror kernels::compute_att_ddchi_rhs_ac exactly; see acoustic.cpp.
 */
void compute_att_ddchi_rhs_ac_gpu(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd,
    View<Real,3>       att_ddchi_rhs)
{
    const int nspec = static_cast<int>(att_ddchi.extent(0));
    const int nsls  = static_cast<int>(att_ddchi.extent(1));
    if(nsls <= 0 || nspec <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const int has_wd = (elem_look_up_wd.size() > 0 && ddchi_wd.size() > 0) ? 1 : 0;

    compute_att_ddchi_rhs_ac_kernel<<<nspec, NGLL3PAD, 0, stream>>>(
        att_ddchi, ddchi, mem_coef, conn, elem_look_up_wd, conn_wd, ddchi_wd,
        att_ddchi_rhs, nsls, has_wd
    );
}

/**
 * @brief nodal memory-variable update of (7.15), GPU version.
 *        Parameters mirror kernels::update_att_ddchi_ac exactly; see acoustic.cpp.
 */
void update_att_ddchi_ac_gpu(
    View<Real,3>       att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd_prev,
    View<const Real,3> ddchi_wd)
{
    const int nspec = static_cast<int>(att_ddchi.extent(0));
    const int nsls  = static_cast<int>(att_ddchi.extent(1));
    if(nsls <= 0 || nspec <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const int has_wd = (elem_look_up_wd.size() > 0 && ddchi_wd.size() > 0) ? 1 : 0;

    update_att_ddchi_ac_kernel<<<nspec, NGLL3PAD, 0, stream>>>(
        att_ddchi, ddchi_prev, ddchi, mem_coef, conn, elem_look_up_wd, conn_wd,
        ddchi_wd_prev, ddchi_wd, nsls, has_wd
    );
}

/**
 * @brief attenuation memory force of (7.18), GPU version.
 *        Parameters mirror kernels::compute_att_force_ac exactly; see acoustic.cpp.
 */
void compute_att_force_ac_gpu(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,2> mem_coef,
    View<const Real,3> Dfactor_k,
    View<const Real,2> xkappa,
    View<const Real,2> jacodet,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd_prev,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset, bool is_rk)
{
    if(nspec_used <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const int nsls = static_cast<int>(att_ddchi.extent(1));
    const int has_wd = (elem_look_up_wd.size() > 0 && ddchi_wd_prev.size() > 0) ? 1 : 0;

    compute_att_force_ac_kernel<<<nspec_used, NGLL3PAD, 0, stream>>>(
        att_ddchi, ddchi_prev, mem_coef, Dfactor_k, xkappa, jacodet, conn,
        elem_look_up_wd, conn_wd, ddchi_wd_prev,
        libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset, nsls, is_rk ? 1 : 0, has_wd
    );
}

/**
 * @brief fluid displacement at the regular (non-PML) elements, GPU version.
 *        Parameters mirror kernels::compute_displ_ac exactly; see acoustic.cpp.
 */
void compute_displ_ac_gpu(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    View<Real,3>       displ,
    int ispec_start,
    int nspec_used,
    int offset
)
{
    if(nspec_used <= 0) {
        return;
    }

    // get current stream for kernel launch
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // get shared memory size
    size_t shmem_bytes = NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    // launch kernel
    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (nspec_used <= 0) return;

    compute_displ_ac_kernel<<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        chi, xrho, jacomat, conn,
        elem_look_up_wd, conn_wd, chi_wd,
        libgll::d_hprime.data_handle(), displ,
        ispec_start, offset
    );
}

/**
 * @brief fluid displacement inside the PML, GPU version.
 *        Parameters mirror kernels::compute_pml_displ_ac exactly; see acoustic.cpp.
 */
void compute_pml_displ_ac_gpu(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3>       displ,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    int ispec_start,
    int nspec_used,
    int offset,
    int offset_pml,
    const bool is_rk
)
{
    if(nspec_used <= 0) {
        return;
    }

    // get current stream for kernel launch
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // get shared memory size
    size_t shmem_bytes = NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    // launch kernel
    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (nspec_used <= 0) return;

    compute_pml_displ_ac_kernel<<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        chi, xrho, jacomat, conn, 
        elem_look_up_wd, conn_wd, chi_wd, 
        pml_time_coef, Rsum, Rtrans,
        libgll::d_hprime.data_handle(), displ, pml_chi_grad, 
        pml_N, pml_N_rhs,
        ispec_start, offset, offset_pml, is_rk
    );   
}

/**
 * @brief compute internal force at each dof, gpu version
 * 
 * @param displ displacement at every GLL point, shape (nspec, NDIM, NGLL3PAD)
 * @param jacodet determinant of jacobian matrix, shape (nspec, NGLL3PAD)
 * @param jacomat jacobian matrix, shape (nspec, NDIM, NDIM, NGLL3PAD) jaco(a,b) = d xi_a / d x_b
 * @param conn connectivity, shape (nspec, NGLL3PAD)
 * @param force internal force at every GLL point, shape (ndof)
 * @param ispec_start starting index of the element
 * @param nspec_used number of elements used
 * @param offset element offset
 */
void compute_internal_force_ac_gpu(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) {
        return;
    }

    // get current stream for kernel launch
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // get shared memory size
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    // launch kernel
    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (nspec_used <= 0) return;

    compute_internal_force_ac_kernel<<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        displ, jacodet, jacomat, conn,
        libgll::d_hprimeT.data_handle(), 
        libgll::d_wgll_elem.data_handle(),
        force,
        ispec_start, offset
    );
}

} // namespace kernels
} // namespace WaveSem3D
