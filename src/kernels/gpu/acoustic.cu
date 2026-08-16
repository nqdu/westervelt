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
    const Real *__restrict__ grad,
    View<Real,3> grad_prev,
    View<const Real,4> coef,
    View<Real,3> N
)
{
#ifndef USE_CURVSYS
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
 * @param xrho current density at the quadrature point, shape(nspec_pml,NGLLEM)
 * @param grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)
 * @param Rsum instaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLLEM) 
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLLEM)
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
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
#ifndef USE_CURVSYS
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
#ifndef USE_CURVSYS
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
    auto sh_displ = ViewFixed<Real, NDIM, NGLL3PAD>(shmem);
    auto sh_hpT = ViewFixed<Real, NGLL, NGLL>(shmem + sh_displ.size());

    // fill shared memory with displacements and hprime transpose
    if (q < NGLLEM) {
        Real J = jacodet(ispec, q) * wgll3d[q];
        sh_displ(0, q) = displ(ispec, 0, q) * J;
        sh_displ(1, q) = displ(ispec, 1, q) * J;
        sh_displ(2, q) = displ(ispec, 2, q) * J;
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hpT(r,c) = hprimeT[r * NGLL + c];
    }
    __syncthreads();

    // set force to zero
    int k = igll3 / NGLL2;
    int ij = igll3 - k * NGLL2;
    int j = ij / NGLL;
    int i = ij - j * NGLL;
    Real force0[NDIM] = {0.0, 0.0, 0.0};
    Real f0 = 0.;
    for(int a = 0; a < NDIM; ++a) {
        detail::compute_dudxi_single(
            &sh_displ(0,0), &sh_displ(1,0), &sh_displ(2,0),
            sh_hpT.data_handle(), i,j,k,a,
            force0[0], force0[1], force0[2]
        );

        // sum
        Real df = force0[0] * jacomat(ielem,a,0,igll3) +
                  force0[1] * jacomat(ielem,a,1,igll3) +
                  force0[2] * jacomat(ielem,a,2,igll3);
        f0 -= df;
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

// attenuation memory force of CPML.pdf (7.18); see compute_att_force_ac() in
// acoustic.cpp. Pointwise in the element -- no derivatives, so no shared memory and no
// halo -- one block per element, one thread per GLL point. Interior points belong to a
// single element and can use a plain accumulate; only the element faces need an atomic.
__global__ void compute_att_force_ac_kernel(
    View<const Real,2> att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,2> mem_coef,
    View<const Real,3> Dfactor_k,
    View<const Real,2> xkappa,
    View<const Real,2> jacodet,
    View<const int,2>  conn,
    const Real* __restrict__ wgll3d,
    View<Real,1>       force,
    int ispec_start, int offset, int nsls, int is_rk)
{
    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;

    const int inode = conn(ispec, q);

    // rk uses the stage value g^p straight, (7.14); newmark its explicit predictor
    // alpha_p g^p_n + beta~_p chi..n, (7.18). is_rk is uniform across the grid, so
    // the branch never diverges.
    Real acc = 0.;
    if(is_rk) {
        for(int p = 0; p < nsls; ++p) {
            acc += Dfactor_k(ispec,p,q) * att_ddchi(p,inode);
        }
    }
    else {
        const Real gprev = ddchi_prev(inode);
        for(int p = 0; p < nsls; ++p) {
            const Real v = mem_coef(p,0) * att_ddchi(p,inode) + mem_coef(p,1) * gprev;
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

// nodal memory-variable update of CPML.pdf (7.15) line 4; see update_att_ddchi_ac() in
// acoustic.cpp. One thread per (mechanism, dof), dof innermost so each mechanism is a
// fully coalesced stream -- the reason att_ddchi is shaped (NSLS,ndof) and not the
// transpose. Every dof is touched by exactly one thread, so no atomics.
__global__ void update_att_ddchi_ac_kernel(
    View<Real,2>       att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    int nsls, int ndof)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= ndof) return;

    const Real a_prev = ddchi_prev(i);
    const Real a_cur  = ddchi(i);
    for(int p = 0; p < nsls; ++p) {
        att_ddchi(p,i) = mem_coef(p,0) * att_ddchi(p,i)
                       + mem_coef(p,1) * a_prev
                       + mem_coef(p,2) * a_cur;
    }
}

// rk right-hand side of the memory ODE (7.12); see compute_att_ddchi_rhs_ac() in
// acoustic.cpp. Same thread mapping as the newmark update above.
__global__ void compute_att_ddchi_rhs_ac_kernel(
    View<const Real,2> att_ddchi,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<Real,2>       att_ddchi_rhs,
    int nsls, int ndof)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= ndof) return;

    const Real a = ddchi(i);
    for(int p = 0; p < nsls; ++p) {
        att_ddchi_rhs(p,i) = -mem_coef(p,0) * att_ddchi(p,i) + a;
    }
}

} // end anonymous namespace

/**
 * @brief rk memory-variable right-hand side of (7.12), GPU version.
 *        Parameters mirror kernels::compute_att_ddchi_rhs_ac exactly; see acoustic.cpp.
 */
void compute_att_ddchi_rhs_ac_gpu(
    View<const Real,2> att_ddchi,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<Real,2>       att_ddchi_rhs)
{
    const int nsls = static_cast<int>(att_ddchi.extent(0));
    const int ndof = static_cast<int>(att_ddchi.extent(1));
    if(nsls <= 0 || ndof <= 0) return;

    auto stream = (cudaStream_t)(gpu::stream_compute);

    const int block = 256;
    const int grid = (ndof + block - 1) / block;
    compute_att_ddchi_rhs_ac_kernel<<<grid, block, 0, stream>>>(
        att_ddchi, ddchi, mem_coef, att_ddchi_rhs, nsls, ndof
    );
}

/**
 * @brief nodal memory-variable update of (7.15), GPU version.
 *        Parameters mirror kernels::update_att_ddchi_ac exactly; see acoustic.cpp.
 */
void update_att_ddchi_ac_gpu(
    View<Real,2>       att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef)
{
    const int nsls = static_cast<int>(att_ddchi.extent(0));
    const int ndof = static_cast<int>(att_ddchi.extent(1));
    if(nsls <= 0 || ndof <= 0) return;

    auto stream = (cudaStream_t)(gpu::stream_compute);

    const int block = 256;
    const int grid = (ndof + block - 1) / block;
    update_att_ddchi_ac_kernel<<<grid, block, 0, stream>>>(
        att_ddchi, ddchi_prev, ddchi, mem_coef, nsls, ndof
    );
}

/**
 * @brief attenuation memory force of (7.18), GPU version.
 *        Parameters mirror kernels::compute_att_force_ac exactly; see acoustic.cpp.
 */
void compute_att_force_ac_gpu(
    View<const Real,2> att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,2> mem_coef,
    View<const Real,3> Dfactor_k,
    View<const Real,2> xkappa,
    View<const Real,2> jacodet,
    View<const int,2>  conn,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset, bool is_rk)
{
    if(nspec_used <= 0) return;

    auto stream = (cudaStream_t)(gpu::stream_compute);
    const int nsls = static_cast<int>(att_ddchi.extent(0));

    compute_att_force_ac_kernel<<<nspec_used, NGLL3PAD, 0, stream>>>(
        att_ddchi, ddchi_prev, mem_coef, Dfactor_k, xkappa, jacodet, conn,
        libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset, nsls, is_rk ? 1 : 0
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
    auto stream = (cudaStream_t)(gpu::stream_compute);

    // get shared memory size
    size_t shmem_bytes = NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    // launch kernel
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
    auto stream = (cudaStream_t)(gpu::stream_compute);

    // get shared memory size
    size_t shmem_bytes = NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    // launch kernel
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
 * @param displ displacement at every GLL point, shape (nspec, NDIM, NGLLEM)
 * @param jacodet determinant of jacobian matrix, shape (nspec, NGLLEM)
 * @param jacomat jacobian matrix, shape (nspec, NDIM, NDIM, NGLLEM) jaco(a,b) = d xi_a / d x_b
 * @param conn connectivity, shape (nspec, NGLLEM)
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
    auto stream = (cudaStream_t)(gpu::stream_compute);

    // get shared memory size
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    // launch kernel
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
