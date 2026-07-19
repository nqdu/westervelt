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

__global__ void compute_displ_ac_kernel(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    const Real* __restrict__ hprime,
    View<Real,3> displ,
    View<Real,3> pml_chi_grad,
    int ispec_start,
    int offset, 
    int offset_pml,bool PML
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
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ielem) >= 0;
    const Real rhoinv = Real(1.) / (xrho(ispec,igll3));
    if (q < NGLLEM) {
        sh_chi[q] = chi(conn(ispec, q));

        // add discontinuity
        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ielem);
            const int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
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
    Real dchidxi[NDIM];
    for(int a = 0; a < NDIM; ++a) {
        detail::compute_dchidxi_single(
            chi_ptr,hp,i,j,k,a,dchidxi[a]);
    }

    // compute displacements ad chi_grad
    Real tempx = dchidxi[0] * jacomat(ielem,0,0,igll3) + 
                 dchidxi[1] * jacomat(ielem,1,0,igll3) + 
                 dchidxi[2] * jacomat(ielem,2,0,igll3);
    Real tempy = dchidxi[0] * jacomat(ielem,0,1,igll3) +
                 dchidxi[1] * jacomat(ielem,1,1,igll3) +
                 dchidxi[2] * jacomat(ielem,2,1,igll3);
    Real tempz = dchidxi[0] * jacomat(ielem,0,2,igll3) +
                 dchidxi[1] * jacomat(ielem,1,2,igll3) +
                 dchidxi[2] * jacomat(ielem,2,2,igll3);

    if(q < NGLLEM) {
        displ(ispec, 0, q) = tempx * rhoinv;
        displ(ispec, 1, q) = tempy * rhoinv;
        displ(ispec, 2, q) = tempz * rhoinv;
    }

    if(PML && q < NGLLEM) {
        int ispec_pml = ispec - offset_pml;
        pml_chi_grad(ispec_pml, 0, q) = tempx;
        pml_chi_grad(ispec_pml, 1, q) = tempy;
        pml_chi_grad(ispec_pml, 2, q) = tempz;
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



} // end anonymous namespace

/**
 * @brief compute displacement (gradient of chi)/rho at every GLL point, GPU version
 * 
 * @param chi input acoustic potential, shape (ndof)
 * @param xrho density at every GLL point, shape (nspec, NGLLEM)
 * @param jacomat jacobian matrix, shape (nspec, NDIM, NDIM, NGLLEM) jaco(a,b) = d xi_a / d x_b
 * @param conn connectivity, shape (nspec, NGLLEM)
 * @param elem_look_up_wd shape (nspec), mapping from element index to  discontinuity element index, -1 if not on weak discontinuity
 * @param conn_wd shape (nspec_wd, NGLLEM), connectivity for weak discontinuity elements
 * @param chi_wd shape (nspec_wd, NGLLSF), acoustic potential on weak discontinuity elements
 * @param displ  output displacement, shape (nspec, NDIM, NGLLEM)
 * @param pml_chi_grad output gradient of chi in PML, shape (nspec_abs, NDIM, NGLLEM)
 * @param ispec_start starting spec index (inclusive)
 * @param nspec_used number of specs to use
 * @param offset offset to convert material index to global element index
 * @param offset_pml offset to convert spec index to abs element index for PML
 * @param PML whether PML is enabled
 */
void compute_displ_ac_gpu(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    View<Real,3> displ,
    View<Real,3> pml_chi_grad,
    int ispec_start,
    int nspec_used,
    int offset, 
    int offset_pml,bool PML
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
        libgll::d_hprime.data_handle(), displ, pml_chi_grad, 
        ispec_start, offset, offset_pml,PML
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


__global__ void update_attenuation_memory_ac_kernel(
    View<const Real,3> displ,
    View<const Real,2> mem_coef,
    View<Real,2> att_div_prev,
    View<Real,4> att_mem_eps,
    int nsls, int ispec_start, int ntotal, int NGLLEM)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int local = idx / NGLLEM;
    const int igll = idx - local * NGLLEM;
    const int ispec = ispec_start + local;

    const Real div_u = displ(ispec, 0, igll) + displ(ispec, 1, igll) + displ(ispec, 2, igll);
    const Real div_prev = att_div_prev(ispec, igll);
    for(int p = 0; p < nsls; ++p) {
        const Real prev_mem = att_mem_eps(ispec, p, 0, igll);
        const Real next_mem = mem_coef(p, 0) * prev_mem
                            + mem_coef(p, 1) * div_u
                            + mem_coef(p, 2) * div_prev;
        att_mem_eps(ispec, p, 0, igll) = next_mem;
    }
    att_div_prev(ispec, igll) = div_u;
}

void update_attenuation_memory_ac_gpu(
    View<const Real,3> displ,
    View<const Real,2> mem_coef,
    View<Real,2> att_div_prev,
    View<Real,4> att_mem_eps,
    int nsls,
    int ispec_start,
    int nspec_used)
{
    if(nspec_used <= 0 || nsls <= 0) {
        return;
    }

    const int ntotal = nspec_used * constants::NGLLEM;
    const auto stream = (cudaStream_t) gpu::stream_compute;
    update_attenuation_memory_ac_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        displ, mem_coef, att_div_prev, att_mem_eps, nsls, ispec_start, ntotal, constants::NGLLEM);
}

__global__ void assemble_internal_force_iso_ac_kernel(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,2> xkappa,
    View<const int,2> conn,
    View<Real,1> ddchi,
    int ispec_start, int elem_offset, int ntotal, int NGLLEM,
    ViewFixed<Real, constants::NGLLEM> wgll)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int local = idx / NGLLEM;
    const int igll = idx - local * NGLLEM;
    const int ispec = ispec_start + local;
    const int ielem = ispec + elem_offset;
    const int inode = conn(ispec, igll);

    const Real div_u = displ(ispec, 0, igll) + displ(ispec, 1, igll) + displ(ispec, 2, igll);
    const Real contrib = -xkappa(ispec, igll) * div_u * jacodet(ielem, igll) * wgll(igll);
    atomicAdd(&ddchi(inode), contrib);
}

void assemble_internal_force_iso_ac_gpu(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,2> xkappa,
    View<const int,2> conn,
    View<Real,1> ddchi,
    int ispec_start,
    int nspec_used,
    int elem_offset)
{
    if(nspec_used <= 0) {
        return;
    }

    const int ntotal = nspec_used * constants::NGLLEM;
    const auto stream = (cudaStream_t) gpu::stream_compute;
    assemble_internal_force_iso_ac_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        displ, jacodet, xkappa, conn, ddchi, ispec_start, elem_offset, ntotal,
        constants::NGLLEM, libgll::d_wgll_elem);
}

__global__ void assemble_internal_force_visco_ac_kernel(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,2> xkappa,
    View<const Real,3> Dfactor_k,
    View<const Real,4> att_mem_eps,
    View<const int,2> conn,
    View<Real,1> ddchi,
    int nsls, int ispec_start, int elem_offset, int ntotal, int NGLLEM,
    ViewFixed<Real, constants::NGLLEM> wgll)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int local = idx / NGLLEM;
    const int igll = idx - local * NGLLEM;
    const int ispec = ispec_start + local;
    const int ielem = ispec + elem_offset;
    const int inode = conn(ispec, igll);

    const Real div_u = displ(ispec, 0, igll) + displ(ispec, 1, igll) + displ(ispec, 2, igll);
    Real div_mem = (Real)0.0;
    for(int p = 0; p < nsls; ++p) {
        div_mem += Dfactor_k(ispec, p, igll) * att_mem_eps(ispec, p, 0, igll);
    }

    const Real div_total = div_u + div_mem;
    const Real contrib = -xkappa(ispec, igll) * div_total * jacodet(ielem, igll) * wgll(igll);
    atomicAdd(&ddchi(inode), contrib);
}

void assemble_internal_force_visco_ac_gpu(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,2> xkappa,
    View<const Real,3> Dfactor_k,
    View<const Real,4> att_mem_eps,
    View<const int,2> conn,
    View<Real,1> ddchi,
    int nsls,
    int ispec_start,
    int nspec_used,
    int elem_offset)
{
    if(nspec_used <= 0) {
        return;
    }

    const int ntotal = nspec_used * constants::NGLLEM;
    const auto stream = (cudaStream_t) gpu::stream_compute;
    assemble_internal_force_visco_ac_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        displ, jacodet, xkappa, Dfactor_k, att_mem_eps, conn, ddchi, nsls,
        ispec_start, elem_offset, ntotal, constants::NGLLEM, libgll::d_wgll_elem);
}

} // namespace kernels
} // namespace WaveSem3D
