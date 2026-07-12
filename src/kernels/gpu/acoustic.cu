#include "share/quadrature/libgll.hpp"
#include "kernels/acoustic.hpp"
#include "kernels/gpu/mxm.cuh"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D
{
namespace kernels
{

__global__ void compute_displ_ac_kernel(
    View<const Real,1> chi,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,3>       displ,
    int ispec_start, int offset,
    ViewFixed<Real, libgll::NGLL, libgll::NGLL> hprime,
    int NGLLEM, int NGLL, int NGLL2)
{
    constexpr int NDIM = constants::NDIM;

    __shared__ Real sh_chi[gpu::NGLL3PAD];
    __shared__ Real sh_hp[libgll::NGLL][libgll::NGLL];

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    if (q < NGLLEM) {
        sh_chi[q] = chi(conn(ispec, q));
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp[r][c] = hprime(r, c);
    }
    __syncthreads();

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real* chi_ptr = sh_chi;
    const Real* h = &sh_hp[0][0];

    Real dchidxi[3];
    for(int a = 0; a < NDIM; ++a) {
        detail::compute_dchidxi_single<Real>(
            chi_ptr, h, i, j, k, a, dchidxi[a]);
    }

    for(int n = 0; n < NDIM; ++n) {
        Real grad = static_cast<Real>(0.0);
        for(int a = 0; a < NDIM; ++a) {
            grad += dchidxi[a] * jacomat(ielem, a, n, igll3);
        }
        if (q < NGLLEM) {
            displ(ispec, n, igll3) = grad;
        }
    }
}

void compute_displ_ac_gpu(View<const Real,1> chi,
                      View<const Real,4> jacomat,
                      View<const int,2>  conn,
                      View<Real,3>       displ,
                      int ispec_start,
                      int nspec_used,
                      int offset)
{
    constexpr int NDIM = constants::NDIM;
    constexpr int NGLL = libgll::NGLL;
    constexpr int NGLLEM = constants::NGLLEM;
    constexpr int NGLL2 = NGLL * NGLL;
    static_assert(NDIM == 3, "compute_displ_ac is hardcoded for NDIM == 3");
    if (nspec_used <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    compute_displ_ac_kernel<<<nspec_used, gpu::NGLL3PAD, 0, stream>>>(
        chi, jacomat, conn, displ, ispec_start, offset,
        libgll::d_hprime, NGLLEM, NGLL, NGLL2);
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
