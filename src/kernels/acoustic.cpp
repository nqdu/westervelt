#include "share/quadrature/libgll.hpp"
#include "kernels/acoustic.hpp"
#include "kernels/mxm.hpp"
#include "share/gpu/gpu.hpp"

namespace WaveSem3D
{
namespace kernels
{

// Device counterparts; the real kernels live in gpu/acoustic.cu. Without USE_GPU
// these are no-op stubs so the host dispatch below can call them unconditionally.
void compute_displ_ac_gpu(View<const Real,1> chi,
                      View<const Real,4> jacomat,
                      View<const int,2>  conn,
                      View<Real,3>       displ,
                      int ispec_start,
                      int nspec_used,
                      int offset)
#ifndef USE_GPU
{}
#else
;
#endif

void update_attenuation_memory_ac_gpu(
    View<const Real,3> displ,
    View<const Real,2> mem_coef,
    View<Real,2> att_div_prev,
    View<Real,4> att_mem_eps,
    int nsls,
    int ispec_start,
    int nspec_used)
#ifndef USE_GPU
{}
#else
;
#endif

void assemble_internal_force_iso_ac_gpu(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,2> xkappa,
    View<const int,2> conn,
    View<Real,1> ddchi,
    int ispec_start,
    int nspec_used,
    int elem_offset)
#ifndef USE_GPU
{}
#else
;
#endif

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
#ifndef USE_GPU
{}
#else
;
#endif

void compute_displ_ac(View<const Real,1> chi,
                      View<const Real,4> jacomat,
                      View<const int,2>  conn,
                      View<Real,3>       displ,
                      int ispec_start,
                      int nspec_used,
                      int offset)
{
    if(gpu::GPU_MODE) {
        compute_displ_ac_gpu(chi, jacomat, conn, displ, ispec_start, nspec_used, offset);
        return;
    }

    constexpr int NDIM = constants::NDIM;
    constexpr int NGLL = libgll::NGLL;
    constexpr int NGLLEM = constants::NGLLEM;
    constexpr int NGLL2 = NGLL * NGLL;
    const Real* __restrict hp = libgll::hprime.data();
    static_assert(NDIM == 3, "compute_displ_ac is hardcoded for NDIM == 3");
    if (nspec_used <= 0) return;

    // per-element gather buffer for chi at every GLL point
    alignas(32) Real chi_local[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;

        // gather this element's chi values once
        for(int q = 0; q < NGLLEM; ++q) {
            chi_local[q] = chi(conn(ispec, q));
        }

        for(int q = 0; q < NGLLEM; ++q) {
            const int k   = q / NGLL2;
            const int ij = q - k * NGLL2;
            const int j   = ij / NGLL;
            const int i   = ij - j * NGLL;

            Real dchidxi[NDIM];
            for(int a = 0; a < NDIM; ++a) {
                detail::compute_dchidxi_single<Real>(
                    chi_local, hp, i, j, k, a, dchidxi[a]);
            }

            for(int n = 0; n < NDIM; ++n) {
                Real grad = static_cast<Real>(0.0);
                for(int a = 0; a < NDIM; ++a) {
                    grad += dchidxi[a] * jacomat(ielem, a, n, q);
                }
                displ(ispec, n, q) = grad;
            }
        }
    }
}

void update_attenuation_memory_ac(
    View<const Real,3> displ,
    View<const Real,2> mem_coef,
    View<Real,2> att_div_prev,
    View<Real,4> att_mem_eps,
    int nsls,
    int ispec_start,
    int nspec_used)
{
    if(gpu::GPU_MODE) {
        update_attenuation_memory_ac_gpu(displ, mem_coef, att_div_prev, att_mem_eps,
                                         nsls, ispec_start, nspec_used);
        return;
    }

    if(nspec_used <= 0 || nsls <= 0) {
        return;
    }

    for(int idx = 0; idx < nspec_used * constants::NGLLEM; ++idx) {
        const int local = idx / constants::NGLLEM;
        const int igll = idx - local * constants::NGLLEM;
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
}

void assemble_internal_force_iso_ac(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,2> xkappa,
    View<const int,2> conn,
    View<Real,1> ddchi,
    int ispec_start,
    int nspec_used,
    int elem_offset)
{
    if(gpu::GPU_MODE) {
        assemble_internal_force_iso_ac_gpu(displ, jacodet, xkappa, conn, ddchi,
                                           ispec_start, nspec_used, elem_offset);
        return;
    }

    if(nspec_used <= 0) {
        return;
    }

    const Real* __restrict wgll3D = libgll::wgll_elem.data();
    for(int idx = 0; idx < nspec_used * constants::NGLLEM; ++idx) {
        const int local = idx / constants::NGLLEM;
        const int igll = idx - local * constants::NGLLEM;
        const int ispec = ispec_start + local;
        const int ielem = ispec + elem_offset;
        const int inode = conn(ispec, igll);

        const Real div_u = displ(ispec, 0, igll) + displ(ispec, 1, igll) + displ(ispec, 2, igll);
        const Real contrib = -xkappa(ispec, igll) * div_u * jacodet(ielem, igll) * wgll3D[igll];
        ddchi(inode) += contrib;
    }
}

void assemble_internal_force_visco_ac(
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
    if(gpu::GPU_MODE) {
        assemble_internal_force_visco_ac_gpu(displ, jacodet, xkappa, Dfactor_k, att_mem_eps,
                                             conn, ddchi, nsls, ispec_start, nspec_used,
                                             elem_offset);
        return;
    }

    if(nspec_used <= 0) {
        return;
    }

    const Real* __restrict wgll = libgll::wgll_elem.data();
    for(int idx = 0; idx < nspec_used * constants::NGLLEM; ++idx) {
        const int local = idx / constants::NGLLEM;
        const int igll = idx - local * constants::NGLLEM;
        const int ispec = ispec_start + local;
        const int ielem = ispec + elem_offset;
        const int inode = conn(ispec, igll);

        const Real div_u = displ(ispec, 0, igll) + displ(ispec, 1, igll) + displ(ispec, 2, igll);
        Real div_mem = (Real)0.0;
        for(int p = 0; p < nsls; ++p) {
            div_mem += Dfactor_k(ispec, p, igll) * att_mem_eps(ispec, p, 0, igll);
        }

        const Real div_total = div_u + div_mem;
        const Real contrib = -xkappa(ispec, igll) * div_total * jacodet(ielem, igll) * wgll[igll];
        ddchi(inode) += contrib;
    }
}

} // namespace kernels
} // namespace WaveSem3D