#include "share/quadrature/libgll.hpp"
#include "kernels/acoustic.hpp"

#include "kernels/mxm.hpp"

namespace WaveSem3D
{
namespace kernels
{

void compute_displ_ac(const View<Real,1> chi,
                      const View<Real,4> jacomat,
                      const View<int,2>  conn,
                      View<Real,3>       displ,
                      int ispec_start,
                      int nspec_used,
                      int offset)
{
    constexpr int NDIM = constants::NDIM;
    constexpr int NGLL = libgll::NGLL;
    constexpr int NGLLEM = constants::NGLLEM;
    constexpr int NGLL2 = NGLL * NGLL;
    auto hprime = libgll::hprime;
    static_assert(NDIM == 3, "compute_displ_ac is hardcoded for NDIM == 3");
    if (nspec_used <= 0) return;

    // cache hprime locally; it is independent of the element being processed
    Real hp_local[NGLL][NGLL];
    for(int r = 0; r < NGLL; ++r) {
        for(int c = 0; c < NGLL; ++c) {
            hp_local[r][c] = hprime(r, c);
        }
    }
    const Real* h = &hp_local[0][0];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;

        // gather this element's chi values once
        Real chi_local[NGLLEM];
        for(int q = 0; q < NGLLEM; ++q) {
            chi_local[q] = chi(conn(ispec, q));
        }
        const Real* chi_ptr = chi_local;

        for(int q = 0; q < NGLLEM; ++q) {
            const int k   = q / NGLL2;
            const int ij = q - k * NGLL2;
            const int j   = ij / NGLL;
            const int i   = ij - j * NGLL;

            Real dchidxi[NDIM];
            for(int a = 0; a < NDIM; ++a) {
                detail::compute_dchidxi_single<Real>(
                    chi_ptr, h, i, j, k, a, dchidxi[a]);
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
    const View<Real,3> displ,
    const View<Real,2> mem_coef,
    View<Real,2> att_div_prev,
    View<Real,4> att_mem_eps,
    int nsls,
    int ispec_start,
    int nspec_used)
{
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
    const View<Real,3> displ,
    const View<Real,2> jacodet,
    const View<Real,2> xkappa,
    const View<int,2> conn,
    View<Real,1> ddchi,
    int ispec_start,
    int nspec_used,
    int elem_offset)
{
    if(nspec_used <= 0) {
        return;
    }

    auto wgll = libgll::wgll_elem;
    for(int idx = 0; idx < nspec_used * constants::NGLLEM; ++idx) {
        const int local = idx / constants::NGLLEM;
        const int igll = idx - local * constants::NGLLEM;
        const int ispec = ispec_start + local;
        const int ielem = ispec + elem_offset;
        const int inode = conn(ispec, igll);

        const Real div_u = displ(ispec, 0, igll) + displ(ispec, 1, igll) + displ(ispec, 2, igll);
        const Real contrib = -xkappa(ispec, igll) * div_u * jacodet(ielem, igll) * wgll(igll);
        ddchi(inode) += contrib;
    }
}

void assemble_internal_force_visco_ac(
    const View<Real,3> displ,
    const View<Real,2> jacodet,
    const View<Real,2> xkappa,
    const View<Real,3> Dfactor_k,
    const View<Real,4> att_mem_eps,
    const View<int,2> conn,
    View<Real,1> ddchi,
    int nsls,
    int ispec_start,
    int nspec_used,
    int elem_offset)
{
    if(nspec_used <= 0) {
        return;
    }

    auto wgll = libgll::wgll_elem;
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
        const Real contrib = -xkappa(ispec, igll) * div_total * jacodet(ielem, igll) * wgll(igll);
        ddchi(inode) += contrib;
    }
}

} // namespace kernels
} // namespace WaveSem3D
