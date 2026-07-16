#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"
#include "share/gpu/gpu.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
constexpr int NGLL2 = NGLL * NGLL;

// Device counterparts; the real kernels live in gpu/acoustic.cu. Without USE_GPU
// these are no-op stubs so the host dispatch below can call them unconditionally.
void compute_displ_ac_gpu(View<const Real,1> chi,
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
                      int offset_pml,bool PML)
#ifndef USE_GPU
{}
#else
;
#endif

void compute_internal_force_ac_gpu(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset)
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

/**
 * @brief compute displacement (gradient of chi)/rho at every GLL point.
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
void compute_displ_ac(View<const Real,1> chi,
                      View<const Real,2> xrho,
                      View<const Real,4> jacomat,
                      View<const int,2>  conn,
                      View<const int,1> elem_look_up_wd,
                      View<const int,2> conn_wd,
                      View<const Real,2> chi_wd,
                      View<Real,3>       displ,
                      View<Real,3> pml_chi_grad,
                      int ispec_start,
                      int nspec_used,
                      int offset, 
                      int offset_pml,bool PML
)
{
    if(gpu::GPU_MODE) {
        compute_displ_ac_gpu(
            chi, xrho, jacomat, conn, elem_look_up_wd, conn_wd, chi_wd,
            displ, pml_chi_grad, ispec_start, nspec_used, offset, offset_pml,PML
        );
        return;
    }

    const Real* __restrict hp = libgll::hprime.data();
    if (nspec_used <= 0) return;

    // per-element gather buffer for chi at every GLL point
    alignas(32) Real chi_local[NGLLEM];
    alignas(32) Real dchidxi[NDIM][NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        const int ispec_pml = ispec - offset_pml;
        const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ielem) >= 0;

        // gather this element's chi values once
        for(int q = 0; q < NGLLEM; ++q) {
            chi_local[q] = chi(conn(ispec, q));

            // add contribution from weak discontinuity if this element is on a weak discontinuity
            if(has_wd) {
                const int ispec_wd = elem_look_up_wd(ielem);
                int idx = conn_wd(ispec_wd, q);
                if(idx >= 0) {
                    int iface0 = idx / NGLL2;
                    int igll2 = idx - iface0 * NGLL2;
                    chi_local[q] += chi_wd(ispec_wd, igll2);
                }
            }
        }

        // compute gradient of chi at every GLL point in this element
        detail::compute_du_3comps(
            chi_local,hp, dchidxi[0], dchidxi[1], dchidxi[2]
        );

        // fill u
        for(int q = 0; q < NGLLEM; ++q) {
            Real rhoinv = 1. / xrho(ispec, q);
            Real dchi_dx = dchidxi[0][q];
            Real dchi_dy = dchidxi[1][q];
            Real dchi_dz = dchidxi[2][q];

            Real tempx = dchi_dx * jacomat(ielem,1,1,q) + 
                         dchi_dy * jacomat(ielem,2,1,q) + 
                         dchi_dz * jacomat(ielem,3,1,q);
            Real tempy = dchi_dx * jacomat(ielem,1,2,q) +
                         dchi_dy * jacomat(ielem,2,2,q) +
                         dchi_dz * jacomat(ielem,3,2,q);
            Real tempz = dchi_dx * jacomat(ielem,1,3,q) +
                         dchi_dy * jacomat(ielem,2,3,q) +
                         dchi_dz * jacomat(ielem,3,3,q);

            displ(ispec, 0, q) = tempx * rhoinv;
            displ(ispec, 1, q) = tempy * rhoinv;
            displ(ispec, 2, q) = tempz * rhoinv;

            if(PML) {
                pml_chi_grad(ispec_pml, 0, q) = tempx;
                pml_chi_grad(ispec_pml, 1, q) = tempy;
                pml_chi_grad(ispec_pml, 2, q) = tempz;
            }
        }
    }
}

/**
 * @brief compute internal force at every GLL point, given the displacement at every GLL point.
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
void compute_internal_force_ac(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset)
{
    if(gpu::GPU_MODE) {
        compute_internal_force_ac_gpu(displ, jacodet, jacomat, conn, force,
                                      ispec_start, nspec_used, offset);
        return;
    }

    if(nspec_used <= 0) {
        return;
    }

    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    const Real* __restrict hpT = libgll::hprimeT.data();
    alignas(32) Real u[NDIM][NGLLEM];
    alignas(32) Real temp[NDIM][NGLLEM];
    alignas(32) Real sh_force[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;

        // fetch weighted displacement at every GLL point of this element
        for(int a = 0; a < NDIM; ++a) {
            for(int q = 0; q < NGLLEM; ++q) {
                Real J = jacodet(ielem, q) * wgll3d[q];
                u[a][q] = displ(ispec, a, q) * J;
            }
        }

        // set sh_force to 0
        for(int q = 0; q < NGLLEM; ++q) {
            sh_force[q] = 0;
        }

        // loop 3 components
        for(int a = 0; a < NDIM; ++a) {
            // compute derivative of u[a] at every GLL point
            detail::compute_dudxi_single(
                u[0], u[1], u[2], hpT, a,
                temp[0], temp[1], temp[2]
            );

            for(int q = 0; q < NGLLEM; ++q) {
                Real df = temp[0][q] * jacomat(ielem,a,0,q) +
                          temp[1][q] * jacomat(ielem,a,1,q) +
                          temp[2][q] * jacomat(ielem,a,2,q);
                sh_force[q] += df;
            }
        }

        // scatter to global force
        for(int q = 0; q < NGLLEM; ++q) {
            int inode = conn(ispec, q);
            force(inode) += sh_force[q];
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