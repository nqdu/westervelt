#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"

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
template<bool PML>
void compute_displ_ac_gpu(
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
    View<Real,3> pml_mem_N,
    int ispec_start,
    int nspec_used,
    int offset,
    int offset_pml
)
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
void update_pml_N(
    int ie,int q,
    const Real *__restrict grad,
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
void compute_pml_displ(
    int ie,int q,
    const Real rhoinv,
    const Real* __restrict grad,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,3> N,
    Real &ux, Real &uy, Real &uz
)
{
#ifndef USE_CURVSYS
    ux = Rsum(ie,0,q) * grad[0]+ Rtrans(ie,0,q) * N(ie,0,q);
    uy = Rsum(ie,1,q) * grad[1] + Rtrans(ie,1,q) * N(ie,1,q);
    uz = Rsum(ie,2,q) * grad[2] + Rtrans(ie,2,q) * N(ie,2,q);
#else
    ux = 0; uy = 0; uz = 0;
    for(int j = 0; j < NDIM; j ++) {
        ux += Rsum(ie,0*NDIM+j,q) * grad[j];
        uy += Rsum(ie,1*NDIM+j,q) * grad[j];
        uz += Rsum(ie,2*NDIM+j,q) * grad[j];
    }
    auto Rt = ViewFixed<const Real,NDIM,NDIM,NDIM,NGLLEM>(&Rtrans(ie,0,0));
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

} // namespace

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
 * @tparam PML whether PML is enabled
 */
template<bool PML>
void compute_displ_ac(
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
    View<Real,3> pml_mem_N,
    int ispec_start,
    int nspec_used,
    int offset,
    int offset_pml,bool gpu_mode
)
{
    if(gpu_mode) {
        compute_displ_ac_gpu<PML>(
            chi,xrho,jacomat,conn,
            elem_look_up_wd,conn_wd,chi_wd,
            pml_time_coef,Rsum,Rtrans,
            displ,pml_chi_grad,pml_mem_N,
            ispec_start,nspec_used,offset,offset_pml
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
                const int ispec_wd = elem_look_up_wd(ispec);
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
            Real temp[NDIM];

            temp[0] = dchi_dx * jacomat(ielem,0,0,q) + 
                      dchi_dy * jacomat(ielem,1,0,q) + 
                      dchi_dz * jacomat(ielem,2,0,q);
            temp[1] = dchi_dx * jacomat(ielem,0,1,q) +
                      dchi_dy * jacomat(ielem,1,1,q) +
                      dchi_dz * jacomat(ielem,2,1,q);
            temp[2] = dchi_dx * jacomat(ielem,0,2,q) +
                      dchi_dy * jacomat(ielem,1,2,q) +
                      dchi_dz * jacomat(ielem,2,2,q);

            if constexpr (PML) {
                update_pml_N(
                    ispec_pml, q, temp,pml_chi_grad,
                    pml_time_coef, pml_mem_N
                );

                compute_pml_displ(
                    ispec_pml, q, rhoinv, temp,
                    Rsum, Rtrans, pml_mem_N,
                    displ(ispec,0,q), displ(ispec,1,q), displ(ispec,2,q)
                );
            }
            else {
                displ(ispec, 0, q) = temp[0] * rhoinv;
                displ(ispec, 1, q) = temp[1] * rhoinv;
                displ(ispec, 2, q) = temp[2] * rhoinv;
            }
        }
    }
}

// instantiate the template for both PML and non-PML cases
template void compute_displ_ac<true>(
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
    View<Real,3> pml_mem_N,
    int ispec_start,
    int nspec_used,
    int offset,
    int offset_pml,bool gpu_mode
);

template void compute_displ_ac<false>(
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
    View<Real,3> pml_mem_N,
    int ispec_start,
    int nspec_used,
    int offset,
    int offset_pml,bool gpu_mode
);

/**
 * @brief compute internal force at each dof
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
    int ispec_start, int nspec_used, int offset,bool gpu_mode)
{
    if(gpu_mode) {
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

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;

        // fill u with displ values for this element
        for(int q = 0; q < NGLLEM; ++q) {
            Real J = wgll3d[q] * jacodet(ielem, q);
            Real u0[NDIM] = { displ(ispec, 0, q), displ(ispec, 1, q), displ(ispec, 2, q) };

            for(int a = 0; a < NDIM; ++a) {
                u[a][q] = J * (u0[0] * jacomat(ielem, a, 0, q) +
                               u0[1] * jacomat(ielem, a, 1, q) +
                               u0[2] * jacomat(ielem, a, 2, q));
            }
        }

        // compute divergence of u
        detail::compute_dchidxi_single(u[0],hpT, 0, temp[0]);
        detail::compute_dchidxi_single(u[1],hpT, 1, temp[1]);
        detail::compute_dchidxi_single(u[2],hpT, 2, temp[2]);

        // compute internal force at every GLL point in this element
        for(int q = 0; q < NGLLEM; ++q) {
            int inode = conn(ispec, q);
            Real contrib = temp[0][q] + temp[1][q] + temp[2][q];
            force(inode) += -contrib;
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
    int nspec_used,bool gpu_mode)
{
    if(gpu_mode) {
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
    int elem_offset,bool gpu_mode)
{
    if(gpu_mode) {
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
    int elem_offset,bool gpu_mode)
{
    if(gpu_mode) {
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