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

// Device counterparts; the real kernels live in gpu/acoustic.cu. Without WSEM_USE_GPU
// these are no-op stubs so the host dispatch below can call them unconditionally.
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
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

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
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_internal_force_from_displ_ac_gpu(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

// merged displacement + force (gpu/acoustic.cu)
void compute_internal_force_ac_gpu(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,2> chi_wd,
    View<Real,3>       displ,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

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
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_att_ddchi_rhs_ac_gpu(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd,
    View<Real,3>       att_ddchi_rhs)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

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
#ifndef WSEM_USE_GPU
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
 * @brief evaluate the PML N right hand side for the RK scheme, dN_i/dt = -beta_i N_i + grad_i,
 *        or dN_{li}/dt = -beta_l N_{li} + grad_i for the curvilinear system (CPML.pdf 3.20/3.22)
 * @param ie current element index
 * @param q current quadrature point index
 * @param grad gradient of chi at the current quadrature point, NDIM entries
 * @param coef PML time coefficients, shape(nspec_pml,1,NDIM,NGLLEM); coef(ie,0,l,q) is beta_l
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param N_rhs output time derivative, same shape as N
 */
void compute_N_rhs(
    int ie,int q,
    const Real *__restrict grad,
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
#ifndef WSEM_USE_CURVSYS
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
 * @brief one element of compute_displ_ac: gather chi (plus the weak-discontinuity
 *        jump), differentiate, write u = grad(chi)/rho.
 *        Shared by compute_displ_ac and compute_internal_force_ac.
 */
static inline void
displ_elem_ac(int ispec, int offset,
              View<const Real,1> chi,
              View<const Real,2> xrho,
              View<const Real,4> jacomat,
              View<const int,2>  conn,
              View<const int,1> elem_look_up_wd,
              View<const int,2> conn_wd,
              View<const Real,2> chi_wd,
              View<Real,3>       displ)
{
    const Real* __restrict hp = libgll::hprime.data();

    // per-element gather buffer for chi at every GLL point
    alignas(32) Real chi_local[NGLLEM];
    alignas(32) Real dchidxi[NDIM][NGLLEM];

    const int ielem = ispec + offset;
    // elem_lookup is built per physics batch, sized nspec and keyed on
    // ispec = ielem - offset (BCManager::prepare_discontinuity_bc_)
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;

    // gather this element's chi values once
    for(int q = 0; q < NGLLEM; ++q) {
        chi_local[q] = chi(conn(ispec, q));

        // add contribution from weak discontinuity if this element is on a weak discontinuity
        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ispec);
            int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
                // conn_wd stores iface0*NGLLSF + igll2, and chi_wd is
                // shape(nfaces,NGLLSF) -- keyed on the FACE, not on ispec_wd
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                chi_local[q] += chi_wd(iface0, igll2);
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

        displ(ispec, 0, q) = rhoinv * (dchi_dx * jacomat(ielem,0,0,q) +
                                       dchi_dy * jacomat(ielem,1,0,q) +
                                       dchi_dz * jacomat(ielem,2,0,q));
        displ(ispec, 1, q) = rhoinv * (dchi_dx * jacomat(ielem,0,1,q) +
                                       dchi_dy * jacomat(ielem,1,1,q) +
                                       dchi_dz * jacomat(ielem,2,1,q));
        displ(ispec, 2, q) = rhoinv * (dchi_dx * jacomat(ielem,0,2,q) +
                                       dchi_dy * jacomat(ielem,1,2,q) +
                                       dchi_dz * jacomat(ielem,2,2,q));
    }
}

/**
 * @brief fluid displacement u = grad(chi)/rho at the regular (non-PML) elements.
 *
 * @param chi input acoustic potential, shape (ndof)
 * @param xrho density at every GLL point, shape (nspec, N)
 * @param jacomat jacobian matrix, shape (nspec, NDIM, NDIM, N) jaco(a,b) = d xi_a / d x_b
 * @param conn connectivity, shape (nspec, NGLLEM)
 * @param elem_look_up_wd shape (nspec), mapping from element index to discontinuity element index, -1 if not on weak discontinuity
 * @param conn_wd shape (nspec_wd, NGLLEM), connectivity for weak discontinuity elements
 * @param chi_wd shape (nspec_wd, NGLLSF), acoustic potential on weak discontinuity elements
 * @param displ  output displacement, shape (nspec, NDIM, N)
 * @param ispec_start starting spec index (inclusive)
 * @param nspec_used number of specs to use
 * @param offset offset to convert material index to global element index
 * @param gpu_mode dispatch to the GPU implementation
 */
void compute_displ_ac(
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
    int offset,
    bool gpu_mode
)
{
    if(nspec_used <= 0) return;

    if(gpu_mode) {
        compute_displ_ac_gpu(
            chi,xrho,jacomat,conn,
            elem_look_up_wd,conn_wd,chi_wd,
            displ,
            ispec_start,nspec_used,offset
        );
        return;
    }

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        displ_elem_ac(ispec, offset, chi, xrho, jacomat, conn,
                      elem_look_up_wd, conn_wd, chi_wd, displ);
    }
}

/**
 * @brief fluid displacement inside the PML, u_i = 1/rho (Rsum_i grad_i + Rtrans_i N_i)
 *        in Cartesian coordinates, or u_i = 1/rho (Rsum_{ij} grad_j + sum_l Rtrans_{lij} N_{lj})
 *        under WSEM_USE_CURVSYS (CPML.pdf 3.20/3.22).
 *
 * Also advances the memory vector N: the analytic convolution recurrence under Newmark,
 * or dN/dt into pml_N_rhs under RK, where the integrator owns pml_N itself.
 *
 * NOTE unlike ElasticSolver's compute_pml_strain_el, this keeps the weak-discontinuity
 * gather. The elastic PML path drops it, i.e. it assumes no discontinuity ever lies
 * inside the absorbing layer; preserving it here keeps the fluid behaviour byte-identical
 * to the single templated routine this was split out of.
 *
 * @param chi input acoustic potential, shape (ndof)
 * @param xrho density at every GLL point, shape (nspec, N)
 * @param jacomat jacobian matrix, shape (nspec, NDIM, NDIM, N) jaco(a,b) = d xi_a / d x_b
 * @param conn connectivity, shape (nspec, NGLLEM)
 * @param elem_look_up_wd shape (nspec), mapping from element index to discontinuity element index, -1 if not on weak discontinuity
 * @param conn_wd shape (nspec_wd, NGLLEM), connectivity for weak discontinuity elements
 * @param chi_wd shape (nspec_wd, NGLLSF), acoustic potential on weak discontinuity elements
 * @param pml_time_coef convolution coefficients, shape(nspec_abs,3,NDIM,N) under Newmark;
 *                      shape(nspec_abs,1,NDIM,N) holding beta_l under RK
 * @param Rsum instantaneous transform matrix, shape(nspec_abs,NDIM/NDIM^2,N)
 * @param Rtrans convolution transform matrix, shape(nspec_abs,NDIM/NDIM^3,N)
 * @param displ  output displacement, shape (nspec, NDIM, N)
 * @param pml_chi_grad previous-step grad(chi), shape (nspec_abs, NDIM, N); read then
 *                     overwritten by the Newmark recurrence, UNUSED under RK
 * @param pml_N memory vector N, shape(nspec_abs,NDIM/NDIM^2,N)
 * @param pml_N_rhs RK only: the dN/dt slot of y_rhs, same shape as pml_N. Empty under Newmark
 * @param ispec_start starting spec index (inclusive)
 * @param nspec_used number of specs to use
 * @param offset offset to convert material index to global element index
 * @param offset_pml offset to convert spec index to abs element index for PML
 * @param is_rk select the RK (derivative) path rather than the Newmark recurrence
 * @param gpu_mode dispatch to the GPU implementation
 */
void compute_pml_displ_ac(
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
    const bool is_rk,bool gpu_mode
)
{
    if(nspec_used <= 0) return;

    if(gpu_mode) {
        compute_pml_displ_ac_gpu(
            chi,xrho,jacomat,conn,
            elem_look_up_wd,conn_wd,chi_wd,
            pml_time_coef,Rsum,Rtrans,
            displ,pml_chi_grad,pml_N,pml_N_rhs,
            ispec_start,nspec_used,offset,offset_pml,is_rk
        );
        return;
    }

    const Real* __restrict hp = libgll::hprime.data();

    // per-element gather buffer for chi at every GLL point
    alignas(32) Real chi_local[NGLLEM];
    alignas(32) Real dchidxi[NDIM][NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        const int ispec_pml = ispec - offset_pml;
        // elem_lookup is built per physics batch, sized nspec and keyed on
        // ispec = ielem - offset (BCManager::prepare_discontinuity_bc_)
        const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;

        // gather this element's chi values once
        for(int q = 0; q < NGLLEM; ++q) {
            chi_local[q] = chi(conn(ispec, q));

            // add contribution from weak discontinuity if this element is on a weak discontinuity
            if(has_wd) {
                const int ispec_wd = elem_look_up_wd(ispec);
                int idx = conn_wd(ispec_wd, q);
                if(idx >= 0) {
                    // conn_wd stores iface0*NGLLSF + igll2, and chi_wd is
                    // shape(nfaces,NGLLSF) -- keyed on the FACE, not on ispec_wd
                    int iface0 = idx / NGLL2;
                    int igll2 = idx - iface0 * NGLL2;
                    chi_local[q] += chi_wd(iface0, igll2);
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

            if(!is_rk) {
                update_pml_N(
                    ispec_pml, q, temp,pml_chi_grad,
                    pml_time_coef, pml_N
                );
            }
            else {
                // the rk integrator advances pml_N itself, so only evaluate dN/dt
                compute_N_rhs(
                    ispec_pml, q, temp,
                    pml_time_coef, pml_N, pml_N_rhs
                );
            }

            compute_pml_displ(
                ispec_pml, q, rhoinv, temp,
                Rsum, Rtrans, pml_N,
                displ(ispec,0,q), displ(ispec,1,q), displ(ispec,2,q)
            );
        }
    }
}

/**
 * @brief one element of compute_internal_force_from_displ_ac: weak-form divergence of u,
 *        scattered into force. Shared by compute_internal_force_from_displ_ac and
 *        compute_internal_force_ac.
 */
static inline void
force_elem_ac(int ispec, int offset,
              View<const Real,3> displ,
              View<const Real,2> jacodet,
              View<const Real,4> jacomat,
              View<const int,2>  conn,
              View<Real,1>       force)
{
    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    const Real* __restrict hpT = libgll::hprimeT.data();
    alignas(32) Real u[NDIM][NGLLEM];
    alignas(32) Real temp[NDIM][NGLLEM];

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
void compute_internal_force_from_displ_ac(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset,bool gpu_mode)
{
    if(gpu_mode) {
        compute_internal_force_from_displ_ac_gpu(displ, jacodet, jacomat, conn, force,
                                      ispec_start, nspec_used, offset);
        return;
    }

    if(nspec_used <= 0) {
        return;
    }

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        force_elem_ac(ispec, offset, displ, jacodet, jacomat, conn, force);
    }
}

/**
 * @brief fluid displacement and internal force of the regular elements in one pass:
 *        the same result as compute_displ_ac followed by compute_internal_force_from_displ_ac,
 *        with displ still written (the force part reads it back while it is in cache;
 *        on the GPU u comes straight from the registers).
 *
 * Arguments as in compute_displ_ac and compute_internal_force_from_displ_ac; force is
 * accumulated into. compute_displ_ac stays for the callers that need u alone
 * (checkpoint subsampling, snapshots, TASI).
 */
void compute_internal_force_ac(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,2> chi_wd,
    View<Real,3>       displ,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;

    if(gpu_mode) {
        compute_internal_force_ac_gpu(chi, xrho, jacodet, jacomat, conn,
                                   elem_look_up_wd, conn_wd, chi_wd, displ, force,
                                   ispec_start, nspec_used, offset);
        return;
    }

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        displ_elem_ac(ispec, offset, chi, xrho, jacomat, conn,
                      elem_look_up_wd, conn_wd, chi_wd, displ);
        force_elem_ac(ispec, offset, displ, jacodet, jacomat, conn, force);
    }
}

/**
 * @brief the interface jump of CPML.pdf (8.17) at element-local node q, or 0.
 *
 * The negative-side memory equation is driven by chi..^- = chi..^+ + Delta chi..Gamma,
 * so every element inside the discontinuity box must add the jump at its interface
 * nodes before the g^p recurrence sees it. conn_wd stores iface0*NGLLSF + igll2 and
 * the wd fields are keyed on the FACE, decoded exactly as compute_displ_ac() does.
 * Component 0 is the only one: the fluid BC field is the scalar potential, ncomp = 1.
 */
static inline Real wd_jump_(int ispec_wd, int q,
                            View<const int,2> conn_wd,
                            View<const Real,3> field_wd)
{
    if(ispec_wd < 0) return (Real)0;
    const int idx = conn_wd(ispec_wd, q);
    if(idx < 0) return (Real)0;
    const int iface0 = idx / NGLL2;
    const int igll2  = idx - iface0 * NGLL2;
    return field_wd(iface0, igll2, 0);
}

/**
 * @brief both interface jumps at element-local node q in a single conn_wd decode.
 *
 * The Newmark recurrence needs Delta chi..Gamma at step n and n+1 at the SAME point,
 * so the element, the node and therefore the (iface0, igll2) decode are shared; only
 * the field differs. Doing it once halves the conn_wd traffic and the integer divide.
 */
static inline void wd_jump2_(int ispec_wd, int q,
                             View<const int,2> conn_wd,
                             View<const Real,3> field_a,
                             View<const Real,3> field_b,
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
 * @brief attenuation memory force, the second RHS term of CPML.pdf (7.18).
 *
 * The Newmark update (7.15) couples chi..n+1 to g^p_n+1, and eliminating the memory
 * blocks by a Schur complement gives (7.18),
 *
 *     chi..n+1 = (M_U + Gamma M_R)^-1 [ f_n+1 - M_R sum_p a_p w_p (alpha_p g^p_n
 *                                                              + beta~_p chi..n) ].
 *
 * The implicit half, Gamma = sum_p a_p w_p gamma~_p, is already folded into the mass
 * matrix by compute_mass_matrix(), so what is left is to SUBTRACT the explicit half
 * from the assembled force before the mass inverse. That is what this does.
 *
 * M_R is never formed. Its action is applied element by element exactly the way
 * compute_internal_force_from_displ_ac() applies K -- gather the nodal fields, weight by
 * w_q * jacodet at each GLL point, scatter back -- so the J_R that jumps across
 * element boundaries stays inside the element that owns it, which is precisely the
 * averaging the assembled (row-summed) matrix would produce. Per point,
 *
 *     Dfactor_k(ispec,p,q) / xkappa(ispec,q) = J_R a_p w_p,
 *
 * because Dfactor_k tabulates (J_R/J_0) a_p w_p and J_0 = 1/kappa; this mirrors the
 * kappa_inv weighting compute_mass_matrix() uses for the same reason.
 *
 * UNDER RK none of that elimination happens: the integrator owns g^p, the stage value
 * is already in att_ddchi, and the semi-discrete system is just (7.14),
 *
 *     M_U chi.. + M_R sum_p a_p w_p g^p + K chi = S,
 *
 * so the term to subtract is the same element-wise action of M_R applied to g^p
 * directly, with no alpha_p/beta~_p and no ddchi_prev (which is not even allocated).
 * That is the only difference between the two branches. The mass matrix likewise
 * drops Gamma under RK, leaving M_U alone.
 *
 * @param att_ddchi  memory variables g^p, ELEMENT-WISE, shape(nspec,NSLS,N); step n
 *                   under Newmark, the current stage value under RK. Element-wise
 *                   because (8.17) drives the negative side of a discontinuity with
 *                   chi..^- = chi..^+ + Delta chi..Gamma, so g^p jumps across Gamma
 *                   and no longer lives in the C^0 space of chi
 * @param ddchi_prev chi..n, the acceleration entering this step, shape(ndof).
 *                   UNUSED, and may be empty, when is_rk
 * @param mem_coef   per mechanism, shape(NSLS,3): (alpha_p, beta~_p, gamma~_p) of
 *                   (7.16) under Newmark, where only columns 0 and 1 are read here and
 *                   column 2 lives in the mass matrix; UNUSED under RK
 * @param Dfactor_k  (J_R/J_0) a_p w_p per point, shape(nspec,NSLS,N)
 * @param xkappa     modulus at the reference frequency, shape(nspec,N)
 * @param jacodet    jacobian determinant, shape(nelmnts,N), indexed by the GLOBAL element
 * @param conn       connectivity, shape(nspec,N)
 * @param elem_look_up_wd ispec -> ispec_wd, shape(nspec), -1 off the discontinuity;
 *                   EMPTY when there is no discontinuity on this rank
 * @param conn_wd    shape(nspec_wd,NGLLEM), iface0*NGLLSF + igll2 at the interface
 *                   nodes and -1 elsewhere
 * @param ddchi_wd_prev Delta chi..Gamma at step n, shape(nfaces,NGLLSF,1), keyed on the
 *                   FACE like every other wd field. UNUSED when is_rk
 * @param force      force accumulator, shape(ndof); this term is subtracted from it
 * @param ispec_start first element, nspec_used how many, offset ispec -> ielem
 * @param is_rk      true to use the stage value g^p directly, (7.14); false for the
 *                   explicit half of the Newmark elimination, (7.18)
 * @param gpu_mode   dispatch to the GPU implementation
 */
void compute_att_force_ac(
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
    int ispec_start, int nspec_used, int offset,bool is_rk,bool gpu_mode)
{
    if(nspec_used <= 0) return;

    if(gpu_mode) {
        compute_att_force_ac_gpu(
            att_ddchi, ddchi_prev, mem_coef, Dfactor_k, xkappa, jacodet, conn,
            elem_look_up_wd, conn_wd, ddchi_wd_prev,
            force, ispec_start, nspec_used, offset, is_rk
        );
        return;
    }

    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    const int nsls = static_cast<int>(att_ddchi.extent(1));
    const bool has_wd = elem_look_up_wd.size() > 0 && ddchi_wd_prev.size() > 0;

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        const int ispec_wd = has_wd ? elem_look_up_wd(ispec) : -1;

        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            const Real jw = wgll3d[q] * jacodet(ielem, q);

            // sum_p a_p w_p g^p weighted by J_R -- with g^p taken as the stage
            // value (rk) or as its explicit Newmark predictor alpha_p g^p_n +
            // beta~_p chi..n. The branch is on a scheme-wide flag, so it predicts
            // perfectly and costs nothing here.
            Real acc = 0.;
            if(is_rk) {
                for(int p = 0; p < nsls; ++p) {
                    acc += Dfactor_k(ispec,p,q) * att_ddchi(ispec,p,q);
                }
            }
            else {
                // chi..n as the NEGATIVE side sees it, (8.17): the jump belongs to
                // the predictor as well, because it drives the same g^p.
                const Real a_prev = ddchi_prev(inode) +
                                    wd_jump_(ispec_wd, q, conn_wd, ddchi_wd_prev);
                for(int p = 0; p < nsls; ++p) {
                    const Real v = mem_coef(p,0) * att_ddchi(ispec,p,q)
                                 + mem_coef(p,1) * a_prev;
                    acc += Dfactor_k(ispec,p,q) * v;
                }
            }

            force(inode) -= jw * acc / xkappa(ispec,q);
        }
    }
}

/**
 * @brief RK counterpart of update_att_ddchi_ac: the right-hand side of CPML.pdf (7.12).
 *
 *     d(g^p)/dt = -w_p g^p + chi..
 *
 * Under RK the g^p live inside the state vector y and the integrator advances them, so
 * the kernels only ever write their time derivative into the matching slot of y_rhs --
 * exactly the pairing pml_M/pml_M_rhs and pml_N/pml_N_rhs use.
 *
 * Like the Newmark update this must run AFTER the mass inverse, because the driving
 * term is chi.. and not the raw force. It ASSIGNS y_rhs rather than accumulating, so
 * the attenuation block needs no clearing in rk_update(istage,0,dt).
 *
 * @param att_ddchi     g^p at the current stage, shape(nspec,NSLS,N)
 * @param ddchi         chi.. at the current stage, shape(ndof)
 * @param mem_coef      shape(NSLS,3); under RK column 0 holds w_p (see prepare_att_arrays)
 * @param conn          connectivity, shape(nspec,N)
 * @param elem_look_up_wd ispec -> ispec_wd, shape(nspec); EMPTY without a discontinuity
 * @param conn_wd       shape(nspec_wd,NGLLEM), see compute_att_force_ac
 * @param ddchi_wd      Delta chi..Gamma at this stage, shape(nfaces,NGLLSF,1)
 * @param att_ddchi_rhs output d(g^p)/dt, shape(nspec,NSLS,N)
 * @param gpu_mode      dispatch to the GPU implementation
 */
void compute_att_ddchi_rhs_ac(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd,
    View<Real,3>       att_ddchi_rhs,
    bool gpu_mode)
{
    if(att_ddchi.size() == 0) return;

    if(gpu_mode) {
        compute_att_ddchi_rhs_ac_gpu(att_ddchi, ddchi, mem_coef, conn,
                                     elem_look_up_wd, conn_wd, ddchi_wd,
                                     att_ddchi_rhs);
        return;
    }

    const int nspec = static_cast<int>(att_ddchi.extent(0));
    const int nsls  = static_cast<int>(att_ddchi.extent(1));
    const bool has_wd = elem_look_up_wd.size() > 0 && conn_wd.size() > 0 &&
                        ddchi_wd.size() > 0;

    // chi.. gathered to this element's GLL points once, so the mechanism loop below
    // can run q-innermost: att_ddchi(ispec,p,.) is contiguous in q, which vectorizes,
    // whereas p-innermost strides by N and cannot.
    alignas(32) Real a[NGLLEM];

    for(int ispec = 0; ispec < nspec; ++ispec) {
        const int ispec_wd = has_wd ? elem_look_up_wd(ispec) : -1;

        for(int q = 0; q < NGLLEM; ++q) {
            a[q] = ddchi(conn(ispec,q)) + wd_jump_(ispec_wd, q, conn_wd, ddchi_wd);
        }

        for(int p = 0; p < nsls; ++p) {
            const Real wp = mem_coef(p,0);
            const Real* __restrict g   = &att_ddchi(ispec,p,0);
            Real* __restrict       rhs = &att_ddchi_rhs(ispec,p,0);
            for(int q = 0; q < NGLLEM; ++q) {
                rhs[q] = -wp * g[q] + a[q];
            }
        }
    }
}

/**
 * @brief advance the nodal memory variables one Newmark step, CPML.pdf (7.15) line 4.
 *
 *     g^p_n+1 = alpha_p g^p_n + beta~_p chi..n + gamma~_p chi..n+1,
 *
 * the analytic (exponential) integration (7.16) of the local ODE (7.12). Must run
 * AFTER the mass inverse has produced chi..n+1: (7.15) is implicit in it, and the
 * gamma~_p term is exactly the coupling that compute_att_force_ac()/compute_mass_matrix()
 * eliminated by the Schur complement (7.18). Running it before would use the previous
 * step's acceleration twice and silently drop one order.
 *
 * Purely local -- no derivatives, no material factor, no quadrature. That is the point
 * of leaving J_R outside the definition of g^p (see (7.11) and the regularity remark
 * that follows it): the driving term is chi.. alone with unit coefficient and the w_p
 * are global, so this is NSLS independent scalar recurrences and every material
 * property stays in the weighted mass matrices. The loop is over (element, GLL point)
 * rather than over dofs only because of the interface jump of (8.17): away from a
 * discontinuity every element sharing a dof writes the same value, which is exactly
 * the C^0 field the nodal version used to store.
 *
 * @param att_ddchi g^p, shape(nspec,NSLS,N), updated in place: g^p_n in, g^p_n+1 out
 * @param ddchi_prev chi..n, shape(ndof)
 * @param ddchi      chi..n+1, shape(ndof)
 * @param mem_coef   per mechanism (alpha_p, beta~_p, gamma~_p) of (7.16), shape(NSLS,3)
 * @param conn       connectivity, shape(nspec,N)
 * @param elem_look_up_wd ispec -> ispec_wd, shape(nspec); EMPTY without a discontinuity
 * @param conn_wd    shape(nspec_wd,NGLLEM), see compute_att_force_ac
 * @param ddchi_wd_prev Delta chi..Gamma at step n,   shape(nfaces,NGLLSF,1)
 * @param ddchi_wd      Delta chi..Gamma at step n+1, shape(nfaces,NGLLSF,1)
 * @param gpu_mode   dispatch to the GPU implementation
 */
void update_att_ddchi_ac(
    View<Real,3>       att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd_prev,
    View<const Real,3> ddchi_wd,
    bool gpu_mode)
{
    if(att_ddchi.size() == 0) return;

    if(gpu_mode) {
        update_att_ddchi_ac_gpu(att_ddchi, ddchi_prev, ddchi, mem_coef, conn,
                                elem_look_up_wd, conn_wd, ddchi_wd_prev, ddchi_wd);
        return;
    }

    const int nspec = static_cast<int>(att_ddchi.extent(0));
    const int nsls  = static_cast<int>(att_ddchi.extent(1));
    const bool has_wd = elem_look_up_wd.size() > 0 && conn_wd.size() > 0 &&
                        ddchi_wd.size() > 0 && ddchi_wd_prev.size() > 0;

    // chi..n and chi..n+1 gathered to this element's GLL points once, so the mechanism
    // loop below can run q-innermost: att_ddchi(ispec,p,.) is contiguous in q, which
    // vectorizes, whereas p-innermost strides by N and cannot. The gather itself is
    // done exactly as often as before -- once per point, not once per (point,mechanism).
    alignas(32) Real a_prev[NGLLEM], a_cur[NGLLEM];

    for(int ispec = 0; ispec < nspec; ++ispec) {
        const int ispec_wd = has_wd ? elem_look_up_wd(ispec) : -1;

        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec,q);
            // both accelerations are the negative-side ones on the interface, (8.17);
            // one conn_wd decode serves both, the point being the same
            Real jp, jc;
            wd_jump2_(ispec_wd, q, conn_wd, ddchi_wd_prev, ddchi_wd, jp, jc);
            a_prev[q] = ddchi_prev(inode) + jp;
            a_cur[q]  = ddchi(inode)      + jc;
        }

        for(int p = 0; p < nsls; ++p) {
            const Real c0 = mem_coef(p,0), c1 = mem_coef(p,1), c2 = mem_coef(p,2);
            Real* __restrict g = &att_ddchi(ispec,p,0);
            for(int q = 0; q < NGLLEM; ++q) {
                g[q] = c0 * g[q] + c1 * a_prev[q] + c2 * a_cur[q];
            }
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D