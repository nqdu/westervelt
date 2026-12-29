#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"

#include "kernels/mxm.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NGLLEM;
using constants::NDIM;
// Device counterparts of the routines below; the real kernels live in gpu/elastic.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.

// gpu declare
void compute_strain_el_gpu(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const int,1> elem_look_up_wd,
                       View<const int,2> conn_wd,
                       View<const Real,3> displ_wd,
                       View<Real,3> strain,
                       int ispec_start, int nspec_used,
                       int offset)
#ifndef WSEM_USE_GPU // leave stub implementation for GPU functions, so that we can compile the code without GPU support. The actual implementations are in elastic_gpu.cu
{}
#else
;
#endif

template<typename ConstitutiveModel>
void compute_internal_force_from_strain_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
#ifndef WSEM_USE_GPU // leave stub implementation for GPU functions, so that we can compile the code without GPU support. The actual implementations are in elastic_gpu.cu
{}
#else
;
#endif

// merged strain + force (gpu/elastic.cu, metal/elastic.metal)
template<typename ConstitutiveModel>
void compute_internal_force_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3>       strain,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/**
 * @brief displacement gradient du_m/dx_n at every GLL point of one element.
 *
 * Two steps: differentiate in reference coordinates (three calls to
 * compute_dudxi_single, one per reference direction), then apply the chain rule with
 * the inverse Jacobian. Both outputs are kept because the caller needs the reference
 * derivatives as scratch and the physical gradient as the result.
 *
 * @param ielem   GLOBAL mesh element id -- jacomat is indexed globally, unlike the
 *                per-rank `ispec` used for displ/conn/strain
 * @param u       nodal displacement gathered for this element, [component][q]
 * @param hp      GLL differentiation matrix libgll::hprime, flat NGLL*NGLL
 * @param jacomat inverse Jacobian, shape(nspec_global,NDIM,NDIM,N);
 *                jacomat(ielem,a,n,q) = d(xi_a)/d(x_n)
 * @param dudx    OUT scratch: reference derivatives d(u_m)/d(xi_a) as [m][a][q]
 * @param G       OUT physical gradient G[m][n][q] = d(u_m)/d(x_n); NOT symmetrised --
 *                the caller forms the Voigt strain, or hands G to the PML routines
 *                which need the full unsymmetric tensor
 */
void compute_dudx(
    int ielem,
    const Real u[NDIM][NGLLEM],
    const Real* __restrict hp,
    View<const Real,4> jacomat,
    Real dudx[NDIM][NDIM][NGLLEM],
    Real G[NDIM][NDIM][NGLLEM]
)
{
    // compute dudx = du/dx at every GLL point of this element
    detail::compute_dudxi_single(u[0], u[1], u[2], hp, 0, dudx[0][0], dudx[1][0], dudx[2][0]);
    detail::compute_dudxi_single(u[0], u[1], u[2], hp, 1, dudx[0][1], dudx[1][1], dudx[2][1]);
    detail::compute_dudxi_single(u[0], u[1], u[2], hp, 2, dudx[0][2], dudx[1][2], dudx[2][2]);

    // compute strain at every GLL point of this element. q = i + NGLL*(j+NGLL*k)
    // walks 0..NGLLEM contiguously, and dudx/jacomat/strain are all
    // q-contiguous. Build the full gradient G[m][n][q] with one small (few-stream)
    // vectorisable loop per component, then store; this keeps each loop's live
    // register pressure low enough for the vectoriser (cf. compute_pml_strain).
    const Real* __restrict J = &jacomat(ielem, 0, 0, 0);   // [(a*NDIM+n)*NGLLEM + q]

    // G[m][n][q] = sum_a dudx[m][a][q] * jacomat(ielem,a,n,q)
    for(int m = 0; m < NDIM; ++m) {
    for(int n = 0; n < NDIM; ++n) {
        const Real* __restrict dm0 = &dudx[m][0][0];
        const Real* __restrict dm1 = &dudx[m][1][0];
        const Real* __restrict dm2 = &dudx[m][2][0];
        const Real* __restrict j0 = J + (0*NDIM+n)*NGLLEM;
        const Real* __restrict j1 = J + (1*NDIM+n)*NGLLEM;
        const Real* __restrict j2 = J + (2*NDIM+n)*NGLLEM;
        Real* __restrict g = &G[m][n][0];
        for(int q = 0; q < NGLLEM; ++q) {
            g[q] = dm0[q]*j0[q] + dm1[q]*j1[q] + dm2[q]*j2[q];
        }
    }} 
}


/**
 * @brief one element of compute_strain_el: gather the displacement (plus the
 *        weak-discontinuity jump), differentiate, write the Voigt strain.
 *        Shared by compute_strain_el and compute_internal_force_el.
 */
static inline void
strain_elem_el(int ispec, int offset,
               View<const Real,2> displ,
               View<const Real,4> jacomat,
               View<const int,2>  conn,
               View<const int,1> elem_look_up_wd,
               View<const int,2> conn_wd,
               View<const Real,3> displ_wd,
               View<Real,3> strain)
{
    constexpr int NGLL2 = libgll::NGLL * libgll::NGLL;
    const Real* __restrict hp = libgll::hprime.data();

    // temporary buffer for strain at every GLL point of this element
    alignas(32) Real u[NDIM][NGLLEM], G[NDIM][NDIM][NGLLEM];
    alignas(32) Real dudx[NDIM][NDIM][NGLLEM];

    const int ielem = ispec + offset;
    // elem_lookup is built per physics batch, sized nspec and keyed on
    // ispec = ielem - offset (BCManager::prepare_discontinuity_bc_)
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;

    Real* __restrict S = &strain(ispec, 0, 0);            // [c*NGLLEM + q]

    // copy displacements at every GLL point of this element
    for(int q = 0; q < NGLLEM; ++q) {
        const int ig = conn(ispec, q);
        for(int ic = 0; ic < NDIM; ++ic) {
            u[ic][q] = displ(ig, ic);
        }

        // add contribution from weak discontinuity if this element is on a weak discontinuity
        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ispec);
            int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
                // conn_wd stores iface0*NGLLSF + igll2, and displ_wd is
                // shape(nfaces,NGLLSF,ncomp) -- so it is keyed on the FACE, not
                // on ispec_wd. One element may own several faces of the surface.
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                for(int ic = 0; ic < NDIM; ++ic) {
                    u[ic][q] += displ_wd(iface0, igll2, ic);
                }
            }
        }
    }

    // compute dudx = du/dx at every GLL point of this element
    compute_dudx(ielem, u, hp, jacomat, dudx, G);
    
    // compute the symmetric strain tensor in Voigt form at every GLL point of this element
    constexpr Real half = static_cast<Real>(0.5);
    for(int q = 0; q < NGLLEM; ++q) {
        S[0*NGLLEM + q] = G[0][0][q]; // xx
        S[1*NGLLEM + q] = G[1][1][q]; // yy
        S[2*NGLLEM + q] = G[2][2][q]; // zz
        S[3*NGLLEM + q] = half * (G[1][2][q] + G[2][1][q]); // yz
        S[4*NGLLEM + q] = half * (G[0][2][q] + G[2][0][q]); // xz
        S[5*NGLLEM + q] = half * (G[0][1][q] + G[1][0][q]); // xy
    }
}

/**
 * @brief Compute symmetric strain tensor (Voigt form) at every GLL point.
 *
 * Voigt order: [xx, yy, zz, yz, xz, xy].
 *
 * @param displ   shape (nnode, ncomp), nodal displacements
 * @param jacomat shape (nspec, NDIM, NDIM, NGLLEM),
 *                jacomat(e, a, b, q) = d xi_a / d x_b
 * @param conn    shape (nspec, NGLLEM)
 * @param elem_look_up_wd shape (nspec), mapping from element index to  discontinuity element index, -1 if not on weak discontinuity
 * @param conn_wd shape (nspec_wd, NGLLEM), connectivity for weak discontinuity elements
 * @param displ_wd shape (nspec_wd, NGLLSF, NDIM), displacements on weak discontinuity elements
 * @param strain  shape (nspec, 6, NGLLEM)
 * @param ispec_start starting spec index (inclusive)
 * @param nspec_used  number of specs to use
 * @param offset      offset to convert spec index to element index
 * @param offset_pml offset to convert spec index to abs element index for PML
 */
void compute_strain_el(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const int,1> elem_look_up_wd,
                       View<const int,2> conn_wd,
                       View<const Real,3> displ_wd,
                       View<Real,3> strain,
                       int ispec_start, int nspec_used,
                       int offset,
                       bool gpu_mode
)
{
    if (nspec_used <= 0) return;

    if(gpu_mode) {
        compute_strain_el_gpu(
            displ, jacomat, conn, 
            elem_look_up_wd, conn_wd, displ_wd, 
            strain,
            ispec_start, nspec_used, offset
        );
        return;
    }

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        strain_elem_el(ispec, offset, displ, jacomat, conn,
                       elem_look_up_wd, conn_wd, displ_wd, strain);
    }
}

// The attenuation memory variables are advanced inside ViscoElastic::compute_stress_element
// (see kernels/constituitive.cpp), not by a routine of their own: they are constitutive
// state, and updating them there lets the stress reuse the att_eps load instead of
// paying for a second pass over it.

/**
 * @brief one element of compute_internal_force_from_strain_el: stress from the strain, contract
 *        with the shape-function gradients, scatter into force.
 *        Shared by compute_internal_force_from_strain_el and compute_internal_force_el.
 */
template<typename ConstitutiveModel>
static inline void
force_elem_el(const ConstitutiveModel& model, int ispec, int offset,
              View<const Real,3> strain,
              View<const Real,2> jacodet,
              View<const Real,4> jacomat,
              View<const int,2>  conn,
              View<Real,2>       force)
{
    // get pointers. Carry the full 3-D quadrature weight wgll_elem(q) on sh_u and
    // contract with the plain hprimeT: hprime_wgllT(j,i) = hprimeT(j,i)*wgll(i) bakes
    // the summed-index weight into the operator, so weighting sh_u by all three
    // weights and using hprimeT is equivalent — and wgll_elem has no ic dependence,
    // which lifts the whole weight out of the ic loop (cf. compute_pml_internal_force_from_strain_el).
    const Real* __restrict hpT    = libgll::hprimeT.data();
    const Real* __restrict wgll3d = libgll::wgll_elem.data();

    // temporary buffer for stress at every GLL point of this element
    using namespace constants;
    alignas(32) Real sigma[6][NGLLEM];
    alignas(32) Real sh_force[NDIM][NGLLEM] = {};
    alignas(32) Real sh_u[NDIM][NGLLEM];
    alignas(32) Real temp[NDIM][NGLLEM];
    alignas(32) Real wtmp[NGLLEM];

    const int ielem = ispec + offset;

    model.compute_stress_element(ispec, &strain(ispec, 0, 0), sigma);

    // q-contiguous per-element blocks for the jacobian, via raw restrict pointers
    const Real* __restrict Jd = &jacodet(ielem, 0);        // [q]
    const Real* __restrict J  = &jacomat(ielem, 0, 0, 0);  // [(ic*NDIM+d)*NGLLEM + q]

    // integration weight: independent of ic, so compute it once per element
    for(int q = 0; q < NGLLEM; ++q) wtmp[q] = Jd[q] * wgll3d[q];

    // loop over spatial dimensions to compute force at every GLL point of this element
    for(int ic = 0; ic < NDIM; ++ic) {
        const Real* __restrict jx = J + (ic*NDIM+0)*NGLLEM;
        const Real* __restrict jy = J + (ic*NDIM+1)*NGLLEM;
        const Real* __restrict jz = J + (ic*NDIM+2)*NGLLEM;

        // sh_u[i] = (sigma . jac_column_ic) * weight, split into small few-stream
        // loops over q so each one vectorises.
        for(int q = 0; q < NGLLEM; ++q)
            sh_u[0][q] = (sigma[0][q]*jx[q] + sigma[5][q]*jy[q] + sigma[4][q]*jz[q]) * wtmp[q];
        for(int q = 0; q < NGLLEM; ++q)
            sh_u[1][q] = (sigma[5][q]*jx[q] + sigma[1][q]*jy[q] + sigma[3][q]*jz[q]) * wtmp[q];
        for(int q = 0; q < NGLLEM; ++q)
            sh_u[2][q] = (sigma[4][q]*jx[q] + sigma[3][q]*jy[q] + sigma[2][q]*jz[q]) * wtmp[q];

        // compute force at every GLL point of this element
        detail::compute_dudxi_single(sh_u[0], sh_u[1], sh_u[2], hpT, ic, temp[0], temp[1], temp[2]);

        // accumulate force at every GLL point of this element
        for(int q = 0; q < NGLLEM; ++q) {
            sh_force[0][q] += temp[0][q];
            sh_force[1][q] += temp[1][q];
            sh_force[2][q] += temp[2][q];
        }
    }

    // scatter force at every GLL point of this element to nodes
    for(int q = 0; q < NGLLEM; ++q) {
        const int ig = conn(ispec, q);

        force(ig,0) -= sh_force[0][q];
        force(ig,1) -= sh_force[1][q];
        force(ig,2) -= sh_force[2][q];
    }
}

/**
 * @brief compute elastic internal force at GLL points, then scatter to nodes.
 * @tparam ConstitutiveModel Constitutive model type, e.g. LinearElastic
 * @param model constitutive model instance, provides compute_stress_element()
 * @param strain shape (nspec, 6, NGLLEM), input strain at GLL points
 * @param jacodet shape (nspec, NGLLEM), jacodet is the jacobian determinant times quadrature weight at GLL points
 * @param jacomat shape (nspec, NDIM, NDIM, NGLLEM), jacomat(e, a, b, q) = d xi_a / d x_b
 * @param conn shape (nspec, NGLLEM), connectivity array mapping elements to nodes
 * @param force shape (nnodes, NDIM), output force array
 * @param ispec_start starting element index
 * @param nspec_used number of elements to use
 * @param offset element index offset
 */
template<typename ConstitutiveModel>
void compute_internal_force_from_strain_el(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, 
    int offset,bool gpu_mode)
{
    if(nspec_used <= 0) return;

    if(gpu_mode) {
        compute_internal_force_from_strain_el_gpu(model, strain, jacodet, jacomat, conn, force,
                                      ispec_start, nspec_used, offset);
        return;
    }

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        force_elem_el(model, ispec, offset, strain, jacodet, jacomat, conn, force);
    }
}



/**
 * @brief strain and internal force of the regular elements in one pass: the same
 *        result as compute_strain_el followed by compute_internal_force_from_strain_el, with
 *        strain still written (the force part reads it back while it is in cache;
 *        on the GPU the stress comes straight from the registers).
 *
 * Arguments as in compute_strain_el and compute_internal_force_from_strain_el; force is
 * accumulated into (-=). compute_strain_el stays for the callers that need the
 * strain alone (checkpoint subsampling, TASI).
 */
template<typename ConstitutiveModel>
void compute_internal_force_el(
    const ConstitutiveModel& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3>       strain,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;

    if(gpu_mode) {
        compute_internal_force_el_gpu(model, displ, jacodet, jacomat, conn,
                                    elem_look_up_wd, conn_wd, displ_wd, strain, force,
                                    ispec_start, nspec_used, offset);
        return;
    }

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        strain_elem_el(ispec, offset, displ, jacomat, conn,
                       elem_look_up_wd, conn_wd, displ_wd, strain);
        force_elem_el(model, ispec, offset, strain, jacodet, jacomat, conn, force);
    }
}

// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(M) \
    template void compute_internal_force_from_strain_el<M>( \
        const M& model, \
        View<const Real,3> strain, \
        View<const Real,2> jacodet, \
        View<const Real,4> jacomat, \
        View<const int,2>  conn, \
        View<Real,2>       force, \
        int ispec_start, int nspec_used, int offset,bool gpu_mode);

INSTANTIATE_MODEL(LinearElastic)
INSTANTIATE_MODEL(ViscoElastic)

#undef INSTANTIATE_MODEL
#define INSTANTIATE_MODEL(M) \
    template void compute_internal_force_el<M>( \
        const M& model, \
        View<const Real,2> displ, \
        View<const Real,2> jacodet, \
        View<const Real,4> jacomat, \
        View<const int,2>  conn, \
        View<const int,1>  elem_look_up_wd, \
        View<const int,2>  conn_wd, \
        View<const Real,3> displ_wd, \
        View<Real,3>       strain, \
        View<Real,2>       force, \
        int ispec_start, int nspec_used, int offset, bool gpu_mode);

INSTANTIATE_MODEL(LinearElastic)
INSTANTIATE_MODEL(ViscoElastic)
#undef INSTANTIATE_MODEL

} // namespace kernels
} // namespace WaveSem3D
