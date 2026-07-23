#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"

#include "kernels/mxm.hpp"

namespace WaveSem3D
{
namespace kernels
{

// gpu declare
void compute_strain_el_gpu(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const int,1> elem_look_up_wd,
                       View<const int,2> conn_wd,
                       View<const Real,3> displ_wd,
                       View<Real,3>       strain,
                       View<Real,4>       pml_grad,
                       int ispec_start, int nspec_used, 
                       int offset, int offset_pml,bool PML)
#ifndef USE_GPU // leave stub implementation for GPU functions, so that we can compile the code without GPU support. The actual implementations are in elastic_gpu.cu
{}
#else
;
#endif

          
template<typename ConstitutiveModel>
void compute_internal_force_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
#ifndef USE_GPU // leave stub implementation for GPU functions, so that we can compile the code without GPU support. The actual implementations are in elastic_gpu.cu
{}
#else
;
#endif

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
 * @param pml_grad shape (nspec_abs, NDIM, NDIM, NGLLEM) gradient of shape function in PML, used for computing strain in PML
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
                       View<Real,3>       strain,
                       View<Real,4>       pml_grad,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml,bool PML,bool gpu_mode)
{

    if (nspec_used <= 0) return;

    if(gpu_mode) {
        compute_strain_el_gpu(displ, jacomat, conn, elem_look_up_wd, conn_wd, displ_wd, strain, pml_grad,
                              ispec_start, nspec_used, offset, offset_pml,PML);
        return;
    }

    constexpr int NDIM = constants::NDIM;
    constexpr int NGLL = libgll::NGLL;
    constexpr int NGLLEM = constants::NGLLEM;
    const Real* __restrict hp = libgll::hprime.data();
    constexpr int NGLL2 = NGLL * NGLL;

    // temporary buffer for strain at every GLL point of this element
    alignas(32) Real u[NDIM][NGLLEM];
    alignas(32) Real dudx[NDIM][NDIM][NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ispec_pml = ispec - offset_pml;
        const int ielem = ispec + offset;
        const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ielem) >= 0;

        // copy displacements at every GLL point of this element
        for(int q = 0; q < NGLLEM; ++q) {
            const int ig = conn(ispec, q);
            for(int ic = 0; ic < NDIM; ++ic) {
                u[ic][q] = displ(ig, ic);
            }

            // add contribution from weak discontinuity if this element is on a weak discontinuity
            if(has_wd) {
                const int ispec_wd = elem_look_up_wd(ielem);
                int idx = conn_wd(ispec_wd, q);
                if(idx >= 0) {
                    int iface0 = idx / NGLL2;
                    int igll2 = idx - iface0 * NGLL2;
                    for(int ic = 0; ic < NDIM; ++ic) {
                        u[ic][q] += displ_wd(ispec_wd, igll2, ic);
                    }
                }
            }
        }

        // compute dudx = du/dx at every GLL point of this element
        detail::compute_dudxi_single(u[0], u[1], u[2], hp, 0, dudx[0][0], dudx[1][0], dudx[2][0]);
        detail::compute_dudxi_single(u[0], u[1], u[2], hp, 1, dudx[0][1], dudx[1][1], dudx[2][1]);
        detail::compute_dudxi_single(u[0], u[1], u[2], hp, 2, dudx[0][2], dudx[1][2], dudx[2][2]);

        // compute strain at every GLL point of this element. q = i + NGLL*(j+NGLL*k)
        // walks 0..NGLLEM contiguously, and dudx/jacomat/strain/pml_grad are all
        // q-contiguous. Build the full gradient G[m][n][q] with one small (few-stream)
        // vectorisable loop per component, then store; this keeps each loop's live
        // register pressure low enough for the vectoriser (cf. compute_pml_strain).
        constexpr Real half = static_cast<Real>(0.5);
        const Real* __restrict J = &jacomat(ielem, 0, 0, 0);   // [(a*NDIM+n)*NGLLEM + q]

        // G[m][n][q] = sum_a dudx[m][a][q] * jacomat(ielem,a,n,q)
        alignas(32) Real G[NDIM][NDIM][NGLLEM];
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

        if (PML) {
            // save the full (unsymmetrised) gradient into pml_grad
            Real* __restrict P = &pml_grad(ispec_pml, 0, 0, 0);
            for(int i = 0; i < NDIM*NDIM; ++i) {
                const Real* __restrict g = &G[0][0][0] + i*NGLLEM;
                Real* __restrict p = P + i*NGLLEM;
                for(int q = 0; q < NGLLEM; ++q) p[q] = g[q];
            }
        }

        Real* __restrict S = &strain(ispec, 0, 0);            // [c*NGLLEM + q]
        for(int q = 0; q < NGLLEM; ++q) S[0*NGLLEM + q] = G[0][0][q];
        for(int q = 0; q < NGLLEM; ++q) S[1*NGLLEM + q] = G[1][1][q];
        for(int q = 0; q < NGLLEM; ++q) S[2*NGLLEM + q] = G[2][2][q];
        for(int q = 0; q < NGLLEM; ++q) S[3*NGLLEM + q] = half * (G[1][2][q] + G[2][1][q]);
        for(int q = 0; q < NGLLEM; ++q) S[4*NGLLEM + q] = half * (G[0][2][q] + G[2][0][q]);
        for(int q = 0; q < NGLLEM; ++q) S[5*NGLLEM + q] = half * (G[0][1][q] + G[1][0][q]);
    }
}

/**
 * @brief compute elastic internal force at GLL points, then scatter to nodes.
 * @tparam ConstitutiveModel Constitutive model type, e.g. IsoLinearElastic
 * @param model constitutive model instance, provides compute_stress() method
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
void compute_internal_force_el(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset,bool gpu_mode)
{
    if(nspec_used <= 0) return;

    if(gpu_mode) {
        compute_internal_force_el_gpu(model, strain, jacodet, jacomat, conn, force,
                                      ispec_start, nspec_used, offset);
        return;
    }

    // get pointers. Carry the full 3-D quadrature weight wgll_elem(q) on sh_u and
    // contract with the plain hprimeT: hprime_wgllT(j,i) = hprimeT(j,i)*wgll(i) bakes
    // the summed-index weight into the operator, so weighting sh_u by all three
    // weights and using hprimeT is equivalent — and wgll_elem has no ic dependence,
    // which lifts the whole weight out of the ic loop (cf. compute_pml_force_el).
    const Real* __restrict hpT    = libgll::hprimeT.data();
    const Real* __restrict wgll3d = libgll::wgll_elem.data();

    // temporary buffer for stress at every GLL point of this element
    using namespace constants;
    alignas(32) Real sigma[6][NGLLEM];
    alignas(32) Real sh_force[NDIM][NGLLEM];
    alignas(32) Real sh_u[NDIM][NGLLEM];
    alignas(32) Real temp[NDIM][NGLLEM];
    alignas(32) Real wtmp[NGLLEM];

    // loop over elements
    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;

        // compute stress at every GLL point of this element
        for(int q = 0; q < NGLLEM; ++q) {
            model.compute_stress(
                ispec,q,strain(ispec, 0, q), strain(ispec, 1, q), strain(ispec, 2, q),
                strain(ispec, 3, q), strain(ispec, 4, q), strain(ispec, 5, q),
                sigma[0][q], sigma[1][q], sigma[2][q],
                sigma[3][q], sigma[4][q], sigma[5][q]
            );

            // set force to 0
            sh_force[0][q] = 0;
            sh_force[1][q] = 0;
            sh_force[2][q] = 0;
        }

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
}

// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(M) \
    template void compute_internal_force_el<M>( \
        const M& model, \
        View<const Real,3> strain, \
        View<const Real,2> jacodet, \
        View<const Real,4> jacomat, \
        View<const int,2>  conn, \
        View<Real,2>       force, \
        int ispec_start, int nspec_used, int offset,bool gpu_mode);

INSTANTIATE_MODEL(IsoLinearElastic)
INSTANTIATE_MODEL(AnisoLinearElastic)
INSTANTIATE_MODEL(ViscoElastic)

} // namespace kernels
} // namespace WaveSem3D
