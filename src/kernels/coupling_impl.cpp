#include "kernels/coupling_impl.hpp"
#include "constants.hpp"

namespace WaveSem3D {
namespace kernels {

// Device counterparts; the real kernels live in gpu/coupling_impl.cu. Without
// USE_GPU these are no-op stubs so the host dispatch below can call them
// unconditionally.
void add_coupling_forces_el2ac_gpu(
    char SIMU_TYPE, int nfaces,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const bool,1> is_abs, bool ENABLE_PML,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> displ,
    View<const int,1> face2pml,
    View<const Real,4> pml_coupl_xi,
    View<Real,1> ddchi)
#ifndef USE_GPU
{}
#else
;
#endif

void add_coupling_forces_ac2el_gpu(
    char SIMU_TYPE, int nfaces,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const bool,1> is_abs, bool ENABLE_PML,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,1> ddchi,
    View<const int,1> face2pml,
    View<const Real,3> pml_coupl_zeta,
    View<Real,2> accel)
#ifndef USE_GPU
{}
#else
;
#endif

void update_memory_variables_coupling_ac_gpu(
    int nfaces_pml,
    View<const Real,4> coefs,
    View<Real,2> pml_ddchi,
    View<Real,2> pml_ddchi_prev,
    View<Real,3> pml_coupl_xi)
#ifndef USE_GPU
{}
#else
;
#endif

void update_memory_variables_coupling_el_gpu(
    int nfaces_pml,
    View<const Real,4> coefs,
    View<Real,3> pml_displ,
    View<Real,3> pml_displ_prev,
    View<Real,4> pml_coupl_zeta)
#ifndef USE_GPU
{}
#else
;
#endif

/**
 * @brief Add coupling terms from elastic domain to acoustic domain.
 * @param SIMU_TYPE 'A' for adjoint/backward simulation, where the elastic displacement enters with a flipped sign; any other value for the forward simulation
 * @param nfaces number of faces on the coupling boundary
 * @param faces array of shape (nfaces) mapping iface to ielem
 * @param gll_nodes array of shape (nfaces, NGLLSF) mapping (iface, igll2) to the volume GLL index igll3
 * @param norm array of shape (nfaces, NGLLSF, NDIM) of outward normal vectors at each coupling point
 * @param jacoSFw array of shape (nfaces, NGLLSF) of surface jacobian * quadrature weight at each coupling point
 * @param ibool array of shape (nspec, NGLLEM) mapping (ielem, igll3) to global dof index
 * @param ig2local_el array of shape (nglob) mapping global dof index to local dof index in the elastic domain
 * @param ig2local_ac array of shape (nglob) mapping global dof index to local dof index in the acoustic domain
 * @param is_abs array of shape (nspec) indicating whether each element is in the absorbing layer (PML)
 * @param ENABLE_PML whether PML is enabled; if true, absorbing-layer elements add contributions from the PML coupling memory variables
 * @param Rsum array of shape (nspec, NDIM [or NDIM^2 with USE_CURVSYS], NGLLEM) of precomputed coupling coefficients applied to the normal displacement in PML elements
 * @param Rtrans array of shape (nspec, NDIM [or NDIM^3 with USE_CURVSYS], NGLLEM) of precomputed coefficients applied to the PML coupling memory variables
 * @param displ array of shape (ndof_el, NDIM) of displacement in the elastic domain (input)
 * @param face2pml array of shape (nfaces) mapping iface to its index iface1 in the PML arrays
 * @param pml_coupl_xi array of shape (nfaces_pml, NDIM, NDIM, NGLLSF) of memory variables for the PML coupling term, indexed (iface1, l, i, igll2)
 * @param ddchi array of shape (ndof_ac) of the second time derivative of chi in the acoustic domain, accumulated with contributions from the elastic domain (output)
 */
void add_coupling_forces_el2ac(
    char SIMU_TYPE, int nfaces,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const bool,1> is_abs, bool ENABLE_PML,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> displ,
    View<const int,1> face2pml,
    View<const Real,4> pml_coupl_xi,
    View<Real,1> ddchi,bool gpu_mode)
{
    if(gpu_mode) {
        add_coupling_forces_el2ac_gpu(
            SIMU_TYPE, nfaces, faces, gll_nodes, norm, jacoSFw, ibool,
            ig2local_el, ig2local_ac, is_abs, ENABLE_PML, Rsum, Rtrans,
            displ, face2pml, pml_coupl_xi, ddchi);
        return;
    }

    constexpr int NDIM = constants::NDIM;
    constexpr int NGLLSF = constants::NGLLSF;

    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    for(int idx = 0; idx < ntotal; ++idx) {
        const int iface = idx / NGLLSF;
        const int igll2 = idx - iface * NGLLSF;

        const int ielem = faces(iface);
        const int igll3 = gll_nodes(iface, igll2);

        // id in elastic domain
        const int ig = ibool(ielem, igll3);
        int inode = ig2local_el(ig);

        const Real jacow = jacoSFw(iface, igll2);
        Real n[NDIM], u[NDIM];
        for(int idim = 0; idim < NDIM; idim++) {
            n[idim] = norm(iface, igll2, idim);
            u[idim] = displ(inode, idim);

            if(SIMU_TYPE == 'A') {
                u[idim] = -u[idim];
            }
        }

        Real dotprod = 0.;
        if(ENABLE_PML && is_abs(ielem)) {
            int iface1 = face2pml(iface);
#ifndef USE_CURVSYS
            for(int i= 0; i < NDIM; i++) {
                dotprod += n[i] * u[i] * Rsum(ielem,i,igll3);
                dotprod += n[i] * pml_coupl_xi(iface1,i,i,igll2)* Rtrans(ielem,i,igll3);
            }
#else
            // \sum_{ij} u_i Rs_{ij} n_j + \sum_{lij} Rt{l,i,j} n_j mem_coupl(l,i)
            for(int i= 0; i < NDIM; i++) {
                for(int j = 0; j < NDIM; j++) {
                    dotprod += n[j] * u[i] * Rsum(ielem,i*NDIM+j,igll3);
                }
            }
            for(int l = 0; l < NDIM; l++) {
                for(int i= 0; i < NDIM; i++) {
                    for(int j = 0; j < NDIM; j++) {
                        int idx2 = l*NDIM*NDIM + i*NDIM + j;
                        dotprod += n[j] * pml_coupl_xi(iface1,l,i,igll2) * Rtrans(ielem,idx2,igll3);
                    }
                }
            }
#endif
        }
        else {
            for(int i= 0; i < NDIM; i++) {
                dotprod += n[i] * u[i];
            }
        }

        int inode_ac = ig2local_ac(ig);
        ddchi(inode_ac) += dotprod * jacow;
    }
}

/**
 * @brief Add coupling terms from acoustic domain to elastic domain.
 * @param SIMU_TYPE 'A' for acoustic simulation where the coupling term is added as a source, 'E' for elastic simulation where the coupling term is added as a force
 * @param nfaces number of faces on the coupling boundary
 * @param faces array of shape (nfaces) mapping iface to ielem
 * @param gll_nodes array of shape (nfaces, NGLLSF) mapping (iface, igll2) to igll3
 * @param norm array of shape (nfaces, NGLLSF, NDIM) of normal vectors at each coupling point
 * @param jacoSFw array of shape (nfaces, NGLLSF) of jacobian * quadrature weight at each coupling point
 * @param ibool array of shape (nspec, NGLLEM) mapping (ispec, igll3) to global dof index
 * @param ig2local_el array of shape (nglob) mapping global dof index to local dof index in elastic domain
 * @param ig2local_ac array of shape (nglob) mapping global dof index to local dof index in acoustic domain
 * @param is_abs array of shape (nspec) indicating whether each element is in the absorbing layer (PML)
 * @param ENABLE_PML whether PML is enabled; if true, the coupling term will include contributions from PML memory variables for elements in the absorbing layer
 * @param Rsum array of shape (nspec, NDIM/NDIM^2, NGLLEM) of precomputed sums of coupling coefficients for each element and GLL point, where Rsum(ispec
 * @param Rtrans array of shape (nspec, NDIM/NDIM^3, NGLLEM) of precomputed coupling coefficients for each element and GLL point, where Rtrans(ispec, i*NDIM+j, igll3) is the coefficient for coupling from acoustic component i to elastic component j
 * @param ddchi array of shape (ndof_ac) of second time derivative of chi in the acoustic domain, which will be updated with contributions from the elastic domain
 * @param face2pml array of shape (nfaces) mapping iface to iface1 in the PML arrays
 * @param pml_coupl_zeta array of shape (nfaces_pml, NDIM, NGLLSF) of memory variables for coupling terms in the PML, where iface1 is the
 * @param accel array of shape (ndof_el, NDIM) of acceleration in the elastic domain, which will be updated with contributions from the acoustic domain
 */
void add_coupling_forces_ac2el(
    char SIMU_TYPE, int nfaces,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const bool,1> is_abs, bool ENABLE_PML,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,1> ddchi,
    View<const int,1> face2pml,
    View<const Real,3> pml_coupl_zeta,
    View<Real,2> accel,bool gpu_mode)
{
    if(gpu_mode) {
        add_coupling_forces_ac2el_gpu(
            SIMU_TYPE, nfaces, faces, gll_nodes, norm, jacoSFw, ibool,
            ig2local_el, ig2local_ac, is_abs, ENABLE_PML, Rsum, Rtrans,
            ddchi, face2pml, pml_coupl_zeta, accel);
        return;
    }

    using namespace constants;

    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    for(int idx = 0; idx < ntotal; ++idx) {
        const int iface = idx / NGLLSF;
        const int igll2 = idx - iface * NGLLSF;

        const int ielem = faces(iface);
        const int igll3 = gll_nodes(iface, igll2);

        const Real jacow = jacoSFw(iface, igll2);
        Real n[NDIM], force[NDIM];
        for(int idim = 0; idim < NDIM; idim++) {
            n[idim] = norm(iface, igll2, idim);
        }

        const int ig = ibool(ielem, igll3);
        const int inode_ac = ig2local_ac(ig);

        // the surface weight jacow is applied once at the end (see tmp below),
        // uniformly to both the instantaneous and the PML-memory contributions
        Real chi_dotdot = ddchi(inode_ac);
        if (SIMU_TYPE == 'A') {
            chi_dotdot = -chi_dotdot;
        }

        if(ENABLE_PML && is_abs(ielem)) {
            int iface1 = face2pml(iface);
#ifndef USE_CURVSYS
            // force[i] = Rs_{i} n_i chi_dotdot + Rt(i) n_i * mem_coupl(i)
            for(int i= 0; i < NDIM; i++) {
                force[i] = Rsum(ielem,i,igll3) * n[i] * chi_dotdot;
                force[i] += pml_coupl_zeta(iface1,i,igll2) * Rtrans(ielem,i,igll3);
            }
#else
            // force_i = \sum_k Rs(i,k) n_k chi_dotdot + \sum_lk Rt(l,i,k) n_k mem_couple(l)
            for(int i= 0; i < NDIM; i++) {
                force[i] = 0.;
                for(int k = 0; k < NDIM; k++) {
                    force[i] += Rsum(ielem,i*NDIM+k,igll3) * n[k] * chi_dotdot;
                }

                for(int l = 0; l < NDIM; l++) {
                    Real temp = pml_coupl_zeta(iface1,l,igll2);
                    for(int k = 0; k < NDIM; k++) {
                        int idx2 = l*NDIM*NDIM + i*NDIM + k;
                        force[i] += temp * Rtrans(ielem,idx2,igll3) * n[k];
                    }
                }
            }
#endif
        }
        else {
            for(int i= 0; i < NDIM; i++) {
                force[i] = chi_dotdot * n[i];
            }
        }

        const int inode_el = ig2local_el(ig);
        for(int idim = 0; idim < NDIM; idim++) {
            Real tmp =  - force[idim] * jacow;
            accel(inode_el, idim) += tmp;
        }
    }
}


/**
 * @brief Recursively update the acoustic-side PML coupling memory variables.
 *
 * Advances the scalar memory variables zeta^lambda used by the fluid-to-solid
 * coupling term (add_coupling_forces_ac2el) using the analytic LSRK-style
 * recurrence f_{n+1} = c0 * f_n + c1 * s_n + c2 * s_{n+1}, where the source s is
 * the boundary second time derivative of chi. Each of the NDIM mechanisms l is
 * driven by the same scalar source but with its own decay coefficients.
 *
 * @param nfaces_pml number of coupling faces inside the PML
 * @param coefs array of shape (nfaces_pml, 3, NDIM, NGLLSF) of recurrence coefficients (c0, c1, c2) per face, mechanism and surface GLL point
 * @param pml_ddchi array of shape (nfaces_pml, NGLLSF) of the current boundary source s_{n+1} (second time derivative of chi)
 * @param pml_ddchi_prev array of shape (nfaces_pml, NGLLSF) of the previous source s_n; updated in place to s_{n+1} on exit
 * @param pml_coupl_xi array of shape (nfaces_pml, NDIM, NGLLSF) of the memory variables zeta^lambda, updated in place
 */
void update_memory_variables_coupling_ac(
    int nfaces_pml,
    View<const Real,4> coefs,
    View<Real,2> pml_ddchi,
    View<Real,2> pml_ddchi_prev,
    View<Real,3> pml_coupl_xi,bool gpu_mode)
{
    if(gpu_mode) {
        update_memory_variables_coupling_ac_gpu(
            nfaces_pml, coefs, pml_ddchi, pml_ddchi_prev, pml_coupl_xi);
        return;
    }

    using namespace constants;

    const int ntotal = nfaces_pml * NGLLSF;
    if (ntotal <= 0) return;

    for(int idx = 0; idx < ntotal; ++idx) {
        const int iface1 = idx / NGLLSF;
        const int igll2 = idx - iface1 * NGLLSF;

        Real ddchi = pml_ddchi(iface1,igll2);
        Real ddchi_prev = pml_ddchi_prev(iface1,igll2);
        for(int l = 0; l  < NDIM; l ++) {
           pml_coupl_xi(iface1,l,igll2) = coefs(iface1,0,l,igll2) * pml_coupl_xi(iface1,l,igll2) +
                                          coefs(iface1,1,l,igll2) * ddchi_prev +
                                          coefs(iface1,2,l,igll2) * ddchi;
        }
        pml_ddchi_prev(iface1,igll2) = ddchi;
    }
}

/**
 * @brief Recursively update the elastic-side PML coupling memory variables.
 *
 * Advances the memory variables xi^lambda_i used by the solid-to-fluid coupling
 * term (add_coupling_forces_el2ac) using the recurrence
 * f_{n+1} = c0 * f_n + c1 * s_n + c2 * s_{n+1}, where the source s is the
 * boundary solid displacement component u_i. For each mechanism l, every
 * component i is driven by its own displacement component with the per-mechanism
 * decay coefficients.
 *
 * @param nfaces_pml number of coupling faces inside the PML
 * @param coefs array of shape (nfaces_pml, 3, NDIM, NGLLSF) of recurrence coefficients (c0, c1, c2) per face, mechanism and surface GLL point
 * @param pml_displ array of shape (nfaces_pml, NDIM, NGLLSF) of the current boundary source s_{n+1} (solid displacement component)
 * @param pml_displ_prev array of shape (nfaces_pml, NDIM, NGLLSF) of the previous source s_n; updated in place to s_{n+1} on exit
 * @param pml_coupl_zeta array of shape (nfaces_pml, NDIM, NDIM, NGLLSF) of the memory variables xi^lambda_i, indexed (iface1, l, i, igll2), updated in place
 */
void update_memory_variables_coupling_el(
    int nfaces_pml,
    View<const Real,4> coefs,
    View<Real,3> pml_displ,
    View<Real,3> pml_displ_prev,
    View<Real,4> pml_coupl_zeta,bool gpu_mode)
{
    if(gpu_mode) {
        update_memory_variables_coupling_el_gpu(
            nfaces_pml, coefs, pml_displ, pml_displ_prev, pml_coupl_zeta);
        return;
    }

    using namespace constants;

    const int ntotal = nfaces_pml * NGLLSF;
    if (ntotal <= 0) return;

    for(int idx = 0; idx < ntotal; ++idx) {
        const int iface1 = idx / NGLLSF;
        const int igll2 = idx - iface1 * NGLLSF;

        for(int l = 0; l  < NDIM; l ++) {
            for(int i = 0; i < NDIM; i++) {
                Real u = pml_coupl_zeta(iface1,l,i,igll2);
                Real u_prev = pml_displ_prev(iface1, i, igll2);
                Real u_curr = pml_displ(iface1, i, igll2);
                pml_coupl_zeta(iface1,l,i,igll2) = coefs(iface1,0,l,igll2) * u +
                                              coefs(iface1,1,l,igll2) * u_prev +
                                              coefs(iface1,2,l,igll2) * u_curr;
            }

            pml_displ_prev(iface1, l, igll2) = pml_displ(iface1, l, igll2);
        }

    }
}

} // namespace kernels
} // namespace WaveSem3D