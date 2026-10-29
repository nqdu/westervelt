#include "kernels/coupling_impl.hpp"
#include "constants.hpp"

namespace WaveSem3D {
namespace kernels {

// Device counterparts; the real kernels live in gpu/coupling_impl.cu. Without
// WSEM_USE_GPU these are no-op stubs so the host dispatch below can call them
// unconditionally.
void add_coupling_forces_el2ac_gpu(
    char SIMU_TYPE,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> displ,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,4> pml_coupl_xi,
    View<Real,4> pml_coupl_xi_rhs,
    View<Real,3> pml_displ,
    View<Real,1> force_ac,
    const bool is_rk)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void add_coupling_forces_ac2el_gpu(
    char SIMU_TYPE,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
     bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,1> ddchi,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,3> pml_coupl_zeta,
    View<Real,3> pml_coupl_zeta_rhs,
    View<Real,2> pml_ddchi,
    View<Real,2> force_el,
    const bool is_rk)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

// void update_memory_variables_coupling_ac_gpu(
//     View<const Real,4> coefs,
//     View<Real,2> pml_ddchi,
//     View<Real,2> pml_ddchi_prev,
//     View<Real,3> pml_coupl_xi)
// #ifndef WSEM_USE_GPU
// {}
// #else
// ;
// #endif

// void update_memory_variables_coupling_el_gpu(
//     View<const Real,4> coefs,
//     View<Real,3> pml_displ,
//     View<Real,3> pml_displ_prev,
//     View<Real,4> pml_coupl_zeta)
// #ifndef WSEM_USE_GPU
// {}
// #else
// ;
// #endif

/**
 * @brief Add coupling terms from elastic domain to acoustic domain.
 * @param SIMU_TYPE 'A' for adjoint/backward simulation, where the elastic displacement enters with a flipped sign; any other value for the forward simulation
 * @param faces array of shape (nfaces) mapping iface to ielem
 * @param gll_nodes array of shape (nfaces, NGLLSF) mapping (iface, igll2) to the volume GLL index igll3
 * @param norm array of shape (nfaces, NGLLSF, NDIM) of outward normal vectors at each coupling point
 * @param jacoSFw array of shape (nfaces, NGLLSF) of surface jacobian * quadrature weight at each coupling point
 * @param ibool array of shape (nspec, NGLLEM) mapping (ielem, igll3) to global dof index
 * @param ig2local_el array of shape (nglob) mapping global dof index to local dof index in the elastic domain
 * @param ig2local_ac array of shape (nglob) mapping global dof index to local dof index in the acoustic domain
 * @param is_abs array of shape (nspec) indicating whether each element is in the absorbing layer (PML)
 * @param ENABLE_PML whether PML is enabled; if true, absorbing-layer elements add contributions from the PML coupling memory variables
 * @param Rsum array of shape (nspec, NDIM [or NDIM^2 with WSEM_USE_CURVSYS], NGLLEM) of precomputed coupling coefficients applied to the normal displacement in PML elements
 * @param Rtrans array of shape (nspec, NDIM [or NDIM^3 with WSEM_USE_CURVSYS], NGLLEM) of precomputed coefficients applied to the PML coupling memory variables
 * @param displ array of shape (ndof_el, NDIM) of displacement in the elastic domain (input)
 * @param face2pml array of shape (nfaces) mapping iface to its index iface1 in the PML arrays
 * @param coefs array of shape (nfaces_pml, NDIM, NGLLSF, NDIM) of PML coefficients for each face in the PML, where coefs(iface1, l, igll2, i) is the coefficient for coupling from elastic component l to acoustic component i
 * @param pml_coupl_xi array of shape (nfaces_pml, NDIM, NDIM, NGLLSF) of memory variables for the PML coupling term, indexed (iface1, l, i, igll2)
 * @param pml_coupl_xi_rhs array of the same shape as pml_coupl_xi holding d(xi)/dt; written only when is_rk, empty otherwise
 * @param pml_displ array of shape (nfaces_pml, NDIM, NGLLSF) of displacement in the PML, which will be updated with contributions from the elastic domain; unused (and may be empty) when is_rk
 * @param force_ac array of shape (ndof_ac) array of forces in the acoustic domain, which will be updated with contributions from the elastic domain
 * @param is_rk true when the caller integrates xi with LDDRK, so this evaluates d(xi)/dt instead of applying the Newmark convolution recurrence; coefs then holds pml_beta in slot 0
 */
void add_coupling_forces_el2ac(
    char SIMU_TYPE,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> displ,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,4> pml_coupl_xi,
    View<Real,4> pml_coupl_xi_rhs,
    View<Real,3> pml_displ,
    View<Real,1> force_ac,
    const bool is_rk,
    bool gpu_mode)
{
    int nfaces = faces.extent(0);
    if(nfaces <= 0) return;

    if(gpu_mode) {
        add_coupling_forces_el2ac_gpu(
            SIMU_TYPE, faces, gll_nodes, norm, jacoSFw, ibool,
            ig2local_el, ig2local_ac, ENABLE_PML, g2abs_map, Rsum, Rtrans,
            displ, face2pml, coefs, pml_coupl_xi, pml_coupl_xi_rhs,
            pml_displ, force_ac, is_rk);
        return;
    }

    constexpr int NDIM = constants::NDIM;
    constexpr int NGLLSF = constants::NGLLSF;

    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem = faces(iface);
        int iface1 = ENABLE_PML ? face2pml(iface) : -1;
        // absorbing-element index for indexing Rsum/Rtrans (nelmnts_abs-sized)
        const int iel_abs = (iface1 >= 0) ? g2abs_map(ielem) : -1;

        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {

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
            // PML memory-variable coupling applies only to faces inside the absorbing
            // layer (iface1 >= 0). Interior interface faces fall through to the plain
            // coupling below even when PML is globally enabled.
        
            if(iface1 >= 0) {

                if(!is_rk) {
                    for(int l = 0; l < NDIM; l++) {
                        Real c0 = coefs(iface1, 0, l, igll2);
                        Real c1 = coefs(iface1, 1, l, igll2);
                        Real c2 = coefs(iface1, 2, l, igll2);

                        for(int i = 0; i < NDIM; i++) {
                            Real xi = pml_coupl_xi(iface1, l,i, igll2);
                            Real u_curr = u[i];
                            Real u_prev = pml_displ(iface1, i, igll2);
                            pml_coupl_xi(iface1, l, i, igll2) = c0 * xi +
                                                                c1 * u_prev +
                                                                c2 * u_curr;
                        }
                    }
                    // update pml_displ
                    for(int i = 0; i < NDIM; i++) {
                        pml_displ(iface1, i, igll2) = u[i];
                    }
                }
                else {
                    // the integrator advances xi itself, so only evaluate
                    // d(xi_{li})/dt = -beta_l xi_{li} + u_i. the flux below then
                    // picks up the current xi, exactly as the Newmark path picks
                    // up the one it just advanced.
                    for(int l = 0; l < NDIM; l++) {
                        Real b = coefs(iface1, 0, l, igll2);
                        for(int i = 0; i < NDIM; i++) {
                            pml_coupl_xi_rhs(iface1, l, i, igll2) =
                                -b * pml_coupl_xi(iface1, l, i, igll2) + u[i];
                        }
                    }
                }

#ifndef WSEM_USE_CURVSYS
                for(int i= 0; i < NDIM; i++) {
                    dotprod += n[i] * u[i] * Rsum(iel_abs,i,igll3);
                    dotprod += n[i] * pml_coupl_xi(iface1,i,i,igll2)* Rtrans(iel_abs,i,igll3);
                }
#else
                // \sum_{ij} u_i Rs_{ij} n_j + \sum_{lij} Rt{l,i,j} n_j mem_coupl(l,i)
                for(int i= 0; i < NDIM; i++) {
                    for(int j = 0; j < NDIM; j++) {
                        dotprod += n[j] * u[i] * Rsum(iel_abs,i*NDIM+j,igll3);
                    }
                }
                for(int l = 0; l < NDIM; l++) {
                    for(int i= 0; i < NDIM; i++) {
                        for(int j = 0; j < NDIM; j++) {
                            int idx2 = l*NDIM*NDIM + i*NDIM + j;
                            dotprod += n[j] * pml_coupl_xi(iface1,l,i,igll2) * Rtrans(iel_abs,idx2,igll3);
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
            force_ac(inode_ac) += dotprod * jacow;
        } // end loop over GLL points
    } // end loop over faces
}

/**
 * @brief Add coupling terms from acoustic domain to elastic domain.
 * @param SIMU_TYPE 'A' for acoustic simulation where the coupling term is added as a source, 'E' for elastic simulation where the coupling term is added as a force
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
 * @param pml_coupl_zeta array of shape (nfaces_pml, NDIM, NGLLSF) of memory variables for coupling terms in the PML, where iface1 is the corresponding face in the PML arrays
 * @param pml_coupl_zeta_rhs array of the same shape as pml_coupl_zeta holding d(zeta)/dt; written only when is_rk, empty otherwise
 * @param coefs array of shape (nfaces_pml, NDIM, NGLLSF, NDIM) of PML coefficients for each face in the PML, where coefs(iface1, l, igll2, i) is the coefficient for coupling from acoustic component l to elastic component i
 * @param pml_ddchi array of shape (nfaces_pml, NGLLSF) of second time derivative of chi in the PML, which will be updated with contributions from the elastic domain; unused (and may be empty) when is_rk
 * @param force_el array of shape (ndof_el, NDIM) of forces in the elastic domain, which will be updated with contributions from the acoustic domain
 * @param is_rk true when the caller integrates zeta with LDDRK, so this evaluates d(zeta)/dt instead of applying the Newmark convolution recurrence; coefs then holds pml_beta in slot 0
 */
void add_coupling_forces_ac2el(
    char SIMU_TYPE,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,1> ddchi,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,3> pml_coupl_zeta,
    View<Real,3> pml_coupl_zeta_rhs,
    View<Real,2> pml_ddchi,
    View<Real,2>  force_el,
    const bool is_rk,
    bool gpu_mode)
{
    using namespace constants;
    const int nfaces = faces.extent(0);
    if (nfaces <= 0) return;

    if(gpu_mode) {
        add_coupling_forces_ac2el_gpu(
            SIMU_TYPE, faces, gll_nodes, norm, jacoSFw, ibool,
            ig2local_el, ig2local_ac, ENABLE_PML, g2abs_map, Rsum, Rtrans,
            ddchi, face2pml, coefs, pml_coupl_zeta, pml_coupl_zeta_rhs,
            pml_ddchi, force_el, is_rk);
        return;
    }

    // loop over faces and GLL points to compute the coupling forces
    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem = faces(iface);
        int iface1 = ENABLE_PML ? face2pml(iface) : -1;
        // absorbing-element index for indexing Rsum/Rtrans (nelmnts_abs-sized)
        const int iel_abs = (iface1 >= 0) ? g2abs_map(ielem) : -1;

        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {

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

            // PML memory-variable coupling applies only to faces inside the absorbing
            // layer (iface1 >= 0). Interior interface faces fall through to the plain
            // coupling below even when PML is globally enabled.
            
            if(iface1 >= 0) {

                if(!is_rk) {
                    // update pml_coupl_zeta and pml_ddchi
                    Real ddchi_prev = pml_ddchi(iface1,igll2);
                    for(int l = 0; l  < NDIM; l ++) {
                        Real c0 = coefs(iface1,0,l,igll2);
                        Real c1 = coefs(iface1,1,l,igll2);
                        Real c2 = coefs(iface1,2,l,igll2);
                        Real zeta = pml_coupl_zeta(iface1,l,igll2);
                        pml_coupl_zeta(iface1,l,igll2) = c0 * zeta +
                                                        c1 * ddchi_prev +
                                                        c2 * chi_dotdot;
                    }
                    pml_ddchi(iface1,igll2) = chi_dotdot;
                }
                else {
                    // the integrator advances zeta itself, so only evaluate
                    // d(zeta_l)/dt = -beta_l zeta_l + chi_dotdot
                    for(int l = 0; l  < NDIM; l ++) {
                        Real b = coefs(iface1,0,l,igll2);
                        pml_coupl_zeta_rhs(iface1,l,igll2) =
                            -b * pml_coupl_zeta(iface1,l,igll2) + chi_dotdot;
                    }
                }


#ifndef WSEM_USE_CURVSYS
                // force[i] = Rs_{i} n_i chi_dotdot + Rt(i) n_i * mem_coupl(i)
                for(int i= 0; i < NDIM; i++) {
                    force[i] = Rsum(iel_abs,i,igll3) * n[i] * chi_dotdot;
                    force[i] += pml_coupl_zeta(iface1,i,igll2) * Rtrans(iel_abs,i,igll3) * n[i];
                }
#else
                // force_i = \sum_k Rs(i,k) n_k chi_dotdot + \sum_lk Rt(l,i,k) n_k mem_couple(l)
                for(int i= 0; i < NDIM; i++) {
                    force[i] = 0.;
                    for(int k = 0; k < NDIM; k++) {
                        force[i] += Rsum(iel_abs,i*NDIM+k,igll3) * n[k] * chi_dotdot;
                    }

                    for(int l = 0; l < NDIM; l++) {
                        Real temp = pml_coupl_zeta(iface1,l,igll2);
                        for(int k = 0; k < NDIM; k++) {
                            int idx2 = l*NDIM*NDIM + i*NDIM + k;
                            force[i] += temp * Rtrans(iel_abs,idx2,igll3) * n[k];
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
                force_el(inode_el, idim) += tmp;
            }
        } // end loop over GLL points
    } // end loop over faces
}


// /**
//  * @brief Recursively update the acoustic-side PML coupling memory variables.
//  *
//  * Advances the scalar memory variables zeta^lambda used by the fluid-to-solid
//  * coupling term (add_coupling_forces_ac2el) using the analytic LSRK-style
//  * recurrence f_{n+1} = c0 * f_n + c1 * s_n + c2 * s_{n+1}, where the source s is
//  * the boundary second time derivative of chi. Each of the NDIM mechanisms l is
//  * driven by the same scalar source but with its own decay coefficients.
//  *
//  * @param nfaces_pml number of coupling faces inside the PML
//  * @param coefs array of shape (nfaces_pml, 3, NDIM, NGLLSF) of recurrence coefficients (c0, c1, c2) per face, mechanism and surface GLL point
//  * @param pml_ddchi array of shape (nfaces_pml, NGLLSF) of the current boundary source s_{n+1} (second time derivative of chi)
//  * @param pml_ddchi_prev array of shape (nfaces_pml, NGLLSF) of the previous source s_n; updated in place to s_{n+1} on exit
//  * @param pml_coupl_xi array of shape (nfaces_pml, NDIM, NGLLSF) of the memory variables zeta^lambda, updated in place
//  */
// void update_memory_variables_coupling_ac(
//     View<const Real,4> coefs,
//     View<Real,2> pml_ddchi,
//     View<Real,2> pml_ddchi_prev,
//     View<Real,3> pml_coupl_xi,bool gpu_mode)
// {
//     if(gpu_mode) {
//         update_memory_variables_coupling_ac_gpu(
//              coefs, pml_ddchi, pml_ddchi_prev, pml_coupl_xi);
//         return;
//     }

//     using namespace constants;
//     int nfaces_pml = pml_ddchi.extent(0);
//     if (nfaces_pml <= 0) return;

//     for(int iface1 = 0; iface1 < nfaces_pml; ++iface1) {
//     for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
//         Real ddchi = pml_ddchi(iface1,igll2);
//         Real ddchi_prev = pml_ddchi_prev(iface1,igll2);
//         for(int l = 0; l  < NDIM; l ++) {
//            pml_coupl_xi(iface1,l,igll2) = coefs(iface1,0,l,igll2) * pml_coupl_xi(iface1,l,igll2) +
//                                           coefs(iface1,1,l,igll2) * ddchi_prev +
//                                           coefs(iface1,2,l,igll2) * ddchi;
//         }
//         pml_ddchi_prev(iface1,igll2) = ddchi;
//     }}
// }

// /**
//  * @brief Recursively update the elastic-side PML coupling memory variables.
//  *
//  * Advances the memory variables xi^lambda_i used by the solid-to-fluid coupling
//  * term (add_coupling_forces_el2ac) using the recurrence
//  * f_{n+1} = c0 * f_n + c1 * s_n + c2 * s_{n+1}, where the source s is the
//  * boundary solid displacement component u_i. For each mechanism l, every
//  * component i is driven by its own displacement component with the per-mechanism
//  * decay coefficients.
//  *
//  * @param nfaces_pml number of coupling faces inside the PML
//  * @param coefs array of shape (nfaces_pml, 3, NDIM, NGLLSF) of recurrence coefficients (c0, c1, c2) per face, mechanism and surface GLL point
//  * @param pml_displ array of shape (nfaces_pml, NDIM, NGLLSF) of the current boundary source s_{n+1} (solid displacement component)
//  * @param pml_displ_prev array of shape (nfaces_pml, NDIM, NGLLSF) of the previous source s_n; updated in place to s_{n+1} on exit
//  * @param pml_coupl_zeta array of shape (nfaces_pml, NDIM, NDIM, NGLLSF) of the memory variables xi^lambda_i, indexed (iface1, l, i, igll2), updated in place
//  */
// void update_memory_variables_coupling_el(
//     int nfaces_pml,
//     View<const Real,4> coefs,
//     View<Real,3> pml_displ,
//     View<Real,3> pml_displ_prev,
//     View<Real,4> pml_coupl_zeta,bool gpu_mode)
// {
//     if(gpu_mode) {
//         update_memory_variables_coupling_el_gpu(
//             coefs, pml_displ, pml_displ_prev, pml_coupl_zeta);
//         return;
//     }

//     using namespace constants;

//     int nfaces_pml = pml_displ.extent(0);
//     if (nfaces_pml <= 0) return;

//     for(int iface1 = 0; iface1 < nfaces_pml; ++iface1) {
//     for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
//         for(int l = 0; l  < NDIM; l ++) {
//             Real c0 = coefs(iface1,0,l,igll2);
//             Real c1 = coefs(iface1,1,l,igll2);
//             Real c2 = coefs(iface1,2,l,igll2); 
//             for(int i = 0; i < NDIM; i++) {
//                 Real u = pml_coupl_zeta(iface1,l,i,igll2);
//                 Real u_prev = pml_displ_prev(iface1, i, igll2);
//                 Real u_curr = pml_displ(iface1, i, igll2);
//                 pml_coupl_zeta(iface1,l,i,igll2) = c0 * u +
//                                                    c1 * u_prev +
//                                                    c2 * u_curr;
//             }

//             pml_displ_prev(iface1, l, igll2) = pml_displ(iface1, l, igll2);
//         }

//     }}
// }

} // namespace kernels
} // namespace WaveSem3D