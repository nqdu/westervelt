#ifndef _WAVESEM_KERNELS_ELASTIC_PML_HPP
#define _WAVESEM_KERNELS_ELASTIC_PML_HPP

#include "kernels/constituitive.hpp"
#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NGLLEM;
using constants::NDIM;
using constants::NGLL;
constexpr int NGLL2 = NGLL * NGLL;

/**
 * @brief update pml memory variable N using grad and grad_prev, then save grad to grad_prev for next time step.
 * @param grad shape (nspec_abs, NDIM, NDIM, NGLLEM) gradient of shape function in PML at current time step
 * @param grad_prev shape (nspec_abs, NDIM, NDIM, NGLLEM) gradient of shape function in PML at previous time step
 * @param coef shape (nspec_abs, 3, NDIM, NGLLEM) PML time coefficients, coef(ie, 0, idim, q) is the coefficient for N at current time step, coef(ie, 1, idim, q) is the coefficient for grad_prev, coef(ie, 2, idim, q) is the coefficient for grad
 * @param N shape (nspec_abs, NDIM, NDIM/NDIM^2, NGLLEM) PML memory variable to be updated
 */
static inline void update_pml_N(
    int ie, int q,
    View<Real,4> grad,
    View<Real,4> grad_prev,
    View<const Real,4> coef,
    View<Real,4> N
)
{
#ifndef USE_CURVSYS
    for(int i=0;i<NDIM;++i) {
    for(int j=0;j<NDIM;++j) {
        N(ie,i,j,q) = coef(ie,0,j,q) * N(ie,i,j,q) +
                      coef(ie,1,j,q) * grad_prev(ie,i,j,q) +
                      coef(ie,2,j,q) * grad(ie,i,j,q);
        grad_prev(ie,i,j,q) = grad(ie,i,j,q);
    }}
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        int idx = i*NDIM + j;
        N(ie,l,idx,q) =  coef(ie,0,l,q) * N(ie,l,idx,q) +
                         coef(ie,1,l,q) * grad_prev(ie,i,j,q) +
                         coef(ie,2,l,q) * grad(ie,i,j,q);
    }}}
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        grad_prev(ie,i,j,q) = grad(ie,i,j,q);
    }}

#endif
}

/**
 * @brief Compute the symmetric strain tensor at every GLL point of one PML
 *        element, vectorised over the NGLLEM (q) dimension.
 *
 * Whole-element replacement for the former per-q, 9-scalar-reference version.
 * Each tensor component is a pure element-wise expression in q, and q is the
 * contiguous (fastest) index of every View, so the inner loops vectorise. The
 * result is written to grad0[i][j][q] (already symmetrised on the off-diagonal).
 * update_pml_N() must have run for all q before this is called: it reads Ne.
 */
static inline void
compute_pml_strain(
    int ie,
    View<Real,4> Ne,
    View<const Real,3> Rs,
    View<const Real,3> Rt,
    View<Real,4> grad,
    Real grad0[NDIM][NDIM][NGLLEM]
)
{
    using constants::NDIM;
    using constants::NGLLEM;

#ifndef USE_CURVSYS
    // component (i,j): grad0[i][j][q] = grad(ie,i,j,q)*Rs(ie,j,q) + Ne(ie,i,j,q)*Rt(ie,j,q)
    for(int i = 0; i < NDIM; ++i) {
    for(int j = 0; j < NDIM; ++j) {
        const Real* __restrict g  = &grad(ie,i,j,0);
        const Real* __restrict n  = &Ne(ie,i,j,0);
        const Real* __restrict rs = &Rs(ie,j,0);
        const Real* __restrict rt = &Rt(ie,j,0);
        Real* __restrict out = &grad0[i][j][0];
        for(int q = 0; q < NGLLEM; ++q) {
            out[q] = g[q] * rs[q] + n[q] * rt[q];
        }
    }}
#else
    // grad0[a][b] = sum_p Rs(ie,a*NDIM+p,q) * grad(ie,b,p,q)
    //             + sum_l sum_p Rt(ie,(l*NDIM+a)*NDIM+p,q) * Ne(ie,l,b*NDIM+p,q)
    for(int a = 0; a < NDIM; ++a) {
    for(int b = 0; b < NDIM; ++b) {
        Real* __restrict out = &grad0[a][b][0];
        for(int q = 0; q < NGLLEM; ++q) out[q] = Real(0);

        // Rs shape(nspec_abs, NDIM^2, NGLLEM)
        for(int p = 0; p < NDIM; ++p) {
            const Real* __restrict rs = &Rs(ie,a*NDIM+p,0);
            const Real* __restrict g  = &grad(ie,b,p,0);
            for(int q = 0; q < NGLLEM; ++q) out[q] += rs[q] * g[q];
        }
        // Rt shape(nspec_abs, NDIM^3, NGLLEM)
        for(int l = 0; l < NDIM; ++l) {
        for(int p = 0; p < NDIM; ++p) {
            const Real* __restrict rt = &Rt(ie,(l*NDIM+a)*NDIM+p,0);
            const Real* __restrict n  = &Ne(ie,l,b*NDIM+p,0);
            for(int q = 0; q < NGLLEM; ++q) out[q] += rt[q] * n[q];
        }}
    }}
#endif

    // symmetrise the off-diagonal pairs into strain
    constexpr Real half = 0.5;
    for(int q = 0; q < NGLLEM; ++q) {
        const Real exy = half * (grad0[0][1][q] + grad0[1][0][q]);
        const Real exz = half * (grad0[0][2][q] + grad0[2][0][q]);
        const Real eyz = half * (grad0[1][2][q] + grad0[2][1][q]);
        grad0[0][1][q] = grad0[1][0][q] = exy;
        grad0[0][2][q] = grad0[2][0][q] = exz;
        grad0[1][2][q] = grad0[2][1][q] = eyz;
    }
}

// /**
//  * @brief Add the surface-integral contribution from the physical faces of one
//  *        PML element to pml_M_rhs, covering every (face, surface-GLL) pair.
//  * @param sh_sigma full per-element stress field in Voigt packing, shape(NDIM,NDIM,NGLLEM)
//  */
// static inline void
// add_surface_integral(
//     int ispec_abs,
//     const Real *__restrict sh_sigma, // shape(NDIM,NDIM,NGLLEM), stress in Voigt notation
//     View<const int,1> pml_phy_elem_lookup,
//     View<const int,2> pml_phy_faces,
//     View<const int, 2> gll_nodes,
//     View<const Real, 2> jacoSFw,
//     View<const Real, 3> norm,
//     View<const Real,3> Rt,
//     View<Real,4> pml_M_rhs
// )
// {
//     for(int ib = 0; ib < 6; ib ++) {
//         int iface = pml_phy_faces(ispec_abs, ib);
//         if(iface < 0) continue; // not a physical face, skip

//         for(int igll2 = 0; igll2 < NGLL2; igll2 ++) {
//             int igll3 = gll_nodes(iface, igll2);
//             Real jaco2Dw = jacoSFw(iface, igll2);

// #ifndef USE_CURVSYS
//             for(int i = 0; i < NDIM; i ++) {
//             for(int j = 0; j < NDIM; j ++) {
//                 int id = (i * NDIM + j) * NGLLEM + igll3;
//                 Real coef = Rt(ispec_abs,j,igll3) * norm(iface,igll2,j) * jaco2Dw;
//                 pml_M_rhs(ispec_abs,i,j,igll3) += sh_sigma[id] * coef;
//             }}
// #else
//             for(int l = 0; l < NDIM; l ++) {
//             for(int i = 0; i < NDIM; i ++) {
//                 Real s = 0.0;
//                 for(int j = 0; j < NDIM; j ++) {
//                     int idx = (i*NDIM+j)*NGLLEM+igll3;
//                     for(int k = 0; k < NDIM; k ++) {
//                         int idx1 = (l*NDIM + j) * NDIM + k;
//                         Real R = Rt(ispec_abs,idx1,igll3);
//                         s += sh_sigma[idx] * R * norm(iface,igll2,k);
//                     }
//                 }
//                 pml_M_rhs(ispec_abs, l,i, igll3) += s * jaco2Dw;
//             }}
// #endif
//         }
//     }


// //     int ispec_phy = pml_phy_elem_lookup(ispec_abs);
// //     if(ispec_phy < 0) return; // not a physical element, skip

// //     for(int q = 0; q < NGLLEM; q ++) {
// //         int idx = pml_phy_conn(ispec_phy, q);
// //         if(idx < 0) continue; // not a physical face, skip

// //         int iface = idx / NGLL2;
// //         int igll2 = idx - iface * NGLL2;
// //         Real jaco2Dw = jacoSFw(iface, igll2);
// //         int igll3 = gll_nodes(iface, igll2);

// // #ifndef USE_CURVSYS
// //         for(int i = 0; i < NDIM; i ++) {
// //         for(int j = 0; j < NDIM; j ++) {
// //             int id = (i * NDIM + j) * NGLLEM + igll3;
// //             Real coef = Rt(ispec_abs,j,igll3) * norm(iface,igll2,j) * jaco2Dw;
// //             pml_M_rhs(ispec_abs,i,j,igll3) += sh_sigma[id] * coef;
// //         }}
// // #else
// //         for(int l = 0; l < NDIM; l ++) {
// //         for(int i = 0; i < NDIM; i ++) {
// //             Real s = 0.0;
// //             for(int j = 0; j < NDIM; j ++) {
// //                 int idx = (i*NDIM+j)*NGLLEM+igll3;
// //                 for(int k = 0; k < NDIM; k ++) {
// //                     int idx1 = (l*NDIM + j) * NDIM + k;
// //                     Real R = Rt(ispec_abs,idx1,igll3);
// //                     s += sh_sigma[idx] * R * norm(iface,igll2,k);
// //                 }
// //             }
// //             pml_M_rhs(ispec_abs, l,i, igll3) += s * jaco2Dw;
// //         }}
// // #endif
// //     }
// }

static inline void
update_pml_M_and_force(
    int ie,int ie_glob, int q,
    View<Real,4> rhs,
    View<Real,4> rhs_prev,
    View<Real,4> Me,
    View<const Real,4> coef,
    View<const Real,2> jacodet,
    const Real *__restrict wgll_elem,
    Real &tempx, Real &tempy, Real &tempz
)
{
    Real fac = jacodet(ie_glob, q) * wgll_elem[q];

#ifndef USE_CURVSYS
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        Real g_cur = rhs(ie,i,j,q);
        Real g_prev = rhs_prev(ie,i,j,q);
        Me(ie,i,j,q) = coef(ie,0,j,q) * Me(ie,i,j,q) +
                      coef(ie,1,j,q) * g_prev +
                      coef(ie,2,j,q) * g_cur;
        rhs_prev(ie,i,j,q) = g_cur;
    }}

    // compute forces temp_i += \sum_j Me_{ij} * J * wgll
    for(int j = 0; j < NDIM; j ++) {
        tempx += Me(ie,0,j,q) * fac;
        tempy += Me(ie,1,j,q) * fac;
        tempz += Me(ie,2,j,q) * fac;
    }

#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        Real g_cur = rhs(ie,l,i,q);
        Real g_prev = rhs_prev(ie,l,i,q);
        Me(ie,l,i,q) = coef(ie,0,l,q) * Me(ie,l,i,q) +
                      coef(ie,1,l,q) * g_prev +
                      coef(ie,2,l,q) * g_cur;
        rhs_prev(ie,l,i,q) = g_cur;
    }}

    // compute forces temp_i += \sum_{l} Me_{li} * J * wgll
    for(int l = 0; l < NDIM; l ++) {
        tempx += Me(ie,l,0,q) * fac;
        tempy += Me(ie,l,1,q) * fac;
        tempz += Me(ie,l,2,q) * fac;
    }
#endif
}


// gpu stubs    
template<typename ConstitutiveModel>
void compute_pml_force_el_gpu(
    const ConstitutiveModel& model,
    View<Real,4> pml_grad,
    View<Real,4> pml_grad_prev,
    View<Real,4> pml_mem_N,
    View<Real,4> pml_mem_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<Real,4> pml_M_rhs_prev,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, 
    int offset, int offset_pml)
#ifndef USE_GPU
{}
#else
;
#endif


template<typename ConstitutiveModel>
void compute_pml_force_el(
    const ConstitutiveModel& model,
    View<Real,4> pml_grad,
    View<Real,4> pml_grad_prev,
    View<Real,4> pml_mem_N,
    View<Real,4> pml_mem_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<Real,4> pml_M_rhs_prev,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,bool gpu_mode)
{
    if (nspec_used <= 0) return;

    if(gpu_mode) {
        compute_pml_force_el_gpu(
            model,
            pml_grad, pml_grad_prev, pml_mem_N, pml_mem_M,
            pml_time_coef, Rsum, Rtrans,
            pml_M_rhs, pml_M_rhs_prev,
            jacodet, jacomat, conn, force,
            ispec_start, nspec_used, offset, offset_pml
        );

        return;
    }

    const Real *__restrict hpT = libgll::hprimeT.data();
    const Real *__restrict wgll3d = libgll::wgll_elem.data();
    static_assert(NDIM == 3, "compute_strain_el is hardcoded for NDIM == 3");

    // Voigt(a,b) -> packed index
    constexpr int V[3][3] = {{0,5,4},{5,1,3},{4,3,2}};
    alignas(32) Real sigma_a[6][NGLLEM];
    alignas(32) Real grad[NDIM][NDIM][NGLLEM];
    // grad0 holds the step-1 strain; it is fully consumed by compute_stress before
    // step 2 first writes grad, so the two share storage (disjoint live ranges).
    auto& grad0 = grad;
    alignas(32) Real sh_u[NDIM][NDIM][NGLLEM];
    alignas(32) Real sh_force[NDIM][NGLLEM];
    alignas(32) Real tempx_a[NGLLEM], tempy_a[NGLLEM], tempz_a[NGLLEM];
    alignas(32) Real wj[NGLLEM], inv_wj[NGLLEM];
#ifndef USE_CURVSYS
    alignas(32) Real BT[NDIM][NGLLEM];         // BT[b][q]      = wj*jacomat(ic,b)
#else
    alignas(32) Real BTc[NDIM][NDIM][NGLLEM];  // BTc[ic][c][q] = wj*jacomat(ic,c)
#endif

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ispec_abs = ispec - offset_pml;
        const int ielem = ispec + offset;

        // -------- step 1: update PML memory and evaluate the stress at every GLL point --------

        // update the PML memory variable N (and roll grad into grad_prev) for every
        // GLL point first, so the vectorised compute_pml_strain below can read all of Ne.
        for(int q = 0; q < NGLLEM; ++q) {
            update_pml_N(
                ispec_abs, q, pml_grad, pml_grad_prev,
                pml_time_coef, pml_mem_N
            );
        }

        // symmetric strain at every GLL point (vectorised over q), into grad0[i][j][q]
        compute_pml_strain(
            ispec_abs, pml_mem_N, Rsum, Rtrans, pml_grad, grad0
        );

        // compute stress at every GLL point
        for(int q = 0; q < NGLLEM; ++q) {
            model.compute_stress(
                ispec, q,
                grad0[0][0][q], grad0[1][1][q], grad0[2][2][q],
                grad0[1][2][q], grad0[0][2][q], grad0[0][1][q],
                sigma_a[0][q], sigma_a[1][q], sigma_a[2][q], sigma_a[3][q], sigma_a[4][q], sigma_a[5][q]
            );
        }

        // -------- step 2: heaviest part: contract stress with shape-function gradients --------

        // q-contiguous per-element blocks, and the integration weight
        // wj = jacodet*wgll3d. wj depends on neither ic, a nor b, so hoist it out of
        // all three loops (it used to be recomputed 27x per element); the shared
        // epilogue below reuses it too.
        const Real* __restrict Jd = &jacodet(ielem, 0);        // [q]
        const Real* __restrict Jm = &jacomat(ielem, 0, 0, 0);  // [(ic*NDIM+b)*NGLLEM + q]
        Real* __restrict M        = &pml_M_rhs(ispec_abs, 0, 0, 0); // [(a*NDIM+b)*NGLLEM + q]
        for(int q = 0; q < NGLLEM; ++q) wj[q] = wgll3d[q] * Jd[q];

#ifndef USE_CURVSYS
        // set grad to 0 for next step
        for(int i = 0; i < NDIM*NDIM; ++i) {
            Real* __restrict g = &grad[0][0][0] + i*NGLLEM;
            for(int q = 0; q < NGLLEM; ++q) g[q] = Real(0);
        }

        for(int ic = 0; ic < NDIM; ic ++) {
            // BT[b][q] depends only on (ic,b) — not on a — so build it once per ic
            // instead of rebuilding the same values inside the a loop.
            for(int b = 0; b < NDIM; ++b) {
                const Real* __restrict jb = Jm + (ic*NDIM+b)*NGLLEM;
                Real* __restrict bt = BT[b];
                for(int q = 0; q < NGLLEM; ++q) bt[q] = wj[q] * jb[q];
            }

            for(int a = 0; a < NDIM; a ++) {
            for(int b = 0; b < NDIM; b ++) {
                const Real* __restrict s  = sigma_a[V[a][b]];
                const Real* __restrict bt = BT[b];
                Real* __restrict o = sh_u[a][b];
                for(int q = 0; q < NGLLEM; ++q) o[q] = s[q] * bt[q];
            }}

            // compute dudxi for each component, then compute contribution to force
            for(int a = 0; a < NDIM; a ++) {
                detail::compute_dudxi_single(
                    &sh_u[a][0][0], &sh_u[a][1][0], &sh_u[a][2][0],
                    hpT, ic,
                    tempx_a, tempy_a, tempz_a
                );

                Real* __restrict g0 = grad[a][0];
                Real* __restrict g1 = grad[a][1];
                Real* __restrict g2 = grad[a][2];
                for(int q = 0; q < NGLLEM; ++q) g0[q] += tempx_a[q];
                for(int q = 0; q < NGLLEM; ++q) g1[q] += tempy_a[q];
                for(int q = 0; q < NGLLEM; ++q) g2[q] += tempz_a[q];
            }
        }

        // now compute \sum_b Q_ab Rs_{b} and \nosum Q_ab Rt_{b}, fill into M_rhs and forces
        {
            const Real* __restrict Rt = &Rtrans(ispec_abs, 0, 0);  // [b*NGLLEM + q]
            const Real* __restrict Rs = &Rsum(ispec_abs, 0, 0);    // [a*NGLLEM + q]

            for(int a = 0; a < NDIM; a ++) {
            for(int b = 0; b < NDIM; b ++) {
                const Real* __restrict g  = grad[a][b];
                const Real* __restrict rt = Rt + b*NGLLEM;
                Real* __restrict m = M + (a*NDIM+b)*NGLLEM;
                for(int q = 0; q < NGLLEM; ++q) m[q] = -g[q] * rt[q];
            }}

            // sh_force[a][q] = -sum_c grad[a][c][q] * Rsum(ispec_abs,c,q)
            for(int a = 0; a < NDIM; a ++) {
                const Real* __restrict g0 = grad[a][0];
                const Real* __restrict g1 = grad[a][1];
                const Real* __restrict g2 = grad[a][2];
                Real* __restrict f = sh_force[a];
                for(int q = 0; q < NGLLEM; ++q) {
                    f[q] = -(g0[q]*Rs[0*NGLLEM + q]
                           + g1[q]*Rs[1*NGLLEM + q]
                           + g2[q]*Rs[2*NGLLEM + q]);
                }
            }
        }
#else
        // BTc[ic][c][q] = wj[q] * jacomat(ielem,ic,c,q); depends only on (ic,c) — not
        // on a or b — so build it once per element rather than 9x inside the a,b loops.
        for(int ic = 0; ic < NDIM; ++ic) {
        for(int c = 0; c < NDIM; ++c) {
            const Real* __restrict jcc = Jm + (ic*NDIM+c)*NGLLEM;
            Real* __restrict bt = BTc[ic][c];
            for(int q = 0; q < NGLLEM; ++q) bt[q] = wj[q] * jcc[q];
        }}

        const Real* __restrict Rt = &Rtrans(ispec_abs, 0, 0);  // [((l*NDIM+b)*NDIM+c)*NGLLEM + q]
        const Real* __restrict Rs = &Rsum(ispec_abs, 0, 0);    // [(b*NDIM+c)*NGLLEM + q]

        for(int a = 0; a < NDIM; a ++) {
            // zero grad for this a
            for(int i = 0; i < NDIM*NDIM; ++i) {
                Real* __restrict g = &grad[0][0][0] + i*NGLLEM;
                for(int q = 0; q < NGLLEM; ++q) g[q] = Real(0);
            }

            for(int ic = 0; ic < NDIM; ic ++) {
                for(int b = 0; b < NDIM; b ++) {
                    const Real* __restrict s = sigma_a[V[a][b]];
                    for(int c = 0; c < NDIM; c ++) {
                        const Real* __restrict bt = BTc[ic][c];
                        Real* __restrict o = sh_u[b][c];
                        for(int q = 0; q < NGLLEM; ++q) o[q] = s[q] * bt[q];
                    }

                    detail::compute_dudxi_single(
                        &sh_u[b][0][0], &sh_u[b][1][0], &sh_u[b][2][0],
                        hpT, ic,
                        tempx_a, tempy_a, tempz_a
                    );

                    // grad[b][*] accumulates d(sigma_{a,b})/dx_c for c=0,1,2, i.e.
                    // grad ends up laid out as [tensor_col=b][deriv_dir=c], matching
                    // Rsum/Rtrans's own (tensor,deriv) flattening (see transform.cpp)
                    // so the contractions below can index them with the same (b,c).
                    Real* __restrict g0 = grad[b][0];
                    Real* __restrict g1 = grad[b][1];
                    Real* __restrict g2 = grad[b][2];
                    for(int q = 0; q < NGLLEM; ++q) g0[q] += tempx_a[q];
                    for(int q = 0; q < NGLLEM; ++q) g1[q] += tempy_a[q];
                    for(int q = 0; q < NGLLEM; ++q) g2[q] += tempz_a[q];
                }
            }

            // M_rhs(l,a) = - sum_{bc} grad[b][c] * Rtrans(l,b,c). q is innermost so each
            // (b,c) term is a vectorised multiply-accumulate into the M_rhs row.
            for(int l = 0; l < NDIM; ++l) {
                Real* __restrict m = M + (l*NDIM+a)*NGLLEM;   // pml_M_rhs(ispec_abs,l,a,q)
                for(int q = 0; q < NGLLEM; ++q) m[q] = Real(0);
                for(int b = 0; b < NDIM; ++b) {
                for(int c = 0; c < NDIM; ++c) {
                    const Real* __restrict g  = grad[b][c];
                    const Real* __restrict rt = Rt + ((l*NDIM+b)*NDIM+c)*NGLLEM;
                    for(int q = 0; q < NGLLEM; ++q) m[q] -= g[q] * rt[q];
                }}
            }

            // force(a) = - sum_{bc} grad[b][c] * Rsum(b,c)
            Real* __restrict f = sh_force[a];
            for(int q = 0; q < NGLLEM; ++q) f[q] = Real(0);
            for(int b = 0; b < NDIM; ++b) {
            for(int c = 0; c < NDIM; ++c) {
                const Real* __restrict g  = grad[b][c];
                const Real* __restrict rs = Rs + (b*NDIM+c)*NGLLEM;
                for(int q = 0; q < NGLLEM; ++q) f[q] -= g[q] * rs[q];
            }}
        }
#endif
        // add surface integral contribution to pml_M_rhs (uses the full per-element stress field)
        // add_surface_integral(
        //     ispec_abs, &sh_u[0][0][0],
        //     pml_phy_elem_lookup, pml_phy_conn,
        //     pml_phy_gll_nodes, pml_phy_jacoSFw, pml_phy_norm,
        //     Rtrans, pml_M_rhs
        // );

        // apply 1 / (jacodet * wgll3d) to M_rhs. Done as one reciprocal per GLL point
        // followed by vectorised multiplies, instead of NDIM*NDIM divisions per point.
        for(int q = 0; q < NGLLEM; ++q) inv_wj[q] = Real(1) / wj[q];
        for(int i = 0; i < NDIM*NDIM; ++i) {
            Real* __restrict m = M + i*NGLLEM;
            for(int q = 0; q < NGLLEM; ++q) m[q] *= inv_wj[q];
        }

        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);

            // update M and force using M_rhs, M_rhs_prev and M
            Real tempx = sh_force[0][q], tempy = sh_force[1][q], tempz = sh_force[2][q];
            update_pml_M_and_force(
                ispec_abs, ielem, q, pml_M_rhs, pml_M_rhs_prev,
                pml_mem_M, pml_time_coef, jacodet, wgll3d,
                tempx, tempy, tempz
            );

            // scatter force
            force(inode, 0) += tempx;
            force(inode, 1) += tempy;
            force(inode, 2) += tempz;
        }
    }
}

// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(model) \
    template void compute_pml_force_el<model>( \
        const model& model, \
        View<Real,4> pml_grad, \
        View<Real,4> pml_grad_prev, \
        View<Real,4> pml_mem_N, \
        View<Real,4> pml_mem_M, \
        View<const Real,4> pml_time_coef, \
        View<const Real,3> Rsum, \
        View<const Real,3> Rtrans, \
        View<Real,4> pml_M_rhs, \
        View<Real,4> pml_M_rhs_prev, \
        View<const Real,2> jacodet, \
        View<const Real,4> pml_B, \
        View<const int,2>  conn, \
        View<Real,2>       force, \
        int ispec_start, int nspec_used,  \
        int offset, int offset_pml,bool gpu_mode);

INSTANTIATE_MODEL(IsoLinearElastic)
INSTANTIATE_MODEL(AnisoLinearElastic)
INSTANTIATE_MODEL(ViscoElastic)


} // namespace kernels
} // namespace WaveSem3D

#endif
