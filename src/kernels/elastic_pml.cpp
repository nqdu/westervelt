#ifndef _WAVESEM_KERNELS_ELASTIC_PML_HPP
#define _WAVESEM_KERNELS_ELASTIC_PML_HPP

#include "kernels/constituitive.hpp"
#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"

namespace WaveSem3D
{
namespace kernels
{

constexpr int NGLLEM = constants::NGLLEM;
constexpr int NDIM = constants::NDIM;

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
    View<Real,4> coef,
    View<Real,4> N
)
{
    using constants::NDIM;
    using constants::NGLLEM;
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

static inline void
compute_pml_strain(
    int ie,
    int q,
    View<Real,4> Ne,
    View<Real,3> Rs,
    View<Real,3> Rt,
    View<Real,4> grad,
    Real &exx,Real &exy,Real &exz,
    Real &eyx,Real &eyy,Real &eyz,
    Real &ezx,Real &ezy,Real &ezz
)
{
    using constants::NDIM;
    using constants::NGLLEM;

#ifndef USE_CURVSYS
        // update gradient
        exx = grad(ie,0,0,q) * Rs(ie,0,q) + Ne(ie,0,0,q) * Rt(ie,0,q);
        exy = grad(ie,0,1,q) * Rs(ie,1,q) + Ne(ie,0,1,q) * Rt(ie,1,q);
        exz = grad(ie,0,2,q) * Rs(ie,2,q) + Ne(ie,0,2,q) * Rt(ie,2,q);

        eyx = grad(ie,1,0,q) * Rs(ie,0,q) + Ne(ie,1,0,q) * Rt(ie,0,q);
        eyy = grad(ie,1,1,q) * Rs(ie,1,q) + Ne(ie,1,1,q) * Rt(ie,1,q);
        eyz = grad(ie,1,2,q) * Rs(ie,2,q) + Ne(ie,1,2,q) * Rt(ie,2,q);

        ezx = grad(ie,2,0,q) * Rs(ie,0,q) + Ne(ie,2,0,q) * Rt(ie,0,q);
        ezy = grad(ie,2,1,q) * Rs(ie,1,q) + Ne(ie,2,1,q) * Rt(ie,1,q);
        ezz = grad(ie,2,2,q) * Rs(ie,2,q) + Ne(ie,2,2,q) * Rt(ie,2,q);

#else
        exx = Real(0); exy = Real(0); exz = Real(0);
        eyx = Real(0); eyy = Real(0); eyz = Real(0);
        ezx = Real(0); ezy = Real(0); ezz = Real(0);

        // auxiliary grad
        for(int p = 0; p < NDIM; p ++) {
            // Rs shape(nspec_abs, NDIM^2, NGLLEM)
            exx += Rs(ie,0*NDIM+p,q) * grad(ie,0,p,q);
            exy += Rs(ie,0*NDIM+p,q) * grad(ie,1,p,q);
            exz += Rs(ie,0*NDIM+p,q) * grad(ie,2,p,q);
            eyx += Rs(ie,1*NDIM+p,q) * grad(ie,0,p,q);
            eyy += Rs(ie,1*NDIM+p,q) * grad(ie,1,p,q);
            eyz += Rs(ie,1*NDIM+p,q) * grad(ie,2,p,q);
            ezx += Rs(ie,2*NDIM+p,q) * grad(ie,0,p,q);
            ezy += Rs(ie,2*NDIM+p,q) * grad(ie,1,p,q);
            ezz += Rs(ie,2*NDIM+p,q) * grad(ie,2,p,q);
        }
        for(int l = 0; l < NDIM; l ++) {
            // Rt shape(nspec_abs, NDIM^3, NGLLEM)
            for(int p = 0; p < NDIM; p ++) {
                int l0 = (l*NDIM + 0) * NDIM + p;
                int l1 = (l*NDIM + 1) * NDIM + p;
                int l2 = (l*NDIM + 2) * NDIM + p;

                exx += Rt(ie,l0,q) * Ne(ie,l,0*NDIM+p,q);
                exy += Rt(ie,l0,q) * Ne(ie,l,1*NDIM+p,q);
                exz += Rt(ie,l0,q) * Ne(ie,l,2*NDIM+p,q);
                eyx += Rt(ie,l1,q) * Ne(ie,l,0*NDIM+p,q);
                eyy += Rt(ie,l1,q) * Ne(ie,l,1*NDIM+p,q);
                eyz += Rt(ie,l1,q) * Ne(ie,l,2*NDIM+p,q);
                ezx += Rt(ie,l2,q) * Ne(ie,l,0*NDIM+p,q);
                ezy += Rt(ie,l2,q) * Ne(ie,l,1*NDIM+p,q);
                ezz += Rt(ie,l2,q) * Ne(ie,l,2*NDIM+p,q);
            }
    }
#endif

    // change to strain
    constexpr Real half = 0.5;
    exy = half * (exy + eyx);
    exz = half * (exz + ezx);
    eyz = half * (eyz + ezy);
    eyx = exy;
    ezx = exz;
    ezy = eyz;

}

/**
 * @brief Add the surface-integral contribution from the physical faces of one
 *        PML element to pml_M_rhs, covering every (face, surface-GLL) pair.
 * @param sh_sigma full per-element stress field in Voigt packing, shape(NDIM,NDIM,NGLLEM)
 */
static inline void
add_surface_integral(
    int ispec_abs,
    const Real *__restrict sh_sigma, // shape(NDIM,NDIM,NGLLEM), stress in Voigt notation
    const View<int,2> pml_phy_faces,
    const View<int, 2> gll_nodes,
    const View<Real, 2> jacoSFw,
    const View<Real, 3> norm,
    const View<Real,3> Rt,
    View<Real,4> pml_M_rhs
)
{
    constexpr int NGLL2 = constants::NGLLSF;

    // loop over 6 faces, check if it's a physical face, if yes, compute surface integral and add to force
    for(int ib = 0; ib < 6*NGLL2; ++ib) {
        int igll2 = ib / 6;
        int ib_face = ib - igll2 * 6;
        int iface = pml_phy_faces(ispec_abs, ib_face);
        if(iface  < 0) continue; // not a physical face, skip

        int igll3 = gll_nodes(iface, igll2);
        Real jaco2Dw = jacoSFw(iface, igll2);

#ifndef USE_CURVSYS
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        int id = (i * NDIM + j) * NGLLEM + igll3;
        Real coef = Rt(ispec_abs,j,igll3) * norm(iface,igll2,j) * jaco2Dw;
        pml_M_rhs(ispec_abs,i,j,igll3) += sh_sigma[id] * coef;
    }}
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        Real s = 0.0;
        for(int j = 0; j < NDIM; j ++) {
            int idx = (i*NDIM+j)*NGLLEM+igll3;
            for(int k = 0; k < NDIM; k ++) {
                int idx1 = (l*NDIM + j) * NDIM + k;
                Real R = Rt(ispec_abs,idx1,igll3);
                s += sh_sigma[idx] * R * norm(iface,igll2,k);
            }
        }
        pml_M_rhs(ispec_abs, l,i, igll3) += s * jaco2Dw;
    }}
#endif
    }
}

static inline void
update_pml_M_and_force(
    int ie,int ie_glob, int q,
    View<Real,4> rhs,
    View<Real,4> rhs_prev,
    View<Real,4> Me,
    View<Real,4> coef,
    View<Real,2> jacodet,
    ViewFixed<Real, NGLLEM> wgll_elem,
    Real &tempx, Real &tempy, Real &tempz
)
{
    Real fac = jacodet(ie_glob, q) * wgll_elem(q);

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

template<typename ConstitutiveModel>
void compute_pml_force_el(
    const ConstitutiveModel& model,
    View<Real,4> pml_grad,
    View<Real,4> pml_grad_prev,
    View<Real,4> pml_mem_N,
    View<Real,4> pml_mem_M,
    const View<Real,4> pml_time_coef,
    const View<Real,3> Rsum,
    const View<Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<Real,4> pml_M_rhs_prev,
    const View<int,2> pml_phy_el2faces,
    const View<int, 2> pml_phy_gll_nodes,
    const View<Real, 2> pml_phy_jacoSFw,
    const View<Real, 3> pml_phy_norm,
    const View<Real,2> jacodet,
    const View<Real,4> pml_BT,
    const View<int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml)
{
    constexpr int NGLL = libgll::NGLL;
    auto hprimeT = libgll::hprimeT;
    auto wgll3d = libgll::wgll_elem;
    static_assert(NDIM == 3, "compute_strain_el is hardcoded for NDIM == 3");

    // Voigt(a,b) -> packed index
    constexpr int V[3][3] = {{0,5,4},{5,1,3},{4,3,2}};

    if (nspec_used <= 0) return;

    constexpr int NGLL2 = constants::NGLLSF;

    // cache hprimeT locally; it is independent of the element being processed
    Real hpT_local[NGLL][NGLL];
    for(int r = 0; r < NGLL; ++r) {
        for(int c = 0; c < NGLL; ++c) {
            hpT_local[r][c] = hprimeT(r, c);
        }
    }
    const Real* hpT = &hpT_local[0][0];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ispec_abs = ispec - offset_pml;
        const int ielem = ispec + offset;

        // -------- step 1: update PML memory and evaluate the stress at every GLL point --------
        Real sigma_a[6][NGLLEM];
        for(int q = 0; q < NGLLEM; ++q) {
            // update PML memory variable N and get grad from pml_grad
            update_pml_N(
                ispec_abs, q, pml_grad, pml_grad_prev,
                pml_time_coef, pml_mem_N
            );

            Real grad0[NDIM][NDIM];
            compute_pml_strain(
                ispec_abs, q, pml_mem_N, Rsum, Rtrans, pml_grad,
                grad0[0][0], grad0[0][1], grad0[0][2],
                grad0[1][0], grad0[1][1], grad0[1][2],
                grad0[2][0], grad0[2][1], grad0[2][2]
            );

            // compute stress
            model.compute_stress(
                ispec, q,
                grad0[0][0], grad0[1][1], grad0[2][2], grad0[1][2], grad0[0][2], grad0[0][1],
                sigma_a[0][q], sigma_a[1][q], sigma_a[2][q], sigma_a[3][q], sigma_a[4][q], sigma_a[5][q]
            );
        }

        // full per-element stress field in (i,j,q) form, reused for the surface integral below
        Real sigma_full[NDIM][NDIM][NGLLEM];
        for(int q = 0; q < NGLLEM; ++q) {
            for(int i = 0; i < NDIM; i ++) {
            for(int j = 0; j < NDIM; j ++) {
                sigma_full[i][j][q] = sigma_a[V[i][j]][q];
            }}
        }

        // -------- step 2: heaviest part: contract stress with shape-function gradients --------
        Real grad[NDIM][NDIM][NGLLEM] = {};
        Real sh_u[NDIM][NDIM][NGLLEM];

#ifndef USE_CURVSYS
        for(int ic = 0; ic < NDIM; ic ++) {
            for(int qp = 0; qp < NGLLEM; ++qp) {
                for(int a = 0; a < NDIM; a ++) {
                for(int b = 0; b < NDIM; b ++) {
                    int ii = V[a][b];
                    sh_u[a][b][qp] = sigma_a[ii][qp] * pml_BT(ispec_abs, b,ic, qp);
                }}
            }

            // compute dudxi for each component, then compute contribution to force
            for(int q = 0; q < NGLLEM; ++q) {
                const int k   = q / NGLL2;
                const int ij = q - k * NGLL2;
                const int j   = ij / NGLL;
                const int i   = ij - j * NGLL;

                Real tempx, tempy, tempz;
                for(int a = 0; a < NDIM; a ++) {
                    detail::compute_dudxi_single<Real>(
                        &sh_u[a][0][0], &sh_u[a][1][0], &sh_u[a][2][0],
                        hpT,i,j,k,ic,
                        tempx, tempy, tempz
                    );
                    grad[a][0][q] += tempx;
                    grad[a][1][q] += tempy;
                    grad[a][2][q] += tempz;
                }
            }
        }

        // now compute \sum_b Q_ab Rs_{b} and \nosum Q_ab Rt_{b}, fill into M_rhs and forces
        Real tempx_a[NGLLEM], tempy_a[NGLLEM], tempz_a[NGLLEM];
        for(int q = 0; q < NGLLEM; ++q) {
            for(int a = 0; a < NDIM; a ++) {
                for(int b = 0; b < NDIM; b ++) {
                    pml_M_rhs(ispec_abs, a, b, q) = -grad[a][b][q] * Rtrans(ispec_abs, b, q);
                }
            }
            Real tempx = 0.0, tempy = 0.0, tempz = 0.0;
            for(int a = 0; a < NDIM; a ++) {
                Real Rt = Rsum(ispec_abs, a, q);
                tempx -= grad[0][a][q] * Rt;
                tempy -= grad[1][a][q] * Rt;
                tempz -= grad[2][a][q] * Rt;
            }
            tempx_a[q] = tempx; tempy_a[q] = tempy; tempz_a[q] = tempz;
        }
#else
        for(int q = 0; q < NGLLEM; ++q) {
            Real fpml[NDIM] = {Real(0), Real(0), Real(0)};
            for(int a = 0; a < NDIM; a ++) {
                Real grad2[NDIM][NDIM] = {};
                for(int ic = 0; ic < NDIM; ic ++) {
                    for(int b = 0; b < NDIM; b ++) {
                        int ii = V[a][b];
                        for(int c = 0; c < NDIM; c ++) {
                            sh_u[b][c][q] = sigma_a[ii][q] * pml_BT(ispec_abs, c,ic, q);
                        }
                    }

                    const int k   = q / NGLL2;
                    const int ij = q - k * NGLL2;
                    const int j   = ij / NGLL;
                    const int i   = ij - j * NGLL;
                    Real tempx, tempy, tempz;
                    for(int b = 0; b < NDIM; b ++) {
                        detail::compute_dudxi_single<Real>(
                            &sh_u[b][0][0], &sh_u[b][1][0], &sh_u[b][2][0],
                            hpT,i,j,k,ic,
                            tempx, tempy, tempz
                        );
                        grad2[0][b] += tempx;
                        grad2[1][b] += tempy;
                        grad2[2][b] += tempz;
                    }
                }

                // sum over bc to get M_rhs and force
                // M_rhs(l,a) = - \sum_{bc} grad[b][c] * Rtrans(l,b,c)
                Real tempx = 0., tempy = 0., tempz = 0.;
                for(int b = 0; b < NDIM; b ++) {
                for(int c = 0; c < NDIM; c ++) {
                    tempx -= grad2[b][c] * Rtrans(ispec_abs,(0*NDIM+b)*NDIM+c, q);
                    tempy -= grad2[b][c] * Rtrans(ispec_abs,(1*NDIM+b)*NDIM+c, q);
                    tempz -= grad2[b][c] * Rtrans(ispec_abs,(2*NDIM+b)*NDIM+c, q);
                }}
                pml_M_rhs(ispec_abs, 0, a, q) = tempx;
                pml_M_rhs(ispec_abs, 1, a, q) = tempy;
                pml_M_rhs(ispec_abs, 2, a, q) = tempz;

                // force(a) = -sum_{bc} grad[b][c] * Rsum(b,c)  (single scalar for component a)
                Real fa = Real(0);
                for(int b = 0; b < NDIM; b ++) {
                for(int c = 0; c < NDIM; c ++) {
                    fa -= grad2[b][c] * Rsum(ispec_abs, (b*NDIM+c), q);
                }}
                fpml[a] = fa;
            }
            tempx_a[q] = fpml[0]; tempy_a[q] = fpml[1]; tempz_a[q] = fpml[2];
        }
#endif

        // add surface integral contribution to pml_M_rhs (uses the full per-element stress field)
        add_surface_integral(
            ispec_abs, &sigma_full[0][0][0],
            pml_phy_el2faces, pml_phy_gll_nodes, pml_phy_jacoSFw, pml_phy_norm,
            Rtrans, pml_M_rhs
        );

        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);

            // apply 1 / (jacodet * wgll3d) to M_rhs
            for(int i = 0; i < NDIM; i ++) {
            for(int j = 0; j < NDIM; j ++) {
                pml_M_rhs(ispec_abs, i, j, q) /= (jacodet(ielem, q) * wgll3d(q));
            }}

            // update M and force using M_rhs, M_rhs_prev and M
            Real tempx = tempx_a[q], tempy = tempy_a[q], tempz = tempz_a[q];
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
        const View<Real,4> pml_time_coef, \
        const View<Real,3> Rsum, \
        const View<Real,3> Rtrans, \
        View<Real,4> pml_M_rhs, \
        View<Real,4> pml_M_rhs_prev, \
        const View<int,2> pml_phy_el2faces, \
        const View<int, 2> pml_phy_gll_nodes, \
        const View<Real, 2> pml_phy_jacoSFw, \
        const View<Real, 3> pml_phy_norm, \
        const View<Real,2> jacodet, \
        const View<Real,4> pml_B, \
        const View<int,2>  conn, \
        View<Real,2>       force, \
        int ispec_start, int nspec_used,  \
        int offset, int offset_pml);

INSTANTIATE_MODEL(IsoLinearElastic)
INSTANTIATE_MODEL(AnisoLinearElastic)
INSTANTIATE_MODEL(ViscoElastic)


} // namespace kernels
} // namespace WaveSem3D

#endif
