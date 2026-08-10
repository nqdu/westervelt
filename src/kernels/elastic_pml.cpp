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

// gpu stubs    
template<typename ConstitutiveModel>
void compute_pml_force_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<Real,4> pml_mem_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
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

// The current RHS (M_cur) is a pure in-element temporary; only ONE persistent
// buffer (rhs, = pml_M_rhs) is needed, holding the previous step's RHS. Read
// g_prev from it, compute Me, then overwrite it with g_cur for the next step.
// M_cur is the flat per-element block [(i*NDIM+j)*NGLLEM + q].
static inline void
update_pml_M_and_force(
    int ie,int q,
    const Real *__restrict M_cur,
    View<Real,4> rhs,
    View<Real,4> Me,
    View<const Real,4> coef,
    Real &tempx, Real &tempy, Real &tempz
)
{

#ifndef USE_CURVSYS
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        Real g_cur = M_cur[(i*NDIM+j)*NGLLEM + q];
        Real g_prev = rhs(ie,i,j,q);
        Me(ie,i,j,q) = coef(ie,0,j,q) * Me(ie,i,j,q) +
                      coef(ie,1,j,q) * g_prev +
                      coef(ie,2,j,q) * g_cur;
        rhs(ie,i,j,q) = g_cur;
    }}

    // compute forces temp_i += \sum_j Me_{ij} * J * wgll
    for(int j = 0; j < NDIM; j ++) {
        tempx += Me(ie,0,j,q);
        tempy += Me(ie,1,j,q);
        tempz += Me(ie,2,j,q);
    }

#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        Real g_cur = M_cur[(l*NDIM+i)*NGLLEM + q];
        Real g_prev = rhs(ie,l,i,q);
        Me(ie,l,i,q) = coef(ie,0,l,q) * Me(ie,l,i,q) +
                      coef(ie,1,l,q) * g_prev +
                      coef(ie,2,l,q) * g_cur;
        rhs(ie,l,i,q) = g_cur;
    }}

    // compute forces temp_i += \sum_{l} Me_{li} * J * wgll
    for(int l = 0; l < NDIM; l ++) {
        tempx += Me(ie,l,0,q);
        tempy += Me(ie,l,1,q);
        tempz += Me(ie,l,2,q);
    }
#endif
}


template<typename ConstitutiveModel>
void compute_pml_force_el(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<Real,4> pml_mem_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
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
            strain, pml_mem_M,
            pml_time_coef, Rsum, Rtrans,
            pml_M_rhs,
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
    alignas(32) Real sh_u[NDIM][NDIM][NGLLEM];
    alignas(32) Real sh_force[NDIM][NGLLEM];
    alignas(32) Real tempx_a[NGLLEM], tempy_a[NGLLEM], tempz_a[NGLLEM];
    // current-step RHS scratch (per element); pml_M_rhs is now the single persistent
    // buffer, so the current RHS lives here instead of in a second global array.
    alignas(32) Real M_local[NDIM*NDIM*NGLLEM];
#ifndef USE_CURVSYS
    alignas(32) Real BT[NDIM][NGLLEM];         // BT[b][q]      = wj*jacomat(ic,b)
#else
    alignas(32) Real BTc[NDIM][NDIM][NGLLEM];  // BTc[ic][c][q] = wj*jacomat(ic,c)
#endif

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ispec_abs = ispec - offset_pml;
        const int ielem = ispec + offset;

        // -------- step 1: evaluate the stress at every GLL point --------

        // compute stress at every GLL point
        for(int q = 0; q < NGLLEM; ++q) {
            model.compute_stress(
                ispec,q,strain(ispec, 0, q), strain(ispec, 1, q), strain(ispec, 2, q),
                strain(ispec, 3, q), strain(ispec, 4, q), strain(ispec, 5, q),
                sigma_a[0][q], sigma_a[1][q], sigma_a[2][q],
                sigma_a[3][q], sigma_a[4][q], sigma_a[5][q]
            );
        }

        // -------- step 2: heaviest part: contract stress with shape-function gradients --------

        // q-contiguous per-element blocks, and the integration weight
        // wj = jacodet*wgll3d. wj depends on neither ic, a nor b, so hoist it out of
        // all three loops (it used to be recomputed 27x per element); the shared
        // epilogue below reuses it too.
        const Real* __restrict Jd = &jacodet(ielem, 0);        // [q]
        const Real* __restrict Jm = &jacomat(ielem, 0, 0, 0);  // [(ic*NDIM+b)*NGLLEM + q]
        Real* __restrict M        = M_local; // [(a*NDIM+b)*NGLLEM + q]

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
                for(int q = 0; q < NGLLEM; ++q) bt[q] = wgll3d[q] * Jd[q] * jb[q];
            }

            for(int a = 0; a < NDIM; a ++) {
            for(int b = 0; b < NDIM; b ++) {
                const Real* __restrict s  = sigma_a[V[a][b]];
                const Real* __restrict bt = BT[b];
                for(int q = 0; q < NGLLEM; ++q) sh_u[a][b][q] = s[q] * bt[q];
            }}

            // compute dudxi for each component, then compute contribution to force
            for(int a = 0; a < NDIM; a ++) {
                detail::compute_dudxi_single(
                    &sh_u[a][0][0], &sh_u[a][1][0], &sh_u[a][2][0],
                    hpT, ic,
                    tempx_a, tempy_a, tempz_a
                );

                for(int q = 0; q < NGLLEM; q ++) {
                    grad[a][0][q] += tempx_a[q];
                    grad[a][1][q] += tempy_a[q];
                    grad[a][2][q] += tempz_a[q];
                }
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
            for(int q = 0; q < NGLLEM; ++q) bt[q] = wgll3d[q] * Jd[q] * jcc[q];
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
                        for(int q = 0; q < NGLLEM; ++q) sh_u[b][c][q] = s[q] * bt[q];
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
                    for(int q = 0; q < NGLLEM; ++q) {
                        grad[b][0][q] += tempx_a[q];
                        grad[b][1][q] += tempy_a[q];
                        grad[b][2][q] += tempz_a[q];
                    }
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
        // followed by vectorised multiplies, instead of NDIM*NDIM divisions per point.
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);

            // update M and force using M_rhs, M_rhs_prev and M
            Real tempx = sh_force[0][q], tempy = sh_force[1][q], tempz = sh_force[2][q];
            update_pml_M_and_force(
                ispec_abs, q, M_local, pml_M_rhs,
                pml_mem_M, pml_time_coef,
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
        View<const Real,3> strain, \
        View<Real,4> pml_mem_M, \
        View<const Real,4> pml_time_coef, \
        View<const Real,3> Rsum, \
        View<const Real,3> Rtrans, \
        View<Real,4> pml_M_rhs, \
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
