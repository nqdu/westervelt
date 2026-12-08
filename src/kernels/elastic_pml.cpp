#ifndef _WSEM_KERNELS_ELASTIC_PML_HPP
#define _WSEM_KERNELS_ELASTIC_PML_HPP

#include "kernels/constituitive.hpp"
#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"
#include "kernels/elastic.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NGLLEM;
using constants::NDIM;
using constants::NGLL;

// Device counterparts of the routines below; the real kernels live in gpu/elastic_pml.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.
template<typename ConstitutiveModel>
void compute_pml_internal_force_from_strain_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<Real,4> pml_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,const bool is_rk)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

// merged strain + force inside the PML (gpu/elastic_pml.cu)
template<typename ConstitutiveModel>
void compute_pml_internal_force_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> strain,
    View<Real,4> pml_grad,
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    View<Real,4> pml_M,
    View<Real,4> pml_M_rhs,
    View<Real,2> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/**
 * @brief Newmark path: advance this element's stress-side PML memory tensor M by
 *        one step with the analytic convolution recurrence, and add it to the force.
 *
 * Integrates dM_ij/dt = -beta_j M_ij + M_cur (CPML.pdf 3.11) exactly, assuming the
 * source is linear over the step: M <- c0*M + c1*M_cur(t_n) + c2*M_cur(t_n+1), with
 * (c0,c1,c2) = (exp(-beta*dt), ...) precomputed by get_pml_conv_coefs(). The current
 * RHS is a pure in-element temporary, so only ONE persistent buffer is needed: read
 * the previous step's RHS out of `rhs`, then overwrite it with this step's.
 *
 * The force picks up the JUST-UPDATED M, i.e. M at t_{n+1}, matching the Newmark
 * convention that the whole force is evaluated at the new displacement.
 *
 * @param ie      absorbing-element index (0..nspec_abs-1), NOT the global element id
 * @param M_cur   this step's RHS for the element, flat block [(i*NDIM+j)*NGLLEM + q];
 *                physically -Q_ij * Rtrans_j, the stretched stress divergence
 * @param rhs     persistent previous-step RHS, shape(nspec_abs,NDIM,NDIM,N); read then
 *                overwritten with M_cur. Under WSEM_USE_CURVSYS the index pair is (l,i)
 *                (mechanism, component) rather than the Cartesian tensor (i,j)
 * @param Me      the memory tensor M itself, same shape as rhs; updated in place
 * @param coef    convolution coefficients, shape(nspec_abs,3,NDIM,N); coef(ie,0/1/2,j,q)
 *                are c0/c1/c2 for decay rate beta_j. Cartesian indexes them by the
 *                tensor COLUMN j, curvilinear by the mechanism ROW l
 * @param tempx/tempy/tempz  per-q force accumulators for the three components; the
 *                row-sum (Cartesian) or column-sum (curvilinear) of M is added in place
 */
static inline void
update_pml_M_and_force(
    int ie,
    const Real *__restrict M_cur,
    View<Real,4> rhs,
    View<Real,4> Me,
    View<const Real,4> coef,
    Real *__restrict tempx, 
    Real *__restrict tempy, 
    Real *__restrict tempz
)
{

#ifndef WSEM_USE_CURVSYS
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        for(int q=0;q<NGLLEM;++q) {
            Real g_cur = M_cur[(i*NDIM+j)*NGLLEM + q];
            Real g_prev = rhs(ie,i,j,q);
            Me(ie,i,j,q) = coef(ie,0,j,q) * Me(ie,i,j,q) +
                        coef(ie,1,j,q) * g_prev +
                        coef(ie,2,j,q) * g_cur;
            rhs(ie,i,j,q) = g_cur;
        }
    }}

    // compute forces temp_i += \sum_j Me_{ij} * J * wgll
    for(int j = 0; j < NDIM; j ++) {
        for(int q = 0; q < NGLLEM; ++q) {
            tempx[q] += Me(ie,0,j,q);
            tempy[q] += Me(ie,1,j,q);
            tempz[q] += Me(ie,2,j,q);
        }
    }

#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        for(int q=0;q<NGLLEM;++q) {
            Real g_cur = M_cur[(l*NDIM+i)*NGLLEM + q];
            Real g_prev = rhs(ie,l,i,q);
            Me(ie,l,i,q) = coef(ie,0,l,q) * Me(ie,l,i,q) +
                          coef(ie,1,l,q) * g_prev +
                          coef(ie,2,l,q) * g_cur;
            rhs(ie,l,i,q) = g_cur;
        }
    }}

    // compute forces temp_i += \sum_{l} Me_{li} * J * wgll
    for(int l = 0; l < NDIM; l ++) {
        for(int q=0;q<NGLLEM;++q) {
            tempx[q] += Me(ie,l,0,q);
            tempy[q] += Me(ie,l,1,q);
            tempz[q] += Me(ie,l,2,q);
        }
    }
#endif
}


/**
 * @brief RK path: evaluate dM/dt for this element and add the current M to the force.
 *
 * The LDDRK integrator advances M itself (it is a block of the rk state vector y), so
 * this only writes the time derivative dM_ij/dt = -beta_j M_ij + M_cur into the matching
 * block of y_rhs. Unlike the Newmark path it ASSIGNS rather than accumulates, which is
 * why rk_update() does not have to zero the PML slots.
 *
 * The force picks up the CURRENT (stage) M, not an updated one -- the whole right hand
 * side must be evaluated at one consistent stage state.
 *
 * @param ie     absorbing-element index (0..nspec_abs-1), NOT the global element id
 * @param M_cur  this step's RHS for the element, flat block [(i*NDIM+j)*NGLLEM + q];
 *               physically -Q_ij * Rtrans_j, the stretched stress divergence
 * @param rhs    dM/dt slot of the rk state vector, shape(nspec_abs,NDIM,NDIM,N);
 *               assigned, never accumulated. Same array as the Newmark previous-RHS
 *               buffer, but a completely different meaning
 * @param Me     the memory tensor M, a view into the rk state vector y; read only here
 * @param coef   decay rates, shape(nspec_abs,1,NDIM,N) on this path -- slot 0 holds
 *               beta_j directly, NOT the (c0,c1,c2) triple the Newmark path stores
 * @param tempx/tempy/tempz  per-q force accumulators for the three components; the
 *               row-sum (Cartesian) or column-sum (curvilinear) of M is added in place
 */
static void update_M_rhs_and_force(
    int ie,
    const Real *__restrict M_cur,
    View<Real,4> rhs,
    View<Real,4> Me,
    View<const Real,4> coef,
    Real *__restrict tempx, 
    Real *__restrict tempy, 
    Real *__restrict tempz
)
{
    auto cview = ViewFixed<const Real,NDIM,NGLLEM>(&coef(ie,0,0,0));
#ifndef WSEM_USE_CURVSYS
    // M_rhs(i,j,:) = -coef(j,:) * Me(i,j,:) + M_cur(i,j,:)
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        for(int q=0;q<NGLLEM;++q) {
            rhs(ie,i,j,q) = -cview(j,q) * Me(ie,i,j,q) + M_cur[(i*NDIM+j)*NGLLEM + q];
        }
    }}

    // compute forces temp_i += \sum_j Me_{ij} * J * wgll
    for(int j = 0; j < NDIM; j ++) {
        for(int q = 0; q < NGLLEM; ++q) {
            tempx[q] += Me(ie,0,j,q);
            tempy[q] += Me(ie,1,j,q);
            tempz[q] += Me(ie,2,j,q);
        }
    }

#else
    // M_rhs(l,i,:) = -coef(l,:) * Me(l,i,:) + M_cur(l,i,:)
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        for(int q=0;q<NGLLEM;++q) {
            // Real g_cur = M_cur[(l*NDIM+i)*NGLLEM + q];
            // Real g_prev = rhs(ie,l,i,q);
            // Me(ie,l,i,q) = coef(ie,0,l,q) * Me(ie,l,i,q) +
            //               coef(ie,1,l,q) * g_prev +
            //               coef(ie,2,l,q) * g_cur;
            // rhs(ie,l,i,q) = g_cur;
            rhs(ie,l,i,q) = -cview(l,q) * Me(ie,l,i,q) + M_cur[(l*NDIM+i)*NGLLEM + q];
        }
    }}

    // compute forces temp_i += \sum_{l} Me_{li} * J * wgll
    for(int l = 0; l < NDIM; l ++) {
        for(int q=0;q<NGLLEM;++q) {
            tempx[q] += Me(ie,l,0,q);
            tempy[q] += Me(ie,l,1,q);
            tempz[q] += Me(ie,l,2,q);
        }
    }
#endif
}

/**
 * @brief assemble the elastic internal force inside the PML, and advance (Newmark) or
 *        differentiate (RK) the stress-side memory tensor M.
 *
 * Evaluates the two PML terms of CPML.pdf (3.11):
 *   rho dv_i/dt = -int sigma_ij d/dx_j (psi / kappa_j) dV + sum_j int M_ij psi dV
 *   dM_ij/dt    = -beta_j M_ij - d/dx_j( ((alpha_j-beta_j)/kappa_j) psi ) sigma_ij
 * Both stretching factors are applied pointwise at the node, i.e. Rsum/Rtrans are
 * pulled outside the derivative, so Q_ij = int sigma_ij dpsi/dx_j is formed once and
 * reused for the force (weighted by Rsum) and for the M source (weighted by Rtrans).
 *
 * Shapes below use N for the trailing GLL extent: N == constants::NGLLEM on the host,
 * gpu::NGLL3PAD when gpu_mode is set (the pad entries are never read). Element indices
 * come in two flavours -- `ispec` is local to this rank's element list, `ispec-offset_pml`
 * indexes the absorbing-only arrays, and `ispec+offset` is the global mesh element.
 *
 * @param model      constitutive law providing compute_stress(); either LinearElastic
 *                   (isotropic or anisotropic) or ViscoElastic (which folds in att_eps)
 * @param strain     Voigt strain at every GLL point, shape(nspec,6,N), ordered
 *                   xx,yy,zz,yz,xz,xy. Inside the PML this is the STRETCHED strain
 *                   already produced by compute_pml_strain_el()
 * @param pml_M      stress-side memory tensor M_ij, shape(nspec_abs,NDIM,NDIM,N).
 *                   Newmark: a standalone array advanced here in place.
 *                   RK: a view into the rk state vector y, read-only here.
 *                   Under WSEM_USE_CURVSYS the index pair is (l,i) = (mechanism, component)
 * @param pml_time_coef  time-integration coefficients, and the one array whose SHAPE
 *                   depends on the scheme: shape(nspec_abs,3,NDIM,N) holding
 *                   (c0,c1,c2) under Newmark, shape(nspec_abs,1,NDIM,N) holding the
 *                   raw decay rate beta under RK
 * @param Rsum       instantaneous stretch R^Sigma = 1/kappa_j.
 *                   shape(nspec_abs,NDIM,N) in Cartesian, (nspec_abs,NDIM*NDIM,N)
 *                   under WSEM_USE_CURVSYS where it becomes a full tensor
 * @param Rtrans     convolutional stretch R^lambda = (alpha_j-beta_j)/kappa_j.
 *                   shape(nspec_abs,NDIM,N) in Cartesian, (nspec_abs,NDIM*NDIM*NDIM,N)
 *                   under WSEM_USE_CURVSYS, indexed [((l*NDIM+a)*NDIM+b)*N + q]
 * @param pml_M_rhs  shape(nspec_abs,NDIM,NDIM,N), meaning set by is_rk: the persistent
 *                   PREVIOUS-step RHS under Newmark, the dM/dt slot of y_rhs under RK
 * @param jacodet    Jacobian determinant per GLL point, shape(nspec_global,N); indexed
 *                   by the GLOBAL element id ispec+offset, not the local one
 * @param jacomat    inverse Jacobian dxi_a/dx_b, shape(nspec_global,NDIM,NDIM,N), also
 *                   indexed globally
 * @param conn       local element -> global dof map, shape(nspec,NGLLEM)
 * @param force      force accumulator, shape(ndof,NDIM); ACCUMULATED into (+=), so the
 *                   caller must zero it once per step (Newmark) or stage (RK)
 * @param ispec_start first local element to process
 * @param nspec_used  how many elements to process; returns immediately if <= 0
 * @param offset      added to ispec to reach the global mesh element (jacodet/jacomat)
 * @param offset_pml  subtracted from ispec to reach the absorbing-only arrays
 * @param is_rk       false: advance M with the analytic recurrence and use the updated M
 *                    in the force. true: write dM/dt to pml_M_rhs and use the stage M
 * @param gpu_mode    dispatch to the GPU kernel; every View must then be device memory
 *                    and the trailing extent must be NGLL3PAD
 */
template<typename ConstitutiveModel>
void compute_pml_internal_force_from_strain_el(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<Real,4> pml_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode)
{
    if (nspec_used <= 0) return;

    if(gpu_mode) {
        compute_pml_internal_force_from_strain_el_gpu(
            model,
            strain, pml_M,
            pml_time_coef, Rsum, Rtrans,
            pml_M_rhs,
            jacodet, jacomat, conn, force,
            ispec_start, nspec_used, offset, offset_pml,
            is_rk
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
#ifndef WSEM_USE_CURVSYS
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

#ifndef WSEM_USE_CURVSYS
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

        // update force
        if(!is_rk) {
            update_pml_M_and_force(
                ispec_abs, M_local, pml_M_rhs,
                pml_M, pml_time_coef,
                sh_force[0], sh_force[1], sh_force[2]
            );
        }
        else {
            update_M_rhs_and_force(
                ispec_abs, M_local, pml_M_rhs,
                pml_M, pml_time_coef,
                sh_force[0], sh_force[1], sh_force[2]
            );
        }

        // followed by vectorised multiplies, instead of NDIM*NDIM divisions per point.
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);

            // scatter force
            for(int i = 0; i < NDIM; ++i) {
                force(inode, i) += sh_force[i][q];
            }
        }
    }
}

// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(model) \
    template void compute_pml_internal_force_from_strain_el<model>( \
        const model& model, \
        View<const Real,3> strain, \
        View<Real,4> pml_M, \
        View<const Real,4> pml_time_coef, \
        View<const Real,3> Rsum, \
        View<const Real,3> Rtrans, \
        View<Real,4> pml_M_rhs, \
        View<const Real,2> jacodet, \
        View<const Real,4> pml_B, \
        View<const int,2>  conn, \
        View<Real,2>       force, \
        int ispec_start, int nspec_used,  \
        int offset, int offset_pml,const bool is_rk,  \
        bool gpu_mode);

// Only LinearElastic: the PML runs the elastic law even under attenuation (see
// solver/elastic/compute_forces.cpp for why), so ViscoElastic is never instantiated
// here and the hot PML kernel stays free of the SLS loop and the att_eps traffic.
INSTANTIATE_MODEL(LinearElastic)



/**
 * @brief strain and internal force inside the PML in one call: the same result as
 *        compute_pml_strain_el followed by compute_pml_internal_force_from_strain_el (strain, pml_grad and
 *        pml_N / pml_N_rhs are still written). On the GPU this is one merged kernel;
 *        on the host the two routines run one after the other.
 *
 * Arguments as in compute_pml_strain_el and compute_pml_internal_force_from_strain_el.
 */
template<typename ConstitutiveModel>
void compute_pml_internal_force_el(
    const ConstitutiveModel& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> strain,
    View<Real,4> pml_grad,
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    View<Real,4> pml_M,
    View<Real,4> pml_M_rhs,
    View<Real,2> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode)
{
    if (nspec_used <= 0) return;

    if(gpu_mode) {
        compute_pml_internal_force_el_gpu(
            model, displ, jacodet, jacomat, conn,
            pml_time_coef, Rsum, Rtrans,
            strain, pml_grad, pml_N, pml_N_rhs, pml_M, pml_M_rhs, force,
            ispec_start, nspec_used, offset, offset_pml, is_rk
        );
        return;
    }

    compute_pml_strain_el(
        displ, jacomat, conn, pml_time_coef, Rsum, Rtrans,
        strain, pml_grad, pml_N, pml_N_rhs,
        ispec_start, nspec_used, offset, offset_pml, is_rk, false
    );
    compute_pml_internal_force_from_strain_el(
        model, strain, pml_M, pml_time_coef, Rsum, Rtrans, pml_M_rhs,
        jacodet, jacomat, conn, force,
        ispec_start, nspec_used, offset, offset_pml, is_rk, false
    );
}

template void compute_pml_internal_force_el<LinearElastic>(
    const LinearElastic& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> strain,
    View<Real,4> pml_grad,
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    View<Real,4> pml_M,
    View<Real,4> pml_M_rhs,
    View<Real,2> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode);

} // namespace kernels
} // namespace WaveSem3D

#endif
