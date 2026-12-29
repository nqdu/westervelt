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

// Shared with the regular strain stage in elastic.cpp.
void compute_dudx(
    int ielem,
    const Real u[NDIM][NGLLEM],
    const Real* __restrict hp,
    View<const Real,4> jacomat,
    Real dudx[NDIM][NDIM][NGLLEM],
    Real G[NDIM][NDIM][NGLLEM]
);

// Device counterparts live in gpu/elastic.cu and gpu/elastic_pml.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.
void compute_pml_strain_el_gpu(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const Real,4> pml_time_coef,
                       View<const Real,3> Rsum,
                       View<const Real,3> Rtrans,
                       View<Real,3> strain,
                       View<Real,4> pml_N,
                       View<Real,4> pml_N_rhs,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml,
                       const bool is_rk)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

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
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    View<Real,4> pml_M,
    View<Real,4> pml_M_rhs,
    View<Real,2> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    View<const uint8_t,1> pml_mask)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

// A PML direction mask has bit l set if direction l has a nonzero Rtrans.
// Without damping N(l) and M(l) add nothing to the strain or the force.
static constexpr int all_directions = (1 << NDIM) - 1;

// Newmark convolution of either elastic PML memory tensor, component by component.
// For fixed coefficients, store B_n = c0 X_n + c1 g_n between steps. Return the
// physical X for this step's strain or force before saving the next history.
// Zero initial conditions give B = 0, even when c0 underflows.
static inline Real advance_pml_memory(Real &history, Real g, Real c0, Real c1, Real c2)
{
    const Real current = history + c2 * g;
    history = c0 * current + c1 * g;
    return current;
}

// RK evaluates dN/dt from the current stage and leaves N unchanged.
static inline void compute_N_rhs(
    int ie,
    const Real grad[NDIM][NDIM][NGLLEM],
    View<const Real,4> coef,
    View<const Real,4> N,
    View<Real,4> N_rhs
)
{
#ifndef WSEM_USE_CURVSYS
    // dN{ij} = -beta_j N{ij} + u_{i,j}
    // beta_j = coef(ie,0,j,q)
    for(int i=0;i<NDIM;++i) {
    for(int j=0;j<NDIM;++j) {
    for(int q=0;q<NGLLEM;++q) {
        N_rhs(ie,i,j,q) = -coef(ie,0,j,q) * N(ie,i,j,q) + grad[i][j][q];
    }}}
#else
    // dN(l,i,j.:) = -beta(l,i,j) * N(l,i,j) + u_{i,j}
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        int idx = i*NDIM + j;
        for(int q = 0;q < NGLLEM; ++q) {
            N_rhs(ie,l,idx,q) =  -coef(ie,0,l,q) * N(ie,l,idx,q) + grad[i][j][q];
        }
    }}}

#endif
}

// Stretch the raw gradient G into the scratch space used for reference
// derivatives. Newmark consumes the current N while advancing its history.
// RK reads the stage N after compute_N_rhs. N of a direction outside the mask is
// neither read nor advanced.
template<bool RK>
static inline void compute_pml_grad(
    int ie, View<Real,4> N, View<const Real,4> coef,
    View<const Real,3> Rs, View<const Real,3> Rt,
    const Real G[NDIM][NDIM][NGLLEM], Real out[NDIM][NDIM][NGLLEM], int mask)
{
#ifndef WSEM_USE_CURVSYS
    for(int i = 0; i < NDIM; ++i) {
    for(int j = 0; j < NDIM; ++j) {
        if(!(mask & (1 << j))) {
            for(int q = 0; q < NGLLEM; ++q) out[i][j][q] = G[i][j][q] * Rs(ie,j,q);
            continue;
        }
        Real* __restrict history = &N(ie,i,j,0);
        for(int q = 0; q < NGLLEM; ++q) {
            const Real g = G[i][j][q];
            const Real n = RK ? history[q] : advance_pml_memory(
                history[q], g, coef(ie,0,j,q), coef(ie,1,j,q), coef(ie,2,j,q));
            out[i][j][q] = g * Rs(ie,j,q) + n * Rt(ie,j,q);
        }
    }}
#else
    // Each N(l,b,p) contributes to all three outputs a. Advance it only once.
    for(int b = 0; b < NDIM; ++b) {
        for(int a = 0; a < NDIM; ++a) {
            for(int q = 0; q < NGLLEM; ++q) out[a][b][q] = Real(0);
            for(int p = 0; p < NDIM; ++p) {
                const Real* __restrict rs = &Rs(ie,a*NDIM+p,0);
                for(int q = 0; q < NGLLEM; ++q) out[a][b][q] += rs[q] * G[b][p][q];
            }
        }
        for(int l = 0; l < NDIM; ++l) {
        if(!(mask & (1 << l))) continue;
        for(int p = 0; p < NDIM; ++p) {
            Real* __restrict history = &N(ie,l,b*NDIM+p,0);
            const Real* __restrict rt = &Rt(ie,l*NDIM*NDIM+p,0);
            for(int q = 0; q < NGLLEM; ++q) {
                const Real n = RK ? history[q] : advance_pml_memory(
                    history[q], G[b][p][q], coef(ie,0,l,q), coef(ie,1,l,q), coef(ie,2,l,q));
                for(int a = 0; a < NDIM; ++a)
                    out[a][b][q] += rt[a*NDIM*NGLLEM + q] * n;
            }
        }}
    }
#endif
}

// Shared by the strain-only and fused CPU loops.
static void pml_strain_elem_el(
    int ispec, int ielem, int ispec_abs,
    const View<const Real,2>& displ, const View<const Real,4>& jacomat,
    const View<const int,2>& conn, const View<const Real,4>& pml_time_coef,
    const View<const Real,3>& Rsum, const View<const Real,3>& Rtrans,
    const View<Real,3>& strain, const View<Real,4>& pml_N,
    const View<Real,4>& pml_N_rhs, bool is_rk, int mask)
{
    const Real* __restrict hp = libgll::hprime.data();

    // temporary buffer for strain at every GLL point of this element
    alignas(32) Real u[NDIM][NGLLEM], G[NDIM][NDIM][NGLLEM];
    alignas(32) Real dudx[NDIM][NDIM][NGLLEM];

    Real* __restrict S = &strain(ispec, 0, 0);            // [c*NGLLEM + q]

    // copy displacements at every GLL point of this element
    for(int q = 0; q < NGLLEM; ++q) {
        const int ig = conn(ispec, q);
        for(int ic = 0; ic < NDIM; ++ic) {
            u[ic][q] = displ(ig, ic);
        }
    }

    // compute dudx = du/dx at every GLL point of this element
    compute_dudx(ielem, u, hp, jacomat, dudx, G);

    auto &stretched = dudx;
    if(is_rk) {
        compute_N_rhs(ispec_abs, G, pml_time_coef, pml_N, pml_N_rhs);
        compute_pml_grad<true>(ispec_abs, pml_N, pml_time_coef, Rsum, Rtrans, G, stretched, mask);
    }
    else {
        compute_pml_grad<false>(ispec_abs, pml_N, pml_time_coef, Rsum, Rtrans, G, stretched, mask);
    }

    // compute the symmetric strain tensor in Voigt form at every GLL point of this element
    constexpr Real half = static_cast<Real>(0.5);
    for(int q = 0; q < NGLLEM; ++q) {
        S[0*NGLLEM + q] = stretched[0][0][q]; // xx
        S[1*NGLLEM + q] = stretched[1][1][q]; // yy
        S[2*NGLLEM + q] = stretched[2][2][q]; // zz
        S[3*NGLLEM + q] = half * (stretched[1][2][q] + stretched[2][1][q]); // yz
        S[4*NGLLEM + q] = half * (stretched[0][2][q] + stretched[2][0][q]); // xz
        S[5*NGLLEM + q] = half * (stretched[0][1][q] + stretched[1][0][q]); // xy
    }
}

/**
 * @brief Compute symmetric strain tensor (Voigt form) at every GLL point, PML case
 *
 * Voigt order: [xx, yy, zz, yz, xz, xy].
 *
 * @param displ   shape (nnode, ncomp), nodal displacements
 * @param jacomat shape (nspec, NDIM, NDIM, NGLLEM),
 *                jacomat(e, a, b, q) = d xi_a / d x_b
 * @param conn    shape (nspec, NGLLEM)
 * @param pml_time_coef Newmark coefficients or RK decay rates
 * @param Rsum instantaneous stretch coefficients
 * @param Rtrans convolutional stretch coefficients
 * @param pml_N shifted Newmark history or RK stage memory
 * @param pml_N_rhs RK derivative of N, empty under Newmark
 * @param strain  shape (nspec, 6, NGLLEM)
 * @param ispec_start starting spec index (inclusive)
 * @param nspec_used  number of specs to use
 * @param offset      offset to convert spec index to element index
 * @param offset_pml offset to convert spec index to abs element index for PML
 */
void compute_pml_strain_el(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const Real,4> pml_time_coef,
                       View<const Real,3> Rsum,
                       View<const Real,3> Rtrans,
                       View<Real,3> strain,
                       View<Real,4> pml_N,
                       View<Real,4> pml_N_rhs,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml,
                       const bool is_rk,
                       bool gpu_mode)
{

    if (nspec_used <= 0) return;

    if(gpu_mode) {
        compute_pml_strain_el_gpu(
            displ, jacomat, conn,
            pml_time_coef, Rsum, Rtrans, strain,
            pml_N, pml_N_rhs,
            ispec_start, nspec_used, offset, offset_pml,is_rk
        );
        return;
    }

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        const int ispec_abs = ispec - offset_pml;
        pml_strain_elem_el(ispec, ielem, ispec_abs, displ, jacomat, conn,
                           pml_time_coef, Rsum, Rtrans, strain, pml_N, pml_N_rhs, is_rk,
                           all_directions);
    }
}

// Add the current physical M to the force while advancing the shifted history.
// The mechanism l is the column in Cartesian coordinates and the row otherwise.
// M of a direction outside the mask starts at zero, has no forcing and is skipped.
static inline void update_pml_M_and_force(
    int ie, const Real *__restrict M_cur, View<Real,4> Me,
    View<const Real,4> coef, Real force[NDIM][NGLLEM], int mask)
{
    for(int i = 0; i < NDIM; ++i) {
    for(int l = 0; l < NDIM; ++l) {
        if(!(mask & (1 << l))) continue;
#ifndef WSEM_USE_CURVSYS
        const int row = i, col = l;
#else
        const int row = l, col = i;
#endif
        Real* __restrict history = &Me(ie,row,col,0);
        const Real* __restrict g = M_cur + (row*NDIM+col)*NGLLEM;
        for(int q = 0; q < NGLLEM; ++q) {
            force[i][q] += advance_pml_memory(
                history[q], g[q], coef(ie,0,l,q), coef(ie,1,l,q), coef(ie,2,l,q));
        }
    }}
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
 *               assigned, never accumulated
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

template<typename ConstitutiveModel>
static void pml_force_elem_el(
    int ispec, int ielem, int ispec_abs, const ConstitutiveModel& model,
    const View<const Real,3>& strain, const View<const Real,2>& jacodet,
    const View<const Real,4>& jacomat, const View<const int,2>& conn,
    const View<const Real,4>& pml_time_coef, const View<const Real,3>& Rsum,
    const View<const Real,3>& Rtrans, const View<Real,4>& pml_M,
    const View<Real,4>& pml_M_rhs, const View<Real,2>& force, bool is_rk, int mask)
{
    const Real *__restrict hpT = libgll::hprimeT.data();
    const Real *__restrict wgll3d = libgll::wgll_elem.data();
    static_assert(NDIM == 3, "compute_strain_el is hardcoded for NDIM == 3");

    // Voigt(a,b) -> packed index
    constexpr int V[3][3] = {{0,5,4},{5,1,3},{4,3,2}};
    alignas(32) Real sigma_a[6][NGLLEM];
#ifndef WSEM_USE_CURVSYS
    alignas(32) Real grad[NDIM][NDIM][NGLLEM];
    alignas(32) Real sh_u[NDIM][NDIM][NGLLEM];
#else
    alignas(32) Real grad[6][NDIM][NGLLEM];
    alignas(32) Real sh_u[NDIM][NGLLEM];
#endif
    alignas(32) Real sh_force[NDIM][NGLLEM];
    alignas(32) Real tempx_a[NGLLEM], tempy_a[NGLLEM], tempz_a[NGLLEM];
    // Current forcing of M for this element.
    alignas(32) Real M_local[NDIM*NDIM*NGLLEM];
    alignas(32) Real BT[NDIM][NGLLEM];

    model.compute_stress_element(ispec, &strain(ispec, 0, 0), sigma_a);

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
            if(!(mask & (1 << b))) continue;    // M_local(:,b) is not read either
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
    // The weighted derivative depends on the symmetric stress component
    // and direction c. Compute it once per Voigt entry, then reuse it for
    // both (a,b) and (b,a) without changing the contraction order.
    for(int ic = 0; ic < NDIM; ++ic) {
        for(int c = 0; c < NDIM; ++c) {
            const Real* __restrict jc = Jm + (ic*NDIM+c)*NGLLEM;
            for(int q = 0; q < NGLLEM; ++q) BT[c][q] = wgll3d[q] * Jd[q] * jc[q];
        }
        for(int v = 0; v < 6; ++v) {
            for(int c = 0; c < NDIM; ++c) {
                for(int q = 0; q < NGLLEM; ++q) sh_u[c][q] = sigma_a[v][q] * BT[c][q];
            }
            if(ic == 0) {
                detail::compute_dudxi_single(sh_u[0], sh_u[1], sh_u[2], hpT, ic,
                                             grad[v][0], grad[v][1], grad[v][2]);
            }
            else {
                detail::compute_dudxi_single(sh_u[0], sh_u[1], sh_u[2], hpT, ic,
                                             tempx_a, tempy_a, tempz_a);
                for(int q = 0; q < NGLLEM; ++q) {
                    grad[v][0][q] += tempx_a[q];
                    grad[v][1][q] += tempy_a[q];
                    grad[v][2][q] += tempz_a[q];
                }
            }
        }
    }

    const Real* __restrict Rt = &Rtrans(ispec_abs, 0, 0);  // [((l*NDIM+b)*NDIM+c)*NGLLEM + q]
    const Real* __restrict Rs = &Rsum(ispec_abs, 0, 0);    // [(b*NDIM+c)*NGLLEM + q]

    for(int a = 0; a < NDIM; ++a) {
        // M_rhs(l,a) = - sum_{bc} grad[b][c] * Rtrans(l,b,c). q is innermost so each
        // (b,c) term is a vectorised multiply-accumulate into the M_rhs row.
        for(int l = 0; l < NDIM; ++l) {
            if(!(mask & (1 << l))) continue;    // M_local(l,:) is not read either
            Real* __restrict m = M + (l*NDIM+a)*NGLLEM;   // pml_M_rhs(ispec_abs,l,a,q)
            for(int q = 0; q < NGLLEM; ++q) m[q] = Real(0);
            for(int b = 0; b < NDIM; ++b) {
            for(int c = 0; c < NDIM; ++c) {
                const Real* __restrict g  = grad[V[a][b]][c];
                const Real* __restrict rt = Rt + ((l*NDIM+b)*NDIM+c)*NGLLEM;
                for(int q = 0; q < NGLLEM; ++q) m[q] -= g[q] * rt[q];
            }}
        }

        // force(a) = - sum_{bc} grad[b][c] * Rsum(b,c)
        Real* __restrict f = sh_force[a];
        for(int q = 0; q < NGLLEM; ++q) f[q] = Real(0);
        for(int b = 0; b < NDIM; ++b) {
        for(int c = 0; c < NDIM; ++c) {
            const Real* __restrict g  = grad[V[a][b]][c];
            const Real* __restrict rs = Rs + (b*NDIM+c)*NGLLEM;
            for(int q = 0; q < NGLLEM; ++q) f[q] -= g[q] * rs[q];
        }}
    }
#endif

    // update force
    if(!is_rk) {
        update_pml_M_and_force(ispec_abs, M_local, pml_M, pml_time_coef, sh_force, mask);
    }
    else {
        update_M_rhs_and_force(
            ispec_abs, M_local, pml_M_rhs,
            pml_M, pml_time_coef,
            sh_force[0], sh_force[1], sh_force[2]
        );
    }

    for(int q = 0; q < NGLLEM; ++q) {
        const int inode = conn(ispec, q);

        // scatter force
        for(int i = 0; i < NDIM; ++i) {
            force(inode, i) += sh_force[i][q];
        }
    }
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
 * @param model      LinearElastic law providing compute_stress_element() on the CPU
 * @param strain     Voigt strain at every GLL point, shape(nspec,6,N), ordered
 *                   xx,yy,zz,yz,xz,xy. Inside the PML this is the STRETCHED strain
 *                   already produced by compute_pml_strain_el()
 * @param pml_M      stress-side memory tensor M_ij, shape(nspec_abs,NDIM,NDIM,N).
 *                   Newmark: shifted history advanced here in place.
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
 * @param pml_M_rhs  RK dM/dt slot, shape(nspec_abs,NDIM,NDIM,N). Empty under Newmark.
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

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        const int ispec_abs = ispec - offset_pml;
        pml_force_elem_el(ispec, ielem, ispec_abs, model, strain, jacodet, jacomat, conn,
                          pml_time_coef, Rsum, Rtrans, pml_M, pml_M_rhs, force, is_rk,
                          all_directions);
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
 * @brief strain and internal force inside the PML in one call. The CPU consumes each
 *        element's strain immediately, and the GPU uses one merged kernel.
 *
 * Arguments as in compute_pml_strain_el and compute_pml_internal_force_from_strain_el.
 * The optional mask skips inactive Newmark histories on CPU and CUDA/HIP (see elastic.hpp).
 * RK advances N and M with the state vector, so it always takes every direction.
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
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    View<Real,4> pml_M,
    View<Real,4> pml_M_rhs,
    View<Real,2> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode,
    View<const uint8_t,1> pml_mask)
{
    if (nspec_used <= 0) return;

    if(gpu_mode) {
        compute_pml_internal_force_el_gpu(
            model, displ, jacodet, jacomat, conn,
            pml_time_coef, Rsum, Rtrans,
            strain, pml_N, pml_N_rhs, pml_M, pml_M_rhs, force,
            ispec_start, nspec_used, offset, offset_pml, is_rk, pml_mask
        );
        return;
    }

    const View<const Real,3> strain_in = strain;
    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        const int ispec_abs = ispec - offset_pml;
        const int mask = is_rk || pml_mask.size() == 0 ? all_directions : pml_mask(ispec_abs);
        pml_strain_elem_el(ispec, ielem, ispec_abs, displ, jacomat, conn,
                           pml_time_coef, Rsum, Rtrans, strain, pml_N, pml_N_rhs, is_rk, mask);
        pml_force_elem_el(ispec, ielem, ispec_abs, model, strain_in, jacodet, jacomat, conn,
                          pml_time_coef, Rsum, Rtrans, pml_M, pml_M_rhs, force, is_rk, mask);
    }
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
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    View<Real,4> pml_M,
    View<Real,4> pml_M_rhs,
    View<Real,2> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode,
    View<const uint8_t,1> pml_mask);

} // namespace kernels
} // namespace WaveSem3D

#endif
