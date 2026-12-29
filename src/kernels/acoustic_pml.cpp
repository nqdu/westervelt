#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"
#include "kernels/acoustic.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;

// The regular displacement stage shares the gather in acoustic.cpp.
void compute_chi_derivatives_ac(
    int ispec, View<const Real,1> chi, View<const int,2> conn,
    View<const int,1> elem_look_up_wd, View<const int,2> conn_wd,
    View<const Real,2> chi_wd, Real dchidxi[NDIM][NGLLEM]);

// Device counterparts live in gpu/acoustic.cu and gpu/acoustic_pml.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.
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

void compute_pml_internal_force_from_displ_ac_gpu(
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,3> displ,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,const bool is_rk)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

// merged displacement + force inside the PML (gpu/acoustic_pml.cu)
void compute_pml_internal_force_ac_gpu(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,2> chi_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> displ,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    View<const uint8_t,1> pml_mask)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

namespace {

constexpr int all_directions = (1 << NDIM) - 1;

// Newmark carries c0 X + c1 g between steps. Recover the physical variable
// for the current displacement or force before saving the next history.
inline Real advance_pml_memory(Real& history, Real g, Real c0, Real c1, Real c2)
{
    const Real current = history + c2 * g;
    history = c0 * current + c1 * g;
    return current;
}

// Compute the local gradient once. The mask applies only to the convolution,
// so all physical derivative directions and all Rsum terms are retained.
void pml_displ_elem_ac(
    int ispec, int ielem, int ispec_pml, View<const Real,1> chi,
    View<const Real,2> xrho, View<const Real,4> jacomat, View<const int,2> conn,
    View<const int,1> elem_look_up_wd, View<const int,2> conn_wd,
    View<const Real,2> chi_wd, View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum, View<const Real,3> Rtrans, View<Real,3> displ,
    View<Real,3> pml_N, View<Real,3> pml_N_rhs, bool is_rk, int mask)
{
    alignas(32) Real dchidxi[NDIM][NGLLEM], grad[NDIM][NGLLEM];
    compute_chi_derivatives_ac(ispec, chi, conn, elem_look_up_wd, conn_wd, chi_wd, dchidxi);
    for(int a = 0; a < NDIM; ++a) {
        for(int q = 0; q < NGLLEM; ++q) {
            grad[a][q] = dchidxi[0][q] * jacomat(ielem,0,a,q)
                       + dchidxi[1][q] * jacomat(ielem,1,a,q)
                       + dchidxi[2][q] * jacomat(ielem,2,a,q);
        }
    }

#ifndef WSEM_USE_CURVSYS
    for(int l = 0; l < NDIM; ++l) {
        Real* __restrict u = &displ(ispec,l,0);
        const Real* __restrict rs = &Rsum(ispec_pml,l,0);
        const Real* __restrict g = grad[l];
        if(!(mask & (1 << l))) {
            for(int q = 0; q < NGLLEM; ++q) u[q] = rs[q] * g[q];
            continue;
        }
        Real* __restrict history = &pml_N(ispec_pml,l,0);
        const Real* __restrict rt = &Rtrans(ispec_pml,l,0);
        if(is_rk) {
            Real* __restrict rhs = &pml_N_rhs(ispec_pml,l,0);
            for(int q = 0; q < NGLLEM; ++q) {
                rhs[q] = -pml_time_coef(ispec_pml,0,l,q) * history[q] + g[q];
                u[q] = rs[q] * g[q] + rt[q] * history[q];
            }
        }
        else {
            for(int q = 0; q < NGLLEM; ++q) {
                const Real n = advance_pml_memory(history[q], g[q],
                    pml_time_coef(ispec_pml,0,l,q), pml_time_coef(ispec_pml,1,l,q),
                    pml_time_coef(ispec_pml,2,l,q));
                u[q] = rs[q] * g[q] + rt[q] * n;
            }
        }
    }
#else
    for(int a = 0; a < NDIM; ++a) {
        Real* __restrict u = &displ(ispec,a,0);
        for(int q = 0; q < NGLLEM; ++q) u[q] = Real(0);
        for(int j = 0; j < NDIM; ++j) {
            const Real* __restrict rs = &Rsum(ispec_pml,a*NDIM+j,0);
            for(int q = 0; q < NGLLEM; ++q) u[q] += rs[q] * grad[j][q];
        }
    }
    // Each N(l,j) contributes to all displacement components. Reuse its
    // physical value for the three contractions after advancing it once.
    alignas(32) Real current[NGLLEM];
    for(int l = 0; l < NDIM; ++l) {
        if(!(mask & (1 << l))) continue;
        for(int j = 0; j < NDIM; ++j) {
            const int idx = l*NDIM + j;
            Real* __restrict history = &pml_N(ispec_pml,idx,0);
            const Real* __restrict g = grad[j];
            if(is_rk) {
                Real* __restrict rhs = &pml_N_rhs(ispec_pml,idx,0);
                for(int q = 0; q < NGLLEM; ++q) {
                    current[q] = history[q];
                    rhs[q] = -pml_time_coef(ispec_pml,0,l,q) * current[q] + g[q];
                }
            }
            else {
                for(int q = 0; q < NGLLEM; ++q) {
                    current[q] = advance_pml_memory(history[q], g[q],
                        pml_time_coef(ispec_pml,0,l,q), pml_time_coef(ispec_pml,1,l,q),
                        pml_time_coef(ispec_pml,2,l,q));
                }
            }
            for(int a = 0; a < NDIM; ++a) {
                Real* __restrict u = &displ(ispec,a,0);
                const Real* __restrict rt = &Rtrans(ispec_pml,(l*NDIM+a)*NDIM+j,0);
                for(int q = 0; q < NGLLEM; ++q) u[q] += rt[q] * current[q];
            }
        }
    }
#endif

    for(int q = 0; q < NGLLEM; ++q) {
        const Real rhoinv = 1. / xrho(ispec,q);
        for(int a = 0; a < NDIM; ++a) displ(ispec,a,q) *= rhoinv;
    }
}

void pml_force_elem_ac(
    int ispec, int ielem, int ispec_pml, View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum, View<const Real,3> Rtrans, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<const int,2> conn, View<const Real,3> displ,
    View<Real,3> pml_M, View<Real,3> pml_M_rhs, View<Real,1> force, bool is_rk, int mask)
{
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();
    const Real* u[NDIM];
    for(int a = 0; a < NDIM; ++a) u[a] = &displ(ispec,a,0);
    alignas(32) Real sh_force[NDIM][NGLLEM];
    alignas(32) Real grad[NDIM][NGLLEM] = {};
    alignas(32) Real temp[NDIM][NGLLEM];
    alignas(32) Real temp_f[NGLLEM] = {};
    alignas(32) Real wj[NGLLEM];
#ifndef WSEM_USE_CURVSYS
    alignas(32) Real M_local[NDIM][NGLLEM];
#else
    // In curvilinear coordinates the differentiated flux is contracted
    // directly into the forcing of the three mechanisms.
    auto& M_local = grad;
    alignas(32) Real BTc[NDIM][NDIM][NGLLEM];
#endif

    // The integration weight is shared by all derivative directions.
    const Real* __restrict Jd = &jacodet(ielem, 0);
    for(int q = 0; q < NGLLEM; ++q) wj[q] = Jd[q] * wgll3D[q];

#ifndef WSEM_USE_CURVSYS
    // Differentiate along every reference direction.
    for(int ic = 0; ic < NDIM; ic ++) {
        for(int a = 0; a < NDIM; a ++) {
            for(int q = 0; q < NGLLEM; ++q) {
                sh_force[a][q] = u[a][q] * jacomat(ielem,ic,a,q) * wj[q];
            }
        }

        // compute grad
        detail::compute_dudxi_single(
            &sh_force[0][0], &sh_force[1][0], &sh_force[2][0],
            hpT, ic,
            temp[0], temp[1], temp[2]
        );

        // add to grad
        for(int q = 0; q < NGLLEM; ++q) {
            grad[0][q] += temp[0][q];
            grad[1][q] += temp[1][q];
            grad[2][q] += temp[2][q];
        }
    }

    // Only the convolutional force can skip inactive directions.
    for(int a = 0; a < NDIM; a ++) {
        if(!(mask & (1 << a))) continue;
        Real* __restrict m = M_local[a];
        for(int q = 0; q < NGLLEM; ++q) {
            m[q] = -grad[a][q] * Rtrans(ispec_pml,a,q);
        }
    }

    // Keep the instantaneous contribution in every direction.
    for(int q = 0; q < NGLLEM; ++q) {
        temp_f[q] = grad[0][q] * Rsum(ispec_pml,0,q) +
                    grad[1][q] * Rsum(ispec_pml,1,q) +
                    grad[2][q] * Rsum(ispec_pml,2,q);
        temp_f[q] = - temp_f[q];
    }
#else
    // Reuse the weighted Jacobian across all displacement components.
    const Real* __restrict Jm = &jacomat(ielem, 0, 0, 0);
    for(int ic = 0; ic < NDIM; ++ic)
    for(int b = 0; b < NDIM; ++b) {
        const Real* __restrict jb = Jm + (ic*NDIM+b)*NGLLEM;
        Real* __restrict bt = BTc[ic][b];
        for(int q = 0; q < NGLLEM; ++q) bt[q] = wj[q] * jb[q];
    }

    const Real* __restrict Rt = &Rtrans(ispec_pml, 0, 0);  // [((l*NDIM+a)*NDIM+b)*NGLLEM + q]
    const Real* __restrict Rs = &Rsum(ispec_pml, 0, 0);    // [(a*NDIM+b)*NGLLEM + q]

    for(int ic = 0; ic < NDIM; ic ++) {
    for(int a = 0; a < NDIM; a ++) {
        const Real* __restrict ua = u[a];
        for(int b = 0; b < NDIM; b ++) {
            const Real* __restrict bt = BTc[ic][b];
            Real* __restrict o = sh_force[b];
            for(int q = 0; q < NGLLEM; ++q) o[q] = ua[q] * bt[q];
        }

        detail::compute_dudxi_single(
            &sh_force[0][0], &sh_force[1][0], &sh_force[2][0],
            hpT, ic,
            temp[0], temp[1], temp[2]
        );

        // grad[l] -= sum_b temp[b] * Rtrans(l,a,b);  q innermost -> vectorises
        for(int l = 0; l < NDIM; ++l) {
            if(!(mask & (1 << l))) continue;
            Real* __restrict g = grad[l];
            for(int b = 0; b < NDIM; b ++) {
                const Real* __restrict t  = temp[b];
                const Real* __restrict rt = Rt + ((l*NDIM+a)*NDIM+b)*NGLLEM;
                for(int q = 0; q < NGLLEM; ++q) g[q] -= t[q] * rt[q];
            }
        }

        // temp_f -= sum_b temp[b] * Rsum(a,b)
        for(int b = 0; b < NDIM; b ++) {
            const Real* __restrict t  = temp[b];
            const Real* __restrict rs = Rs + (a*NDIM+b)*NGLLEM;
            for(int q = 0; q < NGLLEM; ++q) temp_f[q] -= t[q] * rs[q];
        }
    }}

#endif

    // Add the physical M in mechanism order. An inactive mechanism has zero
    // forcing and zero initial M. RK needs every derivative in the state vector.
    alignas(32) Real memory_force[NGLLEM] = {};
    for(int l = 0; l < NDIM; ++l) {
        if(!(mask & (1 << l))) continue;
        Real* __restrict history = &pml_M(ispec_pml,l,0);
        const Real* __restrict g = M_local[l];
        if(is_rk) {
            Real* __restrict rhs = &pml_M_rhs(ispec_pml,l,0);
            for(int q = 0; q < NGLLEM; ++q) {
                rhs[q] = -pml_time_coef(ispec_pml,0,l,q) * history[q] + g[q];
                memory_force[q] += history[q];
            }
        }
        else {
            for(int q = 0; q < NGLLEM; ++q) {
                memory_force[q] += advance_pml_memory(history[q], g[q],
                    pml_time_coef(ispec_pml,0,l,q), pml_time_coef(ispec_pml,1,l,q),
                    pml_time_coef(ispec_pml,2,l,q));
            }
        }
    }
    for(int q = 0; q < NGLLEM; ++q)
        force(conn(ispec,q)) += temp_f[q] + memory_force[q];
}

} // namespace

/**
 * @brief fluid displacement inside the PML, u_i = 1/rho (Rsum_i grad_i + Rtrans_i N_i)
 *        in Cartesian coordinates, or u_i = 1/rho (Rsum_{ij} grad_j + sum_l Rtrans_{lij} N_{lj})
 *        under WSEM_USE_CURVSYS (CPML.pdf 3.20/3.22).
 *
 * Also advances the memory vector N: the analytic convolution recurrence under Newmark,
 * or dN/dt into pml_N_rhs under RK, where the integrator owns pml_N itself.
 *
 * The displacement gather includes weak-discontinuity jumps inside the PML.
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
 * @param pml_N shifted Newmark history or RK stage state, shape(nspec_abs,NDIM/NDIM^2,N)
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
            displ,pml_N,pml_N_rhs,
            ispec_start,nspec_used,offset,offset_pml,is_rk
        );
        return;
    }

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        pml_displ_elem_ac(ispec, ispec + offset, ispec - offset_pml, chi, xrho, jacomat,
                          conn, elem_look_up_wd, conn_wd, chi_wd, pml_time_coef,
                          Rsum, Rtrans, displ, pml_N, pml_N_rhs, is_rk, all_directions);
    }
}

/**
 * @brief compute PML force for acoustic wave equation, advancing the M memory variable
 *
 * NOTE on the M shape. Unlike pml_N, pml_M does NOT grow under WSEM_USE_CURVSYS. From
 * CPML.pdf (3.19),
 *
 *     N_i^lambda = e^{-beta_l t} H(t) * d_i chi        (free index i, per mechanism)
 *     M^lambda   = R^lambda_{ik} e^{-beta_l t} H(t) * d_k u_i
 *
 * M is contracted over BOTH i and k, so it is a scalar per mechanism and there are
 * NDIM mechanisms -- NDIM entries in Cartesian and curvilinear alike. N keeps a free
 * spatial index on top of the mechanism index, which is why it is NDIM in Cartesian
 * (where lambda coincides with the direction) and NDIM^2 = N_{li} under WSEM_USE_CURVSYS.
 * This differs from the elastic solver, where (3.11) makes M_ij a full tensor.
 *
 * @param pml_time_coef convolution coefficients, shape(nspec_pml,3,NDIM,NGLLEM) for
 *                      Newmark; shape(nspec_pml,1,NDIM,NGLLEM) holding beta_l for rk
 * @param Rsum instantaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLLEM)
 * @param jacodet jacobian determinant at quadrature points, shape(nelmnts,NGLLEM), indexed by the mesh element ielem
 * @param jacomat inverse jacobian matrix, shape(nelmnts,NDIM,NDIM,NGLLEM), indexed by ielem
 * @param conn connectivity of the mesh, shape(nspec,NGLLEM)
 * @param displ fluid displacement, shape(nspec,NDIM,NGLLEM)
 * @param pml_M shifted Newmark history or RK stage state, shape(nspec_pml,NDIM,NGLLEM)
 * @param pml_M_rhs RK dM/dt slot, same shape as pml_M. Empty under Newmark.
 * @param force output force, accumulated; shape(ndof)
 * @param ispec_start starting element index
 * @param nspec_used number of elements to compute
 * @param offset offset for the element index in the global mesh
 * @param offset_pml offset for the element index in the PML region
 * @param is_rk select the rk (derivative) path rather than the Newmark recurrence
 * @param gpu_mode dispatch to the GPU implementation
 */
void compute_pml_internal_force_from_displ_ac(
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,3> displ,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,const bool is_rk,bool gpu_mode)
{
    if(gpu_mode) {
        compute_pml_internal_force_from_displ_ac_gpu(
            pml_time_coef, Rsum, Rtrans, jacodet, jacomat,
            conn, displ, pml_M,
            pml_M_rhs, force,
            ispec_start, nspec_used, offset, offset_pml, is_rk
        );
        return;
    }

    if(nspec_used <= 0) {
        return;
    }

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        pml_force_elem_ac(ispec, ispec + offset, ispec - offset_pml, pml_time_coef,
                          Rsum, Rtrans, jacodet, jacomat, conn, displ, pml_M,
                          pml_M_rhs, force, is_rk, all_directions);
    }
}

/**
 * @brief Compute displacement and internal force together for each absorbing element.
 *        An empty mask and RK both enable every mechanism. See acoustic.hpp.
 */
void compute_pml_internal_force_ac(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,2> chi_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> displ,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode,
    View<const uint8_t,1> pml_mask)
{
    if(nspec_used <= 0) return;

    if(gpu_mode) {
        compute_pml_internal_force_ac_gpu(
            chi, xrho, jacodet, jacomat, conn, elem_look_up_wd, conn_wd, chi_wd,
            pml_time_coef, Rsum, Rtrans,
            displ, pml_N, pml_N_rhs, pml_M, pml_M_rhs, force,
            ispec_start, nspec_used, offset, offset_pml, is_rk, pml_mask
        );
        return;
    }

    const View<const Real,3> displ_in = displ;
    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        const int ispec_pml = ispec - offset_pml;
        const int mask = is_rk || pml_mask.size() == 0 ? all_directions : pml_mask(ispec_pml);
        pml_displ_elem_ac(ispec, ielem, ispec_pml, chi, xrho, jacomat, conn,
                          elem_look_up_wd, conn_wd, chi_wd, pml_time_coef,
                          Rsum, Rtrans, displ, pml_N, pml_N_rhs, is_rk, mask);
        pml_force_elem_ac(ispec, ielem, ispec_pml, pml_time_coef, Rsum, Rtrans,
                          jacodet, jacomat, conn, displ_in, pml_M, pml_M_rhs,
                          force, is_rk, mask);
    }
}

} // namespace kernels
} // namespace WaveSem3D