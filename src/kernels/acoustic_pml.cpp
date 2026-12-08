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

// Device counterparts of the routines below; the real kernels live in gpu/acoustic_pml.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.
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
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

namespace {

/**
 * @brief Newmark path: advance the fluid stress-side PML memory vector M one step
 *        with the analytic convolution recurrence, and add it to the force.
 *
 * Fluid counterpart of the elastic helper: M is a vector M_i, not a tensor, because
 * the acoustic "stress" is the scalar potential flux. Integrates
 * dM_i/dt = -beta_i M_i + M_cur (CPML.pdf 3.20/3.22) exactly for a source linear over
 * the step. The current RHS is a per-element temporary, so one persistent buffer
 * suffices: read the previous step's RHS, then overwrite it with this step's.
 *
 * The force picks up the JUST-UPDATED M, matching the Newmark convention.
 *
 * @param ispec_abs absorbing-element index (0..nspec_abs-1), NOT the global element id
 * @param q         GLL point within the element
 * @param M_cur     this step's RHS, flat per-element block [a*NGLLEM + q]; physically
 *                  -grad_a(chi) * Rtrans_a, the stretched potential gradient
 * @param rhs       persistent previous-step RHS, shape(nspec_abs,NDIM,N); read then
 *                  overwritten with M_cur
 * @param Me        the memory vector M itself, same shape as rhs; updated in place
 * @param coef      convolution coefficients, shape(nspec_abs,3,NDIM,N);
 *                  coef(ispec_abs,0/1/2,i,q) are c0/c1/c2 for decay rate beta_i
 * @param temp      per-q force accumulator; sum_i M_i is added in place
 */
void update_pml_M_and_force(
    int ispec_abs,int q,
    const Real* __restrict M_cur,
    View<Real,3> rhs,
    View<Real,3> Me,
    View<const Real,4> coef,
    Real &temp
)
{
    for(int i = 0; i < NDIM; i ++) {
        Real g_cur = M_cur[i*NGLLEM + q];
        Real g_prev = rhs(ispec_abs,i,q);
        Me(ispec_abs,i,q) = coef(ispec_abs,0,i,q) * Me(ispec_abs,i,q) +
                            coef(ispec_abs,1,i,q) * g_prev +
                            coef(ispec_abs,2,i,q) * g_cur;
        rhs(ispec_abs,i,q) = g_cur;
    }
    temp += Me(ispec_abs,0,q) + Me(ispec_abs,1,q) + Me(ispec_abs,2,q);
}

/**
 * @brief RK path: evaluate dM/dt for this fluid element and add the current M to
 *        the force.
 *
 * The LDDRK integrator advances Me itself (it is a block of the rk state vector y),
 * so this only evaluates dM_i/dt = -beta_i M_i + M_cur (CPML.pdf 3.20/3.22) into the
 * matching block of y_rhs. It ASSIGNS rather than accumulates, which is why
 * rk_update() does not have to zero the PML slots.
 *
 * The force picks up the CURRENT (stage) M -- the whole right hand side must be
 * evaluated at one consistent stage state.
 *
 * @param ispec_abs absorbing-element index (0..nspec_abs-1), NOT the global element id
 * @param q         GLL point within the element
 * @param M_cur     this step's RHS, flat per-element block [a*NGLLEM + q]; physically
 *                  -grad_a(chi) * Rtrans_a, the stretched potential gradient
 * @param rhs       dM/dt slot of the rk state vector, shape(nspec_abs,NDIM,N);
 *                  assigned, never accumulated. Same array as the Newmark
 *                  previous-RHS buffer, but a completely different meaning
 * @param Me        the memory vector M, a view into the rk state vector y; read only
 * @param coef      decay rates, shape(nspec_abs,1,NDIM,N) on this path -- slot 0 holds
 *                  beta_i directly, NOT the (c0,c1,c2) triple Newmark stores
 * @param temp      per-q force accumulator; sum_i M_i is added in place
 */
void update_M_rhs_and_force(
    int ispec_abs,int q,
    const Real* __restrict M_cur,
    View<Real,3> rhs,
    View<Real,3> Me,
    View<const Real,4> coef,
    Real &temp
)
{
    for(int i = 0; i < NDIM; i ++) {
        rhs(ispec_abs,i,q) = -coef(ispec_abs,0,i,q) * Me(ispec_abs,i,q) +
                             M_cur[i*NGLLEM + q];
    }
    temp += Me(ispec_abs,0,q) + Me(ispec_abs,1,q) + Me(ispec_abs,2,q);
}

} // namespace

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
 * @param Rsum instaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLLEM)
 * @param jacodet jacobian determinant at quadrature points, shape(nelmnts,NGLLEM), indexed by the mesh element ielem
 * @param jacomat inverse jacobian matrix, shape(nelmnts,NDIM,NDIM,NGLLEM), indexed by ielem
 * @param conn connectivity of the mesh, shape(nspec,NGLLEM)
 * @param displ fluid displacement, shape(nspec,NDIM,NGLLEM)
 * @param pml_M M memory variable, shape(nspec_pml,NDIM,NGLLEM) -- see the note above
 * @param pml_M_rhs same shape as pml_M; the persistent previous-step RHS under
 *                  Newmark, the dM/dt slot of y_rhs under rk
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

    // get pointers
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();
    alignas(32) Real u[NDIM][NGLLEM];
    alignas(32) Real sh_force[NDIM][NGLLEM];
    alignas(32) Real grad[NDIM][NGLLEM];
    alignas(32) Real temp[NDIM][NGLLEM];
    alignas(32) Real temp_f[NGLLEM];
    alignas(32) Real wj[NGLLEM];
    // current-step RHS scratch (per element); pml_M_rhs is now the single persistent
    // buffer, so the current RHS lives here instead of in a second global array.
    alignas(32) Real M_local[NDIM*NGLLEM];
#ifdef WSEM_USE_CURVSYS
    alignas(32) Real BTc[NDIM][NDIM][NGLLEM];  // BTc[ic][b][q] = wj*jacomat(ic,b)
#endif

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ispec_pml = ispec - offset_pml;
        const int ielem = ispec + offset;

        // update pml_chi_grad
        for(int i = 0; i < NDIM; i ++) {
            for(int q = 0; q < NGLLEM; ++q) {
                u[i][q] = displ(ispec,i,q);
            }
        }

        // q-contiguous per-element blocks + the integration weight wj = jacodet*wgll3D.
        // wj depends on neither ic, a nor b, so hoist it here (the shared epilogue
        // below reuses it too).
        const Real* __restrict Jd = &jacodet(ielem, 0);
        Real* __restrict M = M_local;   // [a*NGLLEM + q]
        for(int q = 0; q < NGLLEM; ++q) wj[q] = Jd[q] * wgll3D[q];

        // now heavest part
#ifndef WSEM_USE_CURVSYS
        // set grad to 0 for next step
        for(int i = 0; i < NDIM; i ++) {
            for(int q = 0; q < NGLLEM; ++q) {
                grad[i][q] = Real(0);
            }
        }
        
        // loop over 3 comps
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

        // current RHS -> M_local
        for(int a = 0; a < NDIM; a ++) {
            Real* __restrict m = M + a*NGLLEM;
            for(int q = 0; q < NGLLEM; ++q) {
                m[q] = -grad[a][q] * Rtrans(ispec_pml,a,q);
            }
        }

        // add to temp_f
        for(int q = 0; q < NGLLEM; ++q) {
            temp_f[q] = grad[0][q] * Rsum(ispec_pml,0,q) +
                        grad[1][q] * Rsum(ispec_pml,1,q) +
                        grad[2][q] * Rsum(ispec_pml,2,q);
            temp_f[q] = - temp_f[q];
        }
#else
        // BTc[ic][b][q] = wj * jacomat(ielem,ic,b,q); depends on (ic,b) — not a —
        // so build it once per element instead of 3x inside the a loop.
        const Real* __restrict Jm = &jacomat(ielem, 0, 0, 0);
        for(int ic = 0; ic < NDIM; ++ic)
        for(int b = 0; b < NDIM; ++b) {
            const Real* __restrict jb = Jm + (ic*NDIM+b)*NGLLEM;
            Real* __restrict bt = BTc[ic][b];
            for(int q = 0; q < NGLLEM; ++q) bt[q] = wj[q] * jb[q];
        }

        // zero accumulators
        for(int l = 0; l < NDIM; ++l) {
            Real* __restrict g = grad[l];
            for(int q = 0; q < NGLLEM; ++q) g[q] = Real(0);
        }
        for(int q = 0; q < NGLLEM; ++q) temp_f[q] = Real(0);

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

        // grad already holds M_rhs; the /(jacodet*wgll3D) happens in the shared epilogue
        for(int a = 0; a < NDIM; a ++) {
            const Real* __restrict g = grad[a];
            Real* __restrict m = M + a*NGLLEM;
            for(int q = 0; q < NGLLEM; ++q) m[q] = g[q];
        }

#endif

        // apply 1/(jacodet*wgll3D) to M_rhs: one reciprocal per point + vectorised
        // multiplies, instead of NDIM divisions per point.

        // scatter to force
        for(int q = 0; q < NGLLEM; ++q) {
            int inode = conn(ispec,q);

            // update pml M and force
            Real f0 = temp_f[q];
            if(!is_rk) {
                update_pml_M_and_force(
                    ispec_pml,q,
                    M_local,
                    pml_M_rhs,
                    pml_M,
                    pml_time_coef,
                    f0
                );
            }
            else {
                update_M_rhs_and_force(
                    ispec_pml,q,
                    M_local,
                    pml_M_rhs,
                    pml_M,
                    pml_time_coef,
                    f0
                );
            }

            force(inode) += f0;
        }
    }


}


/**
 * @brief fluid displacement and internal force inside the PML in one call: the same
 *        result as compute_pml_displ_ac followed by compute_pml_internal_force_from_displ_ac (displ,
 *        pml_chi_grad and pml_N / pml_N_rhs are still written). On the GPU this is one
 *        merged kernel; on the host the two routines run one after the other.
 *
 * Arguments as in compute_pml_displ_ac and compute_pml_internal_force_from_displ_ac.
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
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode)
{
    if(nspec_used <= 0) return;

    if(gpu_mode) {
        compute_pml_internal_force_ac_gpu(
            chi, xrho, jacodet, jacomat, conn, elem_look_up_wd, conn_wd, chi_wd,
            pml_time_coef, Rsum, Rtrans,
            displ, pml_chi_grad, pml_N, pml_N_rhs, pml_M, pml_M_rhs, force,
            ispec_start, nspec_used, offset, offset_pml, is_rk
        );
        return;
    }

    compute_pml_displ_ac(
        chi, xrho, jacomat, conn, elem_look_up_wd, conn_wd, chi_wd,
        pml_time_coef, Rsum, Rtrans, displ, pml_chi_grad, pml_N, pml_N_rhs,
        ispec_start, nspec_used, offset, offset_pml, is_rk, false
    );
    compute_pml_internal_force_from_displ_ac(
        pml_time_coef, Rsum, Rtrans, jacodet, jacomat, conn, displ, pml_M, pml_M_rhs, force,
        ispec_start, nspec_used, offset, offset_pml, is_rk, false
    );
}

} // namespace kernels
} // namespace WaveSem3D