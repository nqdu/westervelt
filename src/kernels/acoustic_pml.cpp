#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
constexpr int NGLL2 = NGLL * NGLL;

void compute_pml_force_ac_gpu(
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,3> displ,
    View<Real,3> pml_mem_M,
    View<Real,3> pml_M_rhs,
    View<Real,1>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml)
#ifndef USE_GPU
{}
#else
;
#endif

namespace {

// The current RHS (M_cur) is a per-element temporary; rhs is the single persistent
// buffer holding the previous step's RHS (read g_prev, then overwrite with g_cur).
// M_cur is the flat per-element block [a*NGLLEM + q].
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

} // namespace

/**
 * @brief compute PML force for acoustic wave equation
 * 
 * @param xrho density at quadrature points, shape(nspec,NGLLEM)
 * @param pml_time_coef convolution coefficients for PML, shape(nspec_pml,3,NDIM,NGLLEM)
 * @param Rsum instaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLLEM) 
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLLEM)
 * @param jacodet jacobian determinant at quadrature points, shape(nspec,NGLLEM)
 * @param pml_BT transpose of the basis function matrix, shape(nspec_pml,NDIM,NGLLEM,NGLLEM)
 * @param conn connectivity of the mesh, shape(nspec,NDIM+1)
 * @param pml_chi_grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)  
 * @param pml_chi_grad_prev previous gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)
 * @param pml_mem_N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param pml_mem_M M variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param pml_M_rhs persistent previous-step RHS for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param force output force, shape(nspec)
 * @param ispec_start starting element index
 * @param nspec_used number of elements to compute
 * @param offset offset for the element index in the global mesh
 * @param offset_pml offset for the element index in the PML region
 */
void compute_pml_force_ac(
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,3> displ,
    View<Real,3> pml_mem_M,
    View<Real,3> pml_M_rhs,
    View<Real,1>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,bool gpu_mode)
{
    if(gpu_mode) {
        compute_pml_force_ac_gpu(
            pml_time_coef, Rsum, Rtrans, jacodet, jacomat,
            conn, displ, pml_mem_M,
            pml_M_rhs, force,
            ispec_start, nspec_used, offset, offset_pml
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
#ifdef USE_CURVSYS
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
#ifndef USE_CURVSYS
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
                    sh_force[a][q] = u[a][q] * jacomat(ispec_pml,ic,a,q) * wj[q];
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
        // BTc[ic][b][q] = wj * jacomat(ispec_pml,ic,b,q); depends on (ic,b) — not a —
        // so build it once per element instead of 3x inside the a loop.
        const Real* __restrict Jm = &jacomat(ispec_pml, 0, 0, 0);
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
            update_pml_M_and_force(
                ispec_pml,q,
                M_local,
                pml_M_rhs,
                pml_mem_M,
                pml_time_coef,
                f0
            );

            force(inode) += f0;
        }
    }


}

} // namespace kernels
} // namespace WaveSem3D