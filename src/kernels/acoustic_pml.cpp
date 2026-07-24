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
    View<const Real,2> xrho,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_chi_grad_prev,
    View<Real,3> pml_mem_N,
    View<Real,3> pml_mem_M,
    View<Real,3> pml_M_rhs,
    View<Real,3> pml_M_rhs_prev,
    View<Real,1>       force,
    int ispec_start, int nspec_used, 
    int offset, int offset_pml)
#ifndef USE_GPU
{}
#else
;
#endif

namespace {

/**
 * @brief update PML N. dN_i /dt = -beta_i N_i + grad_i, or d N_{li} / dt = -b_l N_{li} + grad_{i} for curvilinear system.
 * @param ie current element index
 * @param q current quadrature point index
 * @param grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)
 * @param grad_prev previous gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)
 * @param coef convolution coefficients for PML, shape(nspec_pml,3,NDIM,NGLLEM)
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 */
void update_pml_N(
    int ie,int q,
    View<Real,3> grad,
    View<Real,3> grad_prev,
    View<const Real,4> coef,
    View<Real,3> N
)
{
#ifndef USE_CURVSYS
    for(int i=0;i<NDIM;++i) {
        N(ie,i,q) = coef(ie,0,i,q) * N(ie,i,q) +
                    coef(ie,1,i,q) * grad_prev(ie,i,q) +
                    coef(ie,2,i,q) * grad(ie,i,q);
        grad_prev(ie,i,q) = grad(ie,i,q);
    }
#else 
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N(ie,idx,q) = coef(ie,0,l,q) * N(ie,idx,q) +
                    coef(ie,1,l,q) * grad_prev(ie,i,q) +
                    coef(ie,2,l,q) * grad(ie,i,q);
    }}
    for(int i = 0; i < NDIM; i ++) {
        grad_prev(ie,i,q) = grad(ie,i,q);
    }
#endif
}

/**
 * @brief compute displacement in PML. u_i = 1/rho (Rsum_i grad_i + Rtrans_i N_i) for cartesian system, or u_{i} = 1/rho (Rsum_{ij} grad_j + \sum_l Rtrans_{lij} N_{lj}) for curvilinear system.
 * 
 * @param ie current element index
 * @param q current quadrature point index
 * @param xrho current density at the quadrature point, shape(nspec_pml,NGLLEM)
 * @param grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLLEM)
 * @param Rsum instaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLLEM) 
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLLEM)
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param ux/y/z displacement in PML, output
 */
void compute_pml_displ(
    int ie,int q,
    const Real rhoinv,
    View<const Real,3> grad,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,3> N,
    Real &ux, Real &uy, Real &uz
)
{
#ifndef USE_CURVSYS
    ux = Rsum(ie,0,q) * grad(ie,0,q) + Rtrans(ie,0,q) * N(ie,0,q);
    uy = Rsum(ie,1,q) * grad(ie,1,q) + Rtrans(ie,1,q) * N(ie,1,q);
    uz = Rsum(ie,2,q) * grad(ie,2,q) + Rtrans(ie,2,q) * N(ie,2,q);
#else
    ux = 0; uy = 0; uz = 0;
    for(int j = 0; j < NDIM; j ++) {
        ux += Rsum(ie,0*NDIM+j,q) * grad(ie,j,q);
        uy += Rsum(ie,1*NDIM+j,q) * grad(ie,j,q);
        uz += Rsum(ie,2*NDIM+j,q) * grad(ie,j,q);
    }
    auto Rt = ViewFixed<const Real,NDIM,NDIM,NDIM,NGLLEM>(&Rtrans(ie,0,0));
    for(int l = 0; l < NDIM; l ++) {
        for(int j = 0; j < NDIM; j ++) {
            ux += Rt(l,0,j,q) * N(ie,l*NDIM+j,q);
            uy += Rt(l,1,j,q) * N(ie,l*NDIM+j,q);
            uz += Rt(l,2,j,q) * N(ie,l*NDIM+j,q);
        }
    }
#endif

    // multiply by 1/rho
    ux *= rhoinv;
    uy *= rhoinv;
    uz *= rhoinv;
}

void update_pml_M_and_force(
    int ispec_abs,int ie_glob,int q, 
    View<Real,3> rhs,
    View<Real,3> rhs_prev,
    View<Real,3> Me,
    View<const Real,4> coef,
    View<const Real,2> jacodet,
    const Real* __restrict wgll_elem,
    Real &temp
)
{
    Real fac = jacodet(ie_glob, q) * wgll_elem[q];
    for(int i = 0; i < NDIM; i ++) {
        Real g_cur = rhs(ispec_abs,i,q);
        Real g_prev = rhs_prev(ispec_abs,i,q);
        Me(ispec_abs,i,q) = coef(ispec_abs,0,i,q) * Me(ispec_abs,i,q) +
                            coef(ispec_abs,1,i,q) * g_prev +
                            coef(ispec_abs,2,i,q) * g_cur;
        rhs_prev(ispec_abs,i,q) = g_cur;
    }
    temp += fac * (Me(ispec_abs,0,q) + Me(ispec_abs,1,q) + Me(ispec_abs,2,q));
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
 * @param pml_M_rhs M variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLLEM)
 * @param pml_M_rhs_prev previous M variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLEM)
 * @param force output force, shape(nspec)
 * @param ispec_start starting element index
 * @param nspec_used number of elements to compute
 * @param offset offset for the element index in the global mesh
 * @param offset_pml offset for the element index in the PML region
 */
void compute_pml_force_ac(
    View<const Real,2> xrho,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_chi_grad_prev,
    View<Real,3> pml_mem_N,
    View<Real,3> pml_mem_M,
    View<Real,3> pml_M_rhs,
    View<Real,3> pml_M_rhs_prev,
    View<Real,1>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,bool gpu_mode)
{
    if(gpu_mode) {
        compute_pml_force_ac_gpu(
            xrho, pml_time_coef, Rsum, Rtrans, jacodet, jacomat,
            conn, pml_chi_grad, pml_chi_grad_prev, pml_mem_N, pml_mem_M,
            pml_M_rhs, pml_M_rhs_prev, force,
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
    alignas(32) Real wj[NGLLEM], inv_wj[NGLLEM];
#ifdef USE_CURVSYS
    alignas(32) Real BTc[NDIM][NDIM][NGLLEM];  // BTc[ic][b][q] = wj*jacomat(ic,b)
#endif

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ispec_pml = ispec - offset_pml;
        const int ielem = ispec + offset;

        // update pml_chi_grad
        for(int q = 0; q < NGLLEM; ++q) {

            // update N variable
            update_pml_N(
                ispec_pml,q,
                pml_chi_grad,
                pml_chi_grad_prev,
                pml_time_coef,
                pml_mem_N
            );

            // compute displacement in PML
            compute_pml_displ(
                ispec_pml,q,
                1. / xrho(ispec,q),
                pml_chi_grad,
                Rsum,
                Rtrans,
                pml_mem_N,
                u[0][q], u[1][q], u[2][q]
            );
        }

        // q-contiguous per-element blocks + the integration weight wj = jacodet*wgll3D.
        // wj depends on neither ic, a nor b, so hoist it here (the shared epilogue
        // below reuses it too).
        const Real* __restrict Jd = &jacodet(ielem, 0);
        Real* __restrict M = &pml_M_rhs(ispec_pml, 0, 0);   // [a*NGLLEM + q]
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
                    Real BT = jacomat(ispec_pml,ic,a,q) * jacodet(ielem,q) * wgll3D[q];
                    sh_force[a][q] = u[a][q] * BT;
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

        // add to pml_M_rhs
        for(int a = 0; a < NDIM; a ++) {
            for(int q = 0; q < NGLLEM; ++q) {
                pml_M_rhs(ispec_pml,a,q) = -grad[a][q] * Rtrans(ispec_pml,a,q);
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
        for(int q = 0; q < NGLLEM; ++q) inv_wj[q] = Real(1) / wj[q];
        for(int a = 0; a < NDIM; a ++) {
            Real* __restrict m = M + a*NGLLEM;
            for(int q = 0; q < NGLLEM; ++q) m[q] *= inv_wj[q];
        }

        // scatter to force
        for(int q = 0; q < NGLLEM; ++q) {
            int inode = conn(ispec,q);

            // update pml M and force
            Real f0 = temp_f[q];
            update_pml_M_and_force(
                ispec_pml,ielem,q,
                pml_M_rhs,
                pml_M_rhs_prev,
                pml_mem_M,
                pml_time_coef,
                jacodet,
                wgll3D,
                f0
            );

            force(inode) += f0;
        }
    }


}

} // namespace kernels
} // namespace WaveSem3D