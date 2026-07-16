#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"
#include "share/gpu/gpu.hpp"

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
    View<const Real,4> pml_BT,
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
    View<const Real,2> xrho,
    View<const Real,3> grad,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,3> N,
    Real &ux, Real &uy, Real &uz
)
{
    Real rhoinv = Real(1) / xrho(ie,q); 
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
    auto Rt = ViewFixed<Real,NDIM,NDIM,NDIM,NGLLEM>(&Rtrans(ie,0,0,0));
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

} // namespace


void compute_pml_force_ac(
    View<const Real,2> xrho,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> pml_BT,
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
{
    if(gpu::GPU_MODE) {
        compute_pml_force_ac_gpu(
            xrho, pml_time_coef, Rsum, Rtrans, jacodet, pml_BT,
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
    const Real* hpT = libgll::hprimeT.data();
    const Real* wgll3D = libgll::wgll_elem.data();
    alignas(32) Real u[NDIM][NGLLEM];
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
                xrho,
                pml_chi_grad,
                Rsum,
                Rtrans,
                pml_mem_N,
                u[0][q], u[1][q], u[2][q]
            );
        }
    }

}

} // namespace kernels
} // namespace WaveSem3D