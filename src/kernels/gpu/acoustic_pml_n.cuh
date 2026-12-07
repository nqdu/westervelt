#ifndef _WSEM_KERNELS_GPU_ACOUSTIC_PML_N_CUH
#define _WSEM_KERNELS_GPU_ACOUSTIC_PML_N_CUH

// Displacement-side acoustic PML helpers (memory vector N, stretched u).
// Shared by the separate kernel and the merged one, so there is one copy.

#include "share/quadrature/libgll.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D
{
namespace kernels
{
namespace pml_ac
{

using constants::NDIM;
using gpu::NGLL3PAD;

/**
 * @brief update PML N. dN_i /dt = -beta_i N_i + grad_i, or d N_{li} / dt = -b_l N_{li} + grad_{i} for curvilinear system.
 * @param ie current element index
 * @param q current quadrature point index
 * @param grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLL3PAD)
 * @param grad_prev previous gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLL3PAD)
 * @param coef convolution coefficients for PML, shape(nspec_pml,3,NDIM,NGLL3PAD)
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD)
 */
__device__ __forceinline__ void
update_pml_N(
    int ie, int q,
    const Real *__restrict__ grad,
    View<Real,3> grad_prev,
    View<const Real,4> coef,
    View<Real,3> N
)
{
#ifndef WSEM_USE_CURVSYS
    for(int i=0;i<NDIM;++i) {
        N(ie,i,q) = coef(ie,0,i,q) * N(ie,i,q) +
                    coef(ie,1,i,q) * grad_prev(ie,i,q) +
                    coef(ie,2,i,q) * grad[i];
        grad_prev(ie,i,q) = grad[i];
    }
#else 
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N(ie,idx,q) = coef(ie,0,l,q) * N(ie,idx,q) +
                    coef(ie,1,l,q) * grad_prev(ie,i,q) +
                    coef(ie,2,l,q) * grad[i];
    }}
    for(int i = 0; i < NDIM; i ++) {
        grad_prev(ie,i,q) = grad[i];
    }
#endif
}

/**
 * @brief compute displacement in PML. u_i = 1/rho (Rsum_i grad_i + Rtrans_i N_i) for cartesian system, or u_{i} = 1/rho (Rsum_{ij} grad_j + \sum_l Rtrans_{lij} N_{lj}) for curvilinear system.
 * 
 * @param ie current element index
 * @param q current quadrature point index
 * @param xrho current density at the quadrature point, shape(nspec_pml,NGLL3PAD)
 * @param grad gradient of the field at the current quadrature point, shape(nspec_pml,NDIM,NGLL3PAD)
 * @param Rsum instaneous transform matrix, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD) 
 * @param Rtrans convolution transform matrix, shape(nspec_pml,NDIM/NDIM^3,NGLL3PAD)
 * @param N N variable for PML, shape(nspec_pml,NDIM/NDIM^2,NGLL3PAD)
 * @param ux/y/z displacement in PML, output
 */
// RK counterpart of update_pml_N: the integrator advances N itself, so only
// evaluate dN_i/dt = -beta_i N_i + grad_i (CPML.pdf 3.20/3.22).
__device__ __forceinline__ void
compute_N_rhs(
    int ie, int q,
    const Real *__restrict__ grad,
    View<const Real,4> coef,
    View<const Real,3> N,
    View<Real,3> N_rhs
)
{
#ifndef WSEM_USE_CURVSYS
    for(int i = 0; i < NDIM; ++i) {
        N_rhs(ie,i,q) = -coef(ie,0,i,q) * N(ie,i,q) + grad[i];
    }
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N_rhs(ie,idx,q) = -coef(ie,0,l,q) * N(ie,idx,q) + grad[i];
    }}
#endif
}

/** @brief evaluate the PML displacement u_i = (Rsum_i grad_i + Rtrans_i N_i) / rho, device version of compute_N_rhs's companion */
__device__ __forceinline__ void
compute_pml_displ(
    int ie,int q,
    const Real rhoinv,
    const Real* __restrict__ grad,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,3> N,
    Real &ux, Real &uy, Real &uz
)
{
#ifndef WSEM_USE_CURVSYS
    ux = Rsum(ie,0,q) * grad[0] + Rtrans(ie,0,q) * N(ie,0,q);
    uy = Rsum(ie,1,q) * grad[1] + Rtrans(ie,1,q) * N(ie,1,q);
    uz = Rsum(ie,2,q) * grad[2] + Rtrans(ie,2,q) * N(ie,2,q);
#else
    ux = 0; uy = 0; uz = 0;
    for(int j = 0; j < NDIM; j ++) {
        ux += Rsum(ie,0*NDIM+j,q) * grad[j];
        uy += Rsum(ie,1*NDIM+j,q) * grad[j];
        uz += Rsum(ie,2*NDIM+j,q) * grad[j];
    }
    // NOTE: the DEVICE Rtrans is padded to NGLL3PAD on its last axis (see
    // gpu_init.cpp), so this reinterpret must stride by NGLL3PAD, not NGLLEM,
    // or every (l,i,j)>0 slice reads the wrong element. (The CPU array is
    // unpadded, so the host version of this kernel correctly uses NGLLEM.)
    auto Rt = ViewFixed<const Real,NDIM,NDIM,NDIM,NGLL3PAD>(&Rtrans(ie,0,0));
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

} // namespace pml_ac
} // namespace kernels
} // namespace WaveSem3D

#endif
