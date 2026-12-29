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

constexpr int all_directions = (1 << NDIM) - 1;

// Recover the physical value for this step, then store the shifted history.
__device__ __forceinline__ Real advance_pml_memory(Real &history, Real g, Real c0, Real c1, Real c2)
{
    const Real current = history + c2 * g;
    history = c0 * current + c1 * g;
    return current;
}

// RK advances N itself. Only evaluate the derivative of the physical stage state.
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

// Apply the instantaneous stretch in every direction. Each active N is
// consumed immediately, before the next step needs its shifted history.
__device__ __forceinline__ void compute_pml_displ(
    int ie, int q, Real rhoinv, const Real* __restrict__ grad,
    View<const Real,3> Rsum, View<const Real,3> Rtrans,
    View<const Real,4> coef, View<Real,3> N, bool is_rk,
    Real &ux, Real &uy, Real &uz, int mask = all_directions)
{
    // RK has only the beta plane. Only Newmark reads the three coefficient planes.
    const Real *c = &coef(ie,0,0,0);
#ifndef WSEM_USE_CURVSYS
    Real u[NDIM];
    #pragma unroll
    for(int i = 0; i < NDIM; ++i) {
        u[i] = Rsum(ie,i,q) * grad[i];
        if(!(mask & (1 << i))) continue;
        Real &state = N(ie,i,q);
        const Real n = is_rk ? state : advance_pml_memory(
            state, grad[i], c[i*NGLL3PAD+q], c[(NDIM+i)*NGLL3PAD+q], c[(2*NDIM+i)*NGLL3PAD+q]);
        u[i] += Rtrans(ie,i,q) * n;
    }
    ux = u[0]; uy = u[1]; uz = u[2];
#else
    ux = 0; uy = 0; uz = 0;
    for(int j = 0; j < NDIM; ++j) {
        ux += Rsum(ie,0*NDIM+j,q) * grad[j];
        uy += Rsum(ie,1*NDIM+j,q) * grad[j];
        uz += Rsum(ie,2*NDIM+j,q) * grad[j];
    }
    const auto Rt = ViewFixed<const Real,NDIM,NDIM,NDIM,NGLL3PAD>(&Rtrans(ie,0,0));
    const auto mem = ViewFixed<Real,NDIM,NDIM,NGLL3PAD>(&N(ie,0,0));
    #pragma unroll
    for(int l = 0; l < NDIM; ++l) {
        if(!(mask & (1 << l))) continue;
        for(int j = 0; j < NDIM; ++j) {
            Real &state = mem(l,j,q);
            const Real n = is_rk ? state : advance_pml_memory(
                state, grad[j], c[l*NGLL3PAD+q], c[(NDIM+l)*NGLL3PAD+q], c[(2*NDIM+l)*NGLL3PAD+q]);
            ux += Rt(l,0,j,q) * n;
            uy += Rt(l,1,j,q) * n;
            uz += Rt(l,2,j,q) * n;
        }
    }
#endif

    ux *= rhoinv;
    uy *= rhoinv;
    uz *= rhoinv;
}

} // namespace pml_ac
} // namespace kernels
} // namespace WaveSem3D

#endif
