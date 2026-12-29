#ifndef _WSEM_KERNELS_GPU_ELASTIC_PML_N_CUH
#define _WSEM_KERNELS_GPU_ELASTIC_PML_N_CUH

// Strain-side elastic PML helpers (memory tensor N, coordinate stretch of du/dx).
// Shared by the separate kernel and the merged one, so there is one copy.

#include "share/quadrature/libgll.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D
{
namespace kernels
{
namespace pml_el
{

using constants::NDIM;
using gpu::NGLL3PAD;
constexpr int all_directions = (1 << NDIM) - 1;

// Device counterpart of the shifted Newmark update in elastic_pml.cpp.
__device__ __forceinline__ Real advance_pml_memory(Real &history, Real g, Real c0, Real c1, Real c2)
{
    const Real current = history + c2 * g;
    history = c0 * current + c1 * g;
    return current;
}

// RK computes dN/dt from the unmodified stage memory.
__device__ __forceinline__ void compute_N_rhs(
    int ie, int q,
    const Real grad[NDIM][NDIM],
    View<const Real,4> coef0,
    View<const Real,4> N,
    View<Real,4> N_rhs
)
{
    const auto coef = ViewFixed<const Real,NDIM,NGLL3PAD>(&coef0(ie,0,0,0));

#ifndef WSEM_USE_CURVSYS
    // dN{ij} = -beta_j N{ij} + u_{i,j}
    // beta_j = coef(ie,0,j,q)
    // N/N_rhs are shape(nspec_abs,NDIM,NDIM,N) here: the slab views must carry that
    // middle extent, not the curvilinear NDIM*NDIM one, or row i lands on element
    // ie + i's slab instead of its own
    auto Nview = ViewFixed<const Real,NDIM,NDIM,NGLL3PAD>(&N(ie,0,0,0));
    auto N_rhs_view = ViewFixed<Real,NDIM,NDIM,NGLL3PAD>(&N_rhs(ie,0,0,0));
    for(int i=0;i<NDIM;++i) {
    for(int j=0;j<NDIM;++j) {
        N_rhs_view(i,j,q) = -coef(j,q) * Nview(i,j,q) + grad[i][j];
    }}
#else
    // dN(l,i,j.:) = -beta(l,i,j) * N(l,i,j) + u_{i,j}
    auto Nview = ViewFixed<const Real,NDIM,NDIM*NDIM,NGLL3PAD>(&N(ie,0,0,0));
    auto N_rhs_view = ViewFixed<Real,NDIM,NDIM*NDIM,NGLL3PAD>(&N_rhs(ie,0,0,0));
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        for(int j = 0; j < NDIM; j ++) {
            int idx = i*NDIM + j;
            N_rhs_view(l,idx,q) = -coef(l,q) * Nview(l,idx,q) + grad[i][j];
        }
    }}
#endif
}

// Consume N for the stretch as soon as it is recovered from the Newmark
// history. The RK branch reads the physical stage N and leaves it unchanged.
__device__ __forceinline__ void compute_pml_grad_dev(
    int ie, int q, View<Real,4> N, View<const Real,4> coef, bool is_rk,
    const Real* __restrict Rs, const Real* __restrict Rt,
    Real grad[NDIM][NDIM], int mask = all_directions)
{
    // RK has only the beta plane. Only Newmark accesses the three coefficient planes.
    const Real *c = &coef(ie,0,0,0);
#ifndef WSEM_USE_CURVSYS
    auto mem = ViewFixed<Real,NDIM,NDIM,NGLL3PAD>(&N(ie,0,0,0));
    for(int i = 0; i < NDIM; ++i) {
    for(int j = 0; j < NDIM; ++j) {
        const Real g = grad[i][j];
        if(!(mask & (1 << j))) {
            grad[i][j] = g * Rs[j*NGLL3PAD+q];
            continue;
        }
        Real &state = mem(i,j,q);
        const Real n = is_rk ? state : advance_pml_memory(
            state, g, c[j*NGLL3PAD+q], c[(NDIM+j)*NGLL3PAD+q], c[(2*NDIM+j)*NGLL3PAD+q]);
        grad[i][j] = g * Rs[j*NGLL3PAD+q] + n * Rt[j*NGLL3PAD+q];
    }}
#else
    auto mem = ViewFixed<Real,NDIM,NDIM*NDIM,NGLL3PAD>(&N(ie,0,0,0));
    Real G[NDIM][NDIM];
    for(int i = 0; i < NDIM; ++i)
    for(int j = 0; j < NDIM; ++j) G[i][j] = grad[i][j];

    // All three output rows use the same N(l,j,p). Keep the original
    // accumulation order for each row and advance each history just once.
    for(int j = 0; j < NDIM; ++j)
    for(int i = 0; i < NDIM; ++i) grad[i][j] = Real(0);
    #pragma unroll
    for(int l = 0; l < NDIM; ++l) {
        for(int j = 0; j < NDIM; ++j) {
            for(int i = 0; i < NDIM; ++i)
                grad[i][j] += Rs[(i*NDIM+l)*NGLL3PAD+q] * G[j][l];
            // The instantaneous stretch is required even for an inactive mechanism.
            if(!(mask & (1 << l))) continue;
            for(int p = 0; p < NDIM; ++p) {
                Real &state = mem(l,j*NDIM+p,q);
                const Real n = is_rk ? state : advance_pml_memory(
                    state, G[j][p], c[l*NGLL3PAD+q], c[(NDIM+l)*NGLL3PAD+q], c[(2*NDIM+l)*NGLL3PAD+q]);
                for(int i = 0; i < NDIM; ++i)
                    grad[i][j] += Rt[((l*NDIM+i)*NDIM+p)*NGLL3PAD+q] * n;
            }
        }
    }
#endif
}

} // namespace pml_el
} // namespace kernels
} // namespace WaveSem3D

#endif
