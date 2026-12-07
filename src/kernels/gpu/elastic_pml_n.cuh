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

/**
 * @brief update pml memory variable N using grad and grad_prev, then save grad
 *        to grad_prev for next time step. Touches only index (ie, *, *, q),
 *        so each GPU thread can call this independently for its own q.
 */
__device__ __forceinline__ void update_pml_N_dev(
    int ie, int q,
    View<Real,4> grad_prev,
    const Real grad[NDIM][NDIM],
    View<const Real,4> coef0,
    View<Real,4> N
)
{
    const auto coef = ViewFixed<const Real,3,NDIM,NGLL3PAD>(&coef0(ie,0,0,0));
    auto gview = ViewFixed<Real,NDIM,NDIM,NGLL3PAD>(&grad_prev(ie,0,0,0));

#ifndef WSEM_USE_CURVSYS
    auto Nview = ViewFixed<Real,NDIM,NDIM,NGLL3PAD>(&N(ie,0,0,0));
    for(int i=0;i<NDIM;++i) {
    for(int j=0;j<NDIM;++j) {
        Nview(i,j,q) = coef(0,j,q) * Nview(i,j,q) +
                      coef(1,j,q) * gview(i,j,q) +
                      coef(2,j,q) * grad[i][j];
        gview(i,j,q) = grad[i][j];
    }}
#else
    auto Nview = ViewFixed<Real,NDIM,NDIM*NDIM,NGLL3PAD>(&N(ie,0,0,0));
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        int idx = i*NDIM + j;
        Nview(l,idx,q) =  coef(0,l,q) * Nview(l,idx,q) +
                         coef(1,l,q) * gview(i,j,q) +
                         coef(2,l,q) * grad[i][j];
    }}}
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        gview(i,j,q) = grad[i][j];
    }}
#endif
}

/**
 * @brief RK counterpart of update_pml_N_dev: only evaluate dN/dt = -beta*N + du/dx
 *
 * The RK integrator advances N itself, so the persistent previous-gradient
 * buffer is not touched on this path. Touches only index (ie, *, *, q), so each
 * GPU thread can call this independently for its own q.
 * @param ie element-local index in the PML region
 * @param q GLL point index
 * @param grad current displacement gradient du_i/dx_j, shape(NDIM,NDIM)
 * @param coef0 PML time coefficients, shape(nspec_abs,3,NDIM,NGLL3PAD)
 * @param N PML memory tensor, shape(nspec_abs,NDIM,NDIM(^2),NGLL3PAD)
 * @param N_rhs [out] right-hand side of the memory-tensor ODE, same shape as N
 */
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

/**
 * @brief apply the stretched-coordinate transform to the gradient: grad0 = Rsum*du/dx + Rtrans*N
 *
 * grad0 carries the current du/dx in and the stretched gradient out. The
 * instantaneous term must come from that in-register value, never from the
 * persistent pml_grad: pml_grad only holds the previous step's du/dx for the
 * Newmark recurrence and is not written at all on the RK path.
 * @param ie element-local index in the PML region
 * @param q GLL point index
 * @param Ne PML memory tensor, shape(nspec_abs,NDIM,NDIM(^2),NGLL3PAD)
 * @param Rs staged Rsum, row-major [comp][q] with NGLL3PAD stride
 * @param Rt staged Rtrans, row-major [comp][q] with NGLL3PAD stride
 * @param grad0 [in/out] current displacement gradient on entry, stretched gradient on exit
 */
__device__ __forceinline__ void compute_pml_grad_dev(
    int ie, int q,
    View<Real,4> Ne,
    const Real* __restrict Rs,   // staged sh_Rs: row-major [comp][q], NGLL3PAD stride
    const Real* __restrict Rt,   // staged sh_Rt: row-major [comp][q], NGLL3PAD stride
    Real grad0[NDIM][NDIM]
)
{
    // every output component reads the whole input tensor, so snapshot it before
    // the first write to grad0 clobbers an entry still needed further down
    Real G[NDIM][NDIM];
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        G[i][j] = grad0[i][j];
    }}

#ifndef WSEM_USE_CURVSYS
    grad0[0][0] = G[0][0] * Rs[0*NGLL3PAD+q] + Ne(ie,0,0,q) * Rt[0*NGLL3PAD+q];
    grad0[0][1] = G[0][1] * Rs[1*NGLL3PAD+q] + Ne(ie,0,1,q) * Rt[1*NGLL3PAD+q];
    grad0[0][2] = G[0][2] * Rs[2*NGLL3PAD+q] + Ne(ie,0,2,q) * Rt[2*NGLL3PAD+q];

    grad0[1][0] = G[1][0] * Rs[0*NGLL3PAD+q] + Ne(ie,1,0,q) * Rt[0*NGLL3PAD+q];
    grad0[1][1] = G[1][1] * Rs[1*NGLL3PAD+q] + Ne(ie,1,1,q) * Rt[1*NGLL3PAD+q];
    grad0[1][2] = G[1][2] * Rs[2*NGLL3PAD+q] + Ne(ie,1,2,q) * Rt[2*NGLL3PAD+q];

    grad0[2][0] = G[2][0] * Rs[0*NGLL3PAD+q] + Ne(ie,2,0,q) * Rt[0*NGLL3PAD+q];
    grad0[2][1] = G[2][1] * Rs[1*NGLL3PAD+q] + Ne(ie,2,1,q) * Rt[1*NGLL3PAD+q];
    grad0[2][2] = G[2][2] * Rs[2*NGLL3PAD+q] + Ne(ie,2,2,q) * Rt[2*NGLL3PAD+q];
#else
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        grad0[i][j] = Real(0);

        for(int l = 0; l < NDIM; l ++) {
            grad0[i][j] += Rs[(i*NDIM + l) * NGLL3PAD + q] * G[j][l];
            for(int p = 0; p < NDIM; p ++) {
                int l0 = (l*NDIM + i) * NDIM + p;
                grad0[i][j] += Rt[l0*NGLL3PAD+q] * Ne(ie,l,j*NDIM+p,q);
            }
        }
    }}
#endif
}

} // namespace pml_el
} // namespace kernels
} // namespace WaveSem3D

#endif
