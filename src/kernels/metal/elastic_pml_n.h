// Strain-side elastic PML helpers of kernels/gpu/elastic_pml_n.cuh, line for line.
// MSL only (included by the __METAL_VERSION__ halves of elastic.metal and elastic_pml.metal), so that the
// separate and the merged kernels share one copy.

#ifndef WSEM_METAL_ELASTIC_PML_N_H
#define WSEM_METAL_ELASTIC_PML_N_H

#include "common.h"

using namespace wsem;

/// update pml memory variable N using grad and grad_prev, then save grad to
/// grad_prev for the next time step. Touches only index (ie, *, *, q)
static inline void update_pml_N_dev(
    int ie, int q,
    device float *grad_prev, uint grad_prev_e1, uint grad_prev_e2, uint grad_prev_e3,
    thread const float (&grad)[NDIM][NDIM],
    device const float *coef0, uint coef0_e1, uint coef0_e2, uint coef0_e3,
    device float *N, uint N_e1, uint N_e2, uint N_e3
)
{
    device const float *coef = &coef0[((ie * coef0_e1) * coef0_e2) * coef0_e3];
    device float *gview = &grad_prev[((ie * grad_prev_e1) * grad_prev_e2) * grad_prev_e3];

#ifndef WSEM_USE_CURVSYS
    device float *Nview = &N[((ie * N_e1) * N_e2) * N_e3];
    for(int i=0;i<NDIM;++i) {
    for(int j=0;j<NDIM;++j) {
        Nview[(i * NDIM + j) * NGLL3PAD + q] = coef[j * NGLL3PAD + q] * Nview[(i * NDIM + j) * NGLL3PAD + q] +
                      coef[(1 * NDIM + j) * NGLL3PAD + q] * gview[(i * NDIM + j) * NGLL3PAD + q] +
                      coef[(2 * NDIM + j) * NGLL3PAD + q] * grad[i][j];
        gview[(i * NDIM + j) * NGLL3PAD + q] = grad[i][j];
    }}
#else
    device float *Nview = &N[((ie * N_e1) * N_e2) * N_e3];
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        int idx = i*NDIM + j;
        Nview[(l * (NDIM*NDIM) + idx) * NGLL3PAD + q] =  coef[l * NGLL3PAD + q] * Nview[(l * (NDIM*NDIM) + idx) * NGLL3PAD + q] +
                         coef[(1 * NDIM + l) * NGLL3PAD + q] * gview[(i * NDIM + j) * NGLL3PAD + q] +
                         coef[(2 * NDIM + l) * NGLL3PAD + q] * grad[i][j];
    }}}
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        gview[(i * NDIM + j) * NGLL3PAD + q] = grad[i][j];
    }}
#endif
}

/// RK counterpart of update_pml_N_dev: only evaluate dN/dt = -beta*N + du/dx
static inline void compute_N_rhs(
    int ie, int q,
    thread const float (&grad)[NDIM][NDIM],
    device const float *coef0, uint coef0_e1, uint coef0_e2, uint coef0_e3,
    device float *N, uint N_e1, uint N_e2, uint N_e3,
    device float *N_rhs, uint N_rhs_e1, uint N_rhs_e2, uint N_rhs_e3
)
{
    device const float *coef = &coef0[((ie * coef0_e1) * coef0_e2) * coef0_e3];

#ifndef WSEM_USE_CURVSYS
    // dN{ij} = -beta_j N{ij} + u_{i,j}, beta_j = coef(ie,0,j,q)
    device const float *Nview = &N[((ie * N_e1) * N_e2) * N_e3];
    device float *N_rhs_view = &N_rhs[((ie * N_rhs_e1) * N_rhs_e2) * N_rhs_e3];
    for(int i=0;i<NDIM;++i) {
    for(int j=0;j<NDIM;++j) {
        N_rhs_view[(i * NDIM + j) * NGLL3PAD + q] = -coef[j * NGLL3PAD + q] * Nview[(i * NDIM + j) * NGLL3PAD + q] + grad[i][j];
    }}
#else
    // dN(l,i,j.:) = -beta(l,i,j) * N(l,i,j) + u_{i,j}
    device const float *Nview = &N[((ie * N_e1) * N_e2) * N_e3];
    device float *N_rhs_view = &N_rhs[((ie * N_rhs_e1) * N_rhs_e2) * N_rhs_e3];
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        for(int j = 0; j < NDIM; j ++) {
            int idx = i*NDIM + j;
            N_rhs_view[(l * (NDIM*NDIM) + idx) * NGLL3PAD + q] = -coef[l * NGLL3PAD + q] * Nview[(l * (NDIM*NDIM) + idx) * NGLL3PAD + q] + grad[i][j];
        }
    }}
#endif
}

/// stretched-coordinate transform of the gradient: grad0 = Rsum*du/dx + Rtrans*N
/// (grad0: current du/dx in, stretched gradient out)
static inline void compute_pml_grad_dev(
    int ie, int q,
    device float *Ne, uint Ne_e1, uint Ne_e2, uint Ne_e3,
    device const float *Rs,   // row-major [comp][q], NGLL3PAD stride
    device const float *Rt,   // row-major [comp][q], NGLL3PAD stride
    thread float (&grad0)[NDIM][NDIM]
)
{
    // snapshot the input tensor before the first write to grad0
    float G[NDIM][NDIM];
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        G[i][j] = grad0[i][j];
    }}

#ifndef WSEM_USE_CURVSYS
    grad0[0][0] = G[0][0] * Rs[0*NGLL3PAD+q] + Ne[((ie * Ne_e1) * Ne_e2) * Ne_e3 + q] * Rt[0*NGLL3PAD+q];
    grad0[0][1] = G[0][1] * Rs[1*NGLL3PAD+q] + Ne[((ie * Ne_e1) * Ne_e2 + 1) * Ne_e3 + q] * Rt[1*NGLL3PAD+q];
    grad0[0][2] = G[0][2] * Rs[2*NGLL3PAD+q] + Ne[((ie * Ne_e1) * Ne_e2 + 2) * Ne_e3 + q] * Rt[2*NGLL3PAD+q];

    grad0[1][0] = G[1][0] * Rs[0*NGLL3PAD+q] + Ne[((ie * Ne_e1 + 1) * Ne_e2) * Ne_e3 + q] * Rt[0*NGLL3PAD+q];
    grad0[1][1] = G[1][1] * Rs[1*NGLL3PAD+q] + Ne[((ie * Ne_e1 + 1) * Ne_e2 + 1) * Ne_e3 + q] * Rt[1*NGLL3PAD+q];
    grad0[1][2] = G[1][2] * Rs[2*NGLL3PAD+q] + Ne[((ie * Ne_e1 + 1) * Ne_e2 + 2) * Ne_e3 + q] * Rt[2*NGLL3PAD+q];

    grad0[2][0] = G[2][0] * Rs[0*NGLL3PAD+q] + Ne[((ie * Ne_e1 + 2) * Ne_e2) * Ne_e3 + q] * Rt[0*NGLL3PAD+q];
    grad0[2][1] = G[2][1] * Rs[1*NGLL3PAD+q] + Ne[((ie * Ne_e1 + 2) * Ne_e2 + 1) * Ne_e3 + q] * Rt[1*NGLL3PAD+q];
    grad0[2][2] = G[2][2] * Rs[2*NGLL3PAD+q] + Ne[((ie * Ne_e1 + 2) * Ne_e2 + 2) * Ne_e3 + q] * Rt[2*NGLL3PAD+q];
#else
    for(int i = 0; i < NDIM; i ++) {
    for(int j = 0; j < NDIM; j ++) {
        grad0[i][j] = 0.0f;

        for(int l = 0; l < NDIM; l ++) {
            grad0[i][j] += Rs[(i*NDIM + l) * NGLL3PAD + q] * G[j][l];
            for(int p = 0; p < NDIM; p ++) {
                int l0 = (l*NDIM + i) * NDIM + p;
                grad0[i][j] += Rt[l0*NGLL3PAD+q] * Ne[((ie * Ne_e1 + l) * Ne_e2 + (j*NDIM+p)) * Ne_e3 + q];
            }
        }
    }}
#endif
}

#endif // WSEM_METAL_ELASTIC_PML_N_H
