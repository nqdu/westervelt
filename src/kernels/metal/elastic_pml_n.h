// Strain-side elastic PML helpers of kernels/gpu/elastic_pml_n.cuh, line for line.
// MSL only (included by the __METAL_VERSION__ halves of elastic.metal and elastic_pml.metal), so that the
// separate and the merged kernels share one copy.

#ifndef WSEM_METAL_ELASTIC_PML_N_H
#define WSEM_METAL_ELASTIC_PML_N_H

#include "common.h"

using namespace wsem;

// Newmark stores c0 X + c1 g for the next step. Use the physical X now.
static inline float advance_pml_memory(device float &history, float g,
                                      device const float *coef, int l, int q)
{
    const float current = history + coef[(2*NDIM+l)*NGLL3PAD+q] * g;
    history = coef[l*NGLL3PAD+q] * current + coef[(NDIM+l)*NGLL3PAD+q] * g;
    return current;
}

// RK evaluates dN/dt from the stage memory.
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

// Each N contributes to up to three rows. Advance it once per step.
static inline void compute_pml_grad_dev(
    int q, device float *N, device const float *coef, bool is_rk,
    device const float *Rs, device const float *Rt,
    thread float (&grad)[NDIM][NDIM])
{
#ifndef WSEM_USE_CURVSYS
    for(int i = 0; i < NDIM; ++i) {
    for(int j = 0; j < NDIM; ++j) {
        const float g = grad[i][j];
        device float &state = N[(i*NDIM+j)*NGLL3PAD+q];
        const float n = is_rk ? state : advance_pml_memory(state, g, coef, j, q);
        grad[i][j] = g * Rs[j*NGLL3PAD+q] + n * Rt[j*NGLL3PAD+q];
    }}
#else
    float G[NDIM][NDIM];
    for(int i = 0; i < NDIM; ++i)
    for(int j = 0; j < NDIM; ++j) G[i][j] = grad[i][j];

    for(int j = 0; j < NDIM; ++j) {
        for(int i = 0; i < NDIM; ++i) grad[i][j] = 0.0f;
        for(int l = 0; l < NDIM; ++l) {
            for(int i = 0; i < NDIM; ++i)
                grad[i][j] += Rs[(i*NDIM+l)*NGLL3PAD+q] * G[j][l];
            for(int p = 0; p < NDIM; ++p) {
                device float &state = N[((l*NDIM+j)*NDIM+p)*NGLL3PAD+q];
                const float n = is_rk ? state : advance_pml_memory(state, G[j][p], coef, l, q);
                for(int i = 0; i < NDIM; ++i)
                    grad[i][j] += Rt[((l*NDIM+i)*NDIM+p)*NGLL3PAD+q] * n;
            }
        }
    }
#endif
}

#endif // WSEM_METAL_ELASTIC_PML_N_H
