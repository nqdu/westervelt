// Displacement-side acoustic PML helpers of kernels/gpu/acoustic_pml_n.cuh, line for line.
// MSL only (included by the __METAL_VERSION__ halves of acoustic.metal and acoustic_pml.metal), so that the
// separate and the merged kernels share one copy.

#ifndef WSEM_METAL_ACOUSTIC_PML_N_H
#define WSEM_METAL_ACOUSTIC_PML_N_H

#include "common.h"

using namespace wsem;

// Recover the physical value for this step, then store the shifted history.
static inline float advance_pml_memory(device float &history, float g, float c0, float c1, float c2)
{
    const float current = history + c2 * g;
    history = c0 * current + c1 * g;
    return current;
}

/// compute_N_rhs: dN_i/dt = -beta_i N_i + grad_i (RK)
static inline void compute_N_rhs(
    int ie, int q,
    thread const float *grad,
    device const float *coef, uint coef_e1, uint coef_e2, uint coef_e3,
    device float *N, uint N_e1, uint N_e2,
    device float *N_rhs, uint N_rhs_e1, uint N_rhs_e2)
{
#ifndef WSEM_USE_CURVSYS
    for(int i = 0; i < NDIM; ++i) {
        N_rhs[(ie * N_rhs_e1 + i) * N_rhs_e2 + q] = -coef[((ie * coef_e1) * coef_e2 + i) * coef_e3 + q] * N[(ie * N_e1 + i) * N_e2 + q] + grad[i];
    }
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N_rhs[(ie * N_rhs_e1 + idx) * N_rhs_e2 + q] = -coef[((ie * coef_e1) * coef_e2 + l) * coef_e3 + q] * N[(ie * N_e1 + idx) * N_e2 + q] + grad[i];
    }}
#endif
}

/// compute_pml_displ: u_i = (Rsum_i grad_i + Rtrans_i N_i) / rho
static inline void compute_pml_displ(
    int ie, int q,
    const float rhoinv,
    thread const float *grad,
    device const float *Rsum, uint Rsum_e1, uint Rsum_e2,
    device const float *Rtrans, uint Rtrans_e1, uint Rtrans_e2,
    device const float *coef, uint coef_e1, uint coef_e2, uint coef_e3,
    device float *N, uint N_e1, uint N_e2, bool is_rk,
    thread float &ux, thread float &uy, thread float &uz)
{
    device const float *c = &coef[ie * coef_e1 * coef_e2 * coef_e3];
    const uint plane = coef_e2 * coef_e3;
#ifndef WSEM_USE_CURVSYS
    float u[NDIM];
    for(int i = 0; i < NDIM; ++i) {
        const uint k = i * coef_e3 + q;
        device float &state = N[(ie * N_e1 + i) * N_e2 + q];
        const float n = is_rk ? state : advance_pml_memory(
            state, grad[i], c[k], c[plane+k], c[2*plane+k]);
        u[i] = Rsum[(ie * Rsum_e1 + i) * Rsum_e2 + q] * grad[i] +
               Rtrans[(ie * Rtrans_e1 + i) * Rtrans_e2 + q] * n;
    }
    ux = u[0]; uy = u[1]; uz = u[2];
#else
    ux = 0; uy = 0; uz = 0;
    for(int j = 0; j < NDIM; j ++) {
        ux += Rsum[(ie * Rsum_e1 + (0*NDIM+j)) * Rsum_e2 + q] * grad[j];
        uy += Rsum[(ie * Rsum_e1 + (1*NDIM+j)) * Rsum_e2 + q] * grad[j];
        uz += Rsum[(ie * Rsum_e1 + (2*NDIM+j)) * Rsum_e2 + q] * grad[j];
    }
    // the device Rtrans is padded to NGLL3PAD on its last axis
    device const float *Rt = &Rtrans[(ie * Rtrans_e1) * Rtrans_e2];
    for(int l = 0; l < NDIM; l ++) {
        for(int j = 0; j < NDIM; j ++) {
            const uint k = l * coef_e3 + q;
            device float &state = N[(ie * N_e1 + l*NDIM+j) * N_e2 + q];
            const float n = is_rk ? state : advance_pml_memory(
                state, grad[j], c[k], c[plane+k], c[2*plane+k]);
            ux += Rt[((l * NDIM) * NDIM + j) * NGLL3PAD + q] * n;
            uy += Rt[((l * NDIM + 1) * NDIM + j) * NGLL3PAD + q] * n;
            uz += Rt[((l * NDIM + 2) * NDIM + j) * NGLL3PAD + q] * n;
        }
    }
#endif

    ux *= rhoinv;
    uy *= rhoinv;
    uz *= rhoinv;
}

#endif // WSEM_METAL_ACOUSTIC_PML_N_H
