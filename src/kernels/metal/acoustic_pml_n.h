// Displacement-side acoustic PML helpers of kernels/gpu/acoustic_pml_n.cuh, line for line.
// MSL only (included by the __METAL_VERSION__ halves of acoustic.metal and acoustic_pml.metal), so that the
// separate and the merged kernels share one copy.

#ifndef WSEM_METAL_ACOUSTIC_PML_N_H
#define WSEM_METAL_ACOUSTIC_PML_N_H

#include "common.h"

using namespace wsem;

/// update_pml_N: N_i = c0 N_i + c1 grad_prev_i + c2 grad_i, then grad_prev = grad
static inline void update_pml_N(
    int ie, int q,
    thread const float *grad,
    device float *grad_prev, uint grad_prev_e1, uint grad_prev_e2,
    device const float *coef, uint coef_e1, uint coef_e2, uint coef_e3,
    device float *N, uint N_e1, uint N_e2)
{
#ifndef WSEM_USE_CURVSYS
    for(int i=0;i<NDIM;++i) {
        N[(ie * N_e1 + i) * N_e2 + q] = coef[((ie * coef_e1) * coef_e2 + i) * coef_e3 + q] * N[(ie * N_e1 + i) * N_e2 + q] +
                    coef[((ie * coef_e1 + 1) * coef_e2 + i) * coef_e3 + q] * grad_prev[(ie * grad_prev_e1 + i) * grad_prev_e2 + q] +
                    coef[((ie * coef_e1 + 2) * coef_e2 + i) * coef_e3 + q] * grad[i];
        grad_prev[(ie * grad_prev_e1 + i) * grad_prev_e2 + q] = grad[i];
    }
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N[(ie * N_e1 + idx) * N_e2 + q] = coef[((ie * coef_e1) * coef_e2 + l) * coef_e3 + q] * N[(ie * N_e1 + idx) * N_e2 + q] +
                    coef[((ie * coef_e1 + 1) * coef_e2 + l) * coef_e3 + q] * grad_prev[(ie * grad_prev_e1 + i) * grad_prev_e2 + q] +
                    coef[((ie * coef_e1 + 2) * coef_e2 + l) * coef_e3 + q] * grad[i];
    }}
    for(int i = 0; i < NDIM; i ++) {
        grad_prev[(ie * grad_prev_e1 + i) * grad_prev_e2 + q] = grad[i];
    }
#endif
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
    device float *N, uint N_e1, uint N_e2,
    thread float &ux, thread float &uy, thread float &uz)
{
#ifndef WSEM_USE_CURVSYS
    ux = Rsum[(ie * Rsum_e1) * Rsum_e2 + q] * grad[0] + Rtrans[(ie * Rtrans_e1) * Rtrans_e2 + q] * N[(ie * N_e1) * N_e2 + q];
    uy = Rsum[(ie * Rsum_e1 + 1) * Rsum_e2 + q] * grad[1] + Rtrans[(ie * Rtrans_e1 + 1) * Rtrans_e2 + q] * N[(ie * N_e1 + 1) * N_e2 + q];
    uz = Rsum[(ie * Rsum_e1 + 2) * Rsum_e2 + q] * grad[2] + Rtrans[(ie * Rtrans_e1 + 2) * Rtrans_e2 + q] * N[(ie * N_e1 + 2) * N_e2 + q];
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
            ux += Rt[((l * NDIM) * NDIM + j) * NGLL3PAD + q] * N[(ie * N_e1 + (l*NDIM+j)) * N_e2 + q];
            uy += Rt[((l * NDIM + 1) * NDIM + j) * NGLL3PAD + q] * N[(ie * N_e1 + (l*NDIM+j)) * N_e2 + q];
            uz += Rt[((l * NDIM + 2) * NDIM + j) * NGLL3PAD + q] * N[(ie * N_e1 + (l*NDIM+j)) * N_e2 + q];
        }
    }
#endif

    ux *= rhoinv;
    uy *= rhoinv;
    uz *= rhoinv;
}

#endif // WSEM_METAL_ACOUSTIC_PML_N_H
