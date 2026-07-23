#ifndef _WAVESEM_KERNELS_MXM_HPP
#define _WAVESEM_KERNELS_MXM_HPP

#include "tensor.hpp"
#include "constants.hpp"

namespace WaveSem3D
{
namespace kernels
{

namespace detail
{

using constants::NDIM;
using constants::NGLL;

/**
 * @brief Derivative of (u1,u2,u3) along one reference direction DIR
 *        (0=xi, 1=eta, 2=zeta) at every GLL node of an element.
 *
 * Contracts each field with the derivative-matrix row for DIR. Making DIR a
 * template parameter fixes the stride and index base at compile time, so the
 * inner contraction has no per-node branch. Output is written at each node's
 * natural linear index out = k*NG^2 + j*NG + i.
 */
template <int DIR, typename T>
inline void
compute_dudxi_impl_(
    const T* __restrict u1,
    const T* __restrict u2,
    const T* __restrict u3,
    const T* __restrict h,
    T* __restrict du1dxi,
    T* __restrict du2dxi,
    T* __restrict du3dxi)
{
    static_assert(DIR >= 0 && DIR < NDIM, "compute_dudxi_dir: DIR must be 0, 1 or 2");
    constexpr int NG  = NGLL;
    constexpr int NG2 = NG * NG;
    constexpr int stride = (DIR == 0) ? 1 : (DIR == 1) ? NG : NG2;

    for (int k = 0; k < NG; ++k) {
    for (int j = 0; j < NG; ++j) {
    for (int i = 0; i < NG; ++i) {
        const int out = k * NG2 + j * NG + i;

        // derivative-matrix row and contraction base for this direction
        const T* __restrict hp;
        int base;
        if constexpr (DIR == 0) { hp = h + i * NG; base = k * NG2 + j * NG; }
        else if constexpr (DIR == 1) { hp = h + j * NG; base = k * NG2 + i; }
        else { hp = h + k * NG; base = j * NG + i; }

        T sum1 = T(0);
        T sum2 = T(0);
        T sum3 = T(0);

        // unroll 
        sum1 = u1[base + 0 * stride] * hp[0] +
               u1[base + 1 * stride] * hp[1] +
               u1[base + 2 * stride] * hp[2] +
               u1[base + 3 * stride] * hp[3] + 
                u1[base + 4 * stride] * hp[4];
        sum2 = u2[base + 0 * stride] * hp[0] +
               u2[base + 1 * stride] * hp[1] +
               u2[base + 2 * stride] * hp[2] +
               u2[base + 3 * stride] * hp[3] + 
                u2[base + 4 * stride] * hp[4];
        sum3 = u3[base + 0 * stride] * hp[0] +
                u3[base + 1 * stride] * hp[1] +
                u3[base + 2 * stride] * hp[2] +
                u3[base + 3 * stride] * hp[3] + 
                 u3[base + 4 * stride] * hp[4];

        // for (int p = 0; p < NG; ++p) {
        //     const int idx = base + p * stride;
        //     const T hval = hp[p];

        //     sum1 += u1[idx] * hval;
        //     sum2 += u2[idx] * hval;
        //     sum3 += u3[idx] * hval;
        // }

        du1dxi[out] = sum1;
        du2dxi[out] = sum2;
        du3dxi[out] = sum3;
    }}}
}

/**
 * @brief Single-pass version of compute_dudxi that computes only one component of
 *        the derivative (du/dxi_{ic} for ic in {0,1,2}), dispatched by switch to
 *        the compile-time-specialised compute_dudxi_dir.
 */
template <typename T>
void
compute_dudxi_single(
    const T* __restrict u1,
    const T* __restrict u2,
    const T* __restrict u3,
    const T* __restrict h,
    int ic, // 0,1,2 for xi,eta,zeta component
    T *__restrict du1dxi,
    T *__restrict du2dxi,
    T *__restrict du3dxi)
{
    switch (ic) {
        case 0: compute_dudxi_impl_<0>(u1, u2, u3, h, du1dxi, du2dxi, du3dxi); break;
        case 1: compute_dudxi_impl_<1>(u1, u2, u3, h, du1dxi, du2dxi, du3dxi); break;
        case 2: compute_dudxi_impl_<2>(u1, u2, u3, h, du1dxi, du2dxi, du3dxi); break;
        default: break;
    }
}

template <int DIR,typename T >
inline void
compute_dchidxi_single_impl_(
    const T* __restrict chi,
    const T* __restrict h,
    T *__restrict dchidxi)
{
    static_assert(DIR >= 0 && DIR < NDIM, "compute_dudxi_dir: DIR must be 0, 1 or 2");
    constexpr int NG  = NGLL;
    constexpr int NG2 = NG * NG;
    constexpr int stride = (DIR == 0) ? 1 : (DIR == 1) ? NG : NG2;

    for (int k = 0; k < NG; ++k) {
    for (int j = 0; j < NG; ++j) {
    for (int i = 0; i < NG; ++i) {
        const int out = k * NG2 + j * NG + i;

        // derivative-matrix row and contraction base for this direction
        const T* __restrict hp;
        int base;
        if constexpr (DIR == 0) { hp = h + i * NG; base = k * NG2 + j * NG; }
        else if constexpr (DIR == 1) { hp = h + j * NG; base = k * NG2 + i; }
        else { hp = h + k * NG; base = j * NG + i; }

        // T sum0 = T(0);
        T sum0 = chi[base + 0 * stride] * hp[0] +
                 chi[base + 1 * stride] * hp[1] +
                 chi[base + 2 * stride] * hp[2] +
                 chi[base + 3 * stride] * hp[3] + 
                  chi[base + 4 * stride] * hp[4];

        // for (int p = 0; p < NG; ++p) {
        //     const int idx = base + p * stride;
        //     const T hval = hp[p];

        //     sum0 += chi[idx] * hval;
        // }

        dchidxi[out] = sum0;
    }}}
}

/**
 * @brief Single-point derivative of a scalar field chi along one reference
 *        direction ic (0=xi, 1=eta, 2=zeta) at GLL node (i,j,k). Host counterpart
 *        of the device compute_dchidxi_single in gpu/mxm.cuh.
 */
template <typename T>
inline void
compute_dchidxi_single(
    const T* __restrict chi,
    const T* __restrict h,
    int ic, // 0,1,2 for xi,eta,zeta component
    T *__restrict dchidxi)
{
    switch (ic) {
        case 0: compute_dchidxi_single_impl_<0>(chi, h, dchidxi); break;
        case 1: compute_dchidxi_single_impl_<1>(chi, h, dchidxi); break;
        case 2: compute_dchidxi_single_impl_<2>(chi, h, dchidxi); break;
        default: break;
    }
}


/**
 * @brief Single-point derivative of a scalar field chi along one reference
 *        direction ic (0=xi, 1=eta, 2=zeta) at GLL node (i,j,k). Host counterpart
 *        of the device compute_dchidxi_single in gpu/mxm.cuh.
 */
template <typename T>
inline void
compute_du_3comps(
    const T* __restrict u,
    const T* __restrict h,
    T *__restrict du1,
    T *__restrict du2,
    T *__restrict du3)
{
    constexpr int NG = NGLL;
    constexpr int NG2 = NG * NG;
    constexpr int stride_x = 1;
    constexpr int stride_y = NG;
    constexpr int stride_z = NG2;

    for(int k = 0; k < NG; ++k) {
    for(int j = 0; j < NG; ++j) {
    for(int i = 0; i < NG; ++i) {

        const int base_x = k * NG2 + j * NG;
        const int base_y = k * NG2 + i;
        const int base_z = j * NG  + i;
        const int out = k * NG2 + j * NG + i;
        const T* __restrict hp_x = h + i * NG;
        const T* __restrict hp_y = h + j * NG;
        const T* __restrict hp_z = h + k * NG;

        T s1 = T(0), s2 = T(0), s3 = T(0);
        for (int p = 0; p < NG; ++p) {
            s1 += u[base_x + p * stride_x] * hp_x[p];
            s2 += u[base_y + p * stride_y] * hp_y[p];
            s3 += u[base_z + p * stride_z] * hp_z[p];
        }
        du1[out] = s1;
        du2[out] = s2;
        du3[out] = s3;
    }}}
}

} // namespace detail

} // namespace kernels
} // namespace WaveSem3D

#endif // _WAVESEM_KERNELS_MXM_HPP