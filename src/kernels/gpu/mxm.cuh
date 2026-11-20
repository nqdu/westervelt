#ifndef _WSEM_KERNELS_MXM_CUH
#define _WSEM_KERNELS_MXM_CUH

#include "constants.hpp"
#include "share/gpu/gpu.hpp"
#include "share/gpu/utils.cuh"   // the vendor runtime: __device__, __forceinline__

namespace WaveSem3D
{
namespace kernels
{

namespace detail
{

using constants::NDIM;
/**
 * @brief Fused reference-frame derivative at GLL point (i,j,k) for all
 *        NDIM=3 displacement components.
 *
 * Computes dudxi[m][d] = d u_m / d xi_d for m,d in {0,1,2}.
 *
 * Single pass over the contraction index p (length NG) reuses each
 * hprime row value across all three components, replacing 9 separate
 * unrolled sums.
 */
template <typename T>  
__device__ __forceinline__ void
compute_dudxi(const T* __restrict ux,
              const T* __restrict uy,
              const T* __restrict uz,
              const T* __restrict h,
              int i, int j, int k,
              T (&dudxi)[NDIM][NDIM])
{
    constexpr int NG = libgll::NGLL;
    constexpr int NG2 = NG * NG;

    // Linear bases for u(k,j,p), u(k,p,i), u(p,j,i).
    const int base_x = k * NG2 + j * NG;
    const int base_y = k * NG2 + i;
    const int base_z = j * NG  + i;

    const T* __restrict hi = h + i * NG;
    const T* __restrict hj = h + j * NG;
    const T* __restrict hk = h + k * NG;

    T ax = T(0), ay = T(0), az = T(0);   // d/dxi_0
    T bx = T(0), by = T(0), bz = T(0);   // d/dxi_1
    T cx = T(0), cy = T(0), cz = T(0);   // d/dxi_2

    #pragma unroll
    for (int p = 0; p < NG; ++p) {
        const T hip = hi[p];
        const T hjp = hj[p];
        const T hkp = hk[p];

        const int ix = base_x + p;
        const int iy = base_y + p * NG;
        const int iz = base_z + p * NG2;

        const T uxx = ux[ix], uyx = uy[ix], uzx = uz[ix];
        const T uxy = ux[iy], uyy = uy[iy], uzy = uz[iy];
        const T uxz = ux[iz], uyz = uy[iz], uzz = uz[iz];

        ax += uxx * hip;  ay += uyx * hip;  az += uzx * hip;
        bx += uxy * hjp;  by += uyy * hjp;  bz += uzy * hjp;
        cx += uxz * hkp;  cy += uyz * hkp;  cz += uzz * hkp;
    }

    dudxi[0][0] = ax;  dudxi[0][1] = bx;  dudxi[0][2] = cx;
    dudxi[1][0] = ay;  dudxi[1][1] = by;  dudxi[1][2] = cy;
    dudxi[2][0] = az;  dudxi[2][1] = bz;  dudxi[2][2] = cz;
}

/**
 * @brief Single-pass version of compute_dudxi that computes only one component of
 *        the derivative (e.g. du/dxi_{icomp} for comp in {0,1,2}).
 */
template <typename T>
__device__ __forceinline__ void
compute_dudxi_single(
    const T* __restrict u1,
    const T* __restrict u2,
    const T* __restrict u3,
    const T* __restrict h,
    int i, int j, int k,
    int ic, // 0,1,2 for x,y,z component
    T &du1dxi, T &du2dxi, T &du3dxi)
{
    constexpr int NG = libgll::NGLL;
    constexpr int NG2 = NG * NG;

    const int base_x = k * NG2 + j * NG;
    const int base_y = k * NG2 + i;
    const int base_z = j * NG  + i;

    const T* __restrict hi = h + i * NG;
    const T* __restrict hj = h + j * NG;
    const T* __restrict hk = h + k * NG;

    const T* __restrict hp = nullptr;
    int base = 0;
    int stride = 0;

    if (ic == 0) {
        hp = hi;
        base = base_x;
        stride = 1;
    } else if (ic == 1) {
        hp = hj;
        base = base_y;
        stride = NG;
    } else {
        hp = hk;
        base = base_z;
        stride = NG2;
    }

    du1dxi = T(0);
    du2dxi = T(0);
    du3dxi = T(0);

    #pragma unroll
    for (int p = 0; p < NG; ++p) {
        const int idx = base + p * stride;
        const T hval = hp[p];

        du1dxi += u1[idx] * hval;
        du2dxi += u2[idx] * hval;
        du3dxi += u3[idx] * hval;
    }
}

/**
 * @brief Single-pass version of compute_dudxi that computes only one component of
 *        the derivative (e.g. du/dxi_{icomp} for comp in {0,1,2}).
 */
template <typename T>
__device__ __forceinline__ void
compute_dchidxi_single(
    const T* __restrict chi,
    const T* __restrict h,
    int i, int j, int k,
    int ic, // 0,1,2 for x,y,z component
    T &dchidxi)
{
    constexpr int NG = libgll::NGLL;
    constexpr int NG2 = NG * NG;

    const int base_x = k * NG2 + j * NG;
    const int base_y = k * NG2 + i;
    const int base_z = j * NG  + i;

    const T* __restrict hi = h + i * NG;
    const T* __restrict hj = h + j * NG;
    const T* __restrict hk = h + k * NG;

    const T* __restrict hp = nullptr;
    int base = 0;
    int stride = 0;

    if (ic == 0) {
        hp = hi;
        base = base_x;
        stride = 1;
    } else if (ic == 1) {
        hp = hj;
        base = base_y;
        stride = NG;
    } else {
        hp = hk;
        base = base_z;
        stride = NG2;
    }

    dchidxi = T(0);

    # pragma unroll
    for (int p = 0; p < NG; ++p) {
        const int idx = base + p * stride;
        const T hval = hp[p];

        dchidxi += chi[idx] * hval;
    }
}

} // namespace detail

} // namespace kernels
} // namespace WaveSem3D

#endif // _WSEM_KERNELS_MXM_CUH
