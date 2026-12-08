// Shared definitions of the Metal backend (gpu-portability plan 4.3, 4.10).
// Like a .metal file, this header has two halves:
// - under __METAL_VERSION__ (xcrun metal): the MSL helpers of the kernels, the
//   mxm.cuh derivative helpers, atomics, the constitutive models;
// - otherwise (the C++ compiler, launcher halves of metal/*.metal): the launch
//   template gpu::metal::launch, plus the few launcher helpers of
//   kernels/gpu/common.cuh and share/gpu/utils.cuh (grid_size, WAVESEM_BLOCK,
//   warp_size), so a Metal launcher reads like its CUDA one.
//
// Convention of every MSL kernel, matching gpu::metal::launch:
// - buffers first, in the launcher's argument order, as [[buffer(i)]]: one per
//   View or pointer (a constitutive model contributes its Views in args() order);
// - then `constant P& p [[buffer(n)]]`, n = number of buffers: one 4-byte field
//   per param in the same order -- the R extents of each View where the View
//   appears, each scalar (bool/char as int) where it appears;
// - arrays stay raw pointers: a View is used as `device const float *displ`
//   (its buffer) with its extents `const uint displ_e1 = p.displ_e1, ...`, and
//   displ(ispec,c,q) of the CUDA body is written displ[(ispec * displ_e1 + c) *
//   displ_e2 + q];
// - dynamic shared memory is `threadgroup float* shmem [[threadgroup(0)]]`,
//   sized by the launcher's shmem (rounded up to 16 B by the backend); a static
//   __shared__ array is a fixed-size threadgroup array in the kernel (shmem 0);
// - threadIdx.x / blockIdx.x are [[thread_position_in_threadgroup]] /
//   [[threadgroup_position_in_grid]], blockDim.x / gridDim.x
//   [[threads_per_threadgroup]] / [[threadgroups_per_grid]]; __syncthreads() is
//   threadgroup_barrier(mem_flags::mem_threadgroup); the CUDA bounds guards stay.
// - float literals carry the f suffix (MSL has no double).

#ifndef WSEM_METAL_COMMON_H
#define WSEM_METAL_COMMON_H

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

// NPOL comes from include/constants.hpp, read by CMake (src/kernels/CMakeLists.txt):
// that header's plain `constexpr int` globals are not valid MSL program-scope
// variables (they must be `constant`)
#ifndef WSEM_NPOL
#error "WSEM_NPOL is set by CMake from include/constants.hpp"
#endif

namespace wsem {

constant constexpr int NDIM     = 3;               // the GPU kernels are 3-D only
constant constexpr int NGLL     = WSEM_NPOL + 1;
constant constexpr int NGLL2    = NGLL * NGLL;
constant constexpr int NGLLEM   = NGLL2 * NGLL;
constant constexpr int NGLL3PAD = 128;             // gpu::NGLL3PAD of share/gpu/gpu.hpp
static_assert(NGLLEM <= NGLL3PAD, "one thread per GLL point of an element");

// gpu::warp_size (WSEM_WARP_SIZE = 32 under METAL): the Apple SIMD-group width,
// checked against threadExecutionWidth by the backend at the first pipeline
constant constexpr int WARP_SIZE       = 32;
constant constexpr int MAX_BLOCK_WARPS = 1024 / WARP_SIZE;   // gpu::max_block_warps

// Arrays are raw pointers with their address space (no View wrapper): a View
// argument arrives as its pointer plus its extents in the params struct, and the
// kernel indexes it row-major (layout_right) by hand, e.g. for displ(ispec,c,q)
//     displ[(ispec * displ_e1 + c) * displ_e2 + q]
// with `const uint displ_e1 = p.displ_e1, ...` copied at the top of the kernel.
// A ViewFixed slab of the CUDA kernels is a pointer with compile-time strides.

// ---------------------------------------------------------------------------
//  Derivative helpers of kernels/gpu/mxm.cuh, line for line, for any address
//  space: PU/PH are pointer types such as `threadgroup const float*` or
//  `device const float*`. h is the NGLL x NGLL derivative table (hprime or its
//  transpose).
// ---------------------------------------------------------------------------

/// detail::compute_dudxi: dudxi[m][d] = d u_m / d xi_d at (i,j,k), one pass over p
template <typename PU, typename PH>
inline void compute_dudxi(PU ux, PU uy, PU uz, PH h, int i, int j, int k,
                          thread float (&dudxi)[NDIM][NDIM])
{
    constexpr int NG = NGLL;
    constexpr int NG2 = NG * NG;

    // linear bases for u(k,j,p), u(k,p,i), u(p,j,i)
    const int base_x = k * NG2 + j * NG;
    const int base_y = k * NG2 + i;
    const int base_z = j * NG  + i;

    const PH hi = h + i * NG;
    const PH hj = h + j * NG;
    const PH hk = h + k * NG;

    float ax = 0.0f, ay = 0.0f, az = 0.0f;   // d/dxi_0
    float bx = 0.0f, by = 0.0f, bz = 0.0f;   // d/dxi_1
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;   // d/dxi_2

    for (int p = 0; p < NG; ++p) {
        const float hip = hi[p];
        const float hjp = hj[p];
        const float hkp = hk[p];

        const int ix = base_x + p;
        const int iy = base_y + p * NG;
        const int iz = base_z + p * NG2;

        const float uxx = ux[ix], uyx = uy[ix], uzx = uz[ix];
        const float uxy = ux[iy], uyy = uy[iy], uzy = uz[iy];
        const float uxz = ux[iz], uyz = uy[iz], uzz = uz[iz];

        ax += uxx * hip;  ay += uyx * hip;  az += uzx * hip;
        bx += uxy * hjp;  by += uyy * hjp;  bz += uzy * hjp;
        cx += uxz * hkp;  cy += uyz * hkp;  cz += uzz * hkp;
    }

    dudxi[0][0] = ax;  dudxi[0][1] = bx;  dudxi[0][2] = cx;
    dudxi[1][0] = ay;  dudxi[1][1] = by;  dudxi[1][2] = cy;
    dudxi[2][0] = az;  dudxi[2][1] = bz;  dudxi[2][2] = cz;
}

/// detail::compute_dudxi_single: d u_{1,2,3} / d xi_ic at (i,j,k)
template <typename PU, typename PH>
inline void compute_dudxi_single(PU u1, PU u2, PU u3, PH h, int i, int j, int k, int ic,
                                 thread float &du1dxi, thread float &du2dxi, thread float &du3dxi)
{
    constexpr int NG = NGLL;
    constexpr int NG2 = NG * NG;

    const int base_x = k * NG2 + j * NG;
    const int base_y = k * NG2 + i;
    const int base_z = j * NG  + i;

    const PH hi = h + i * NG;
    const PH hj = h + j * NG;
    const PH hk = h + k * NG;

    PH hp = hi;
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

    du1dxi = 0.0f;
    du2dxi = 0.0f;
    du3dxi = 0.0f;

    for (int p = 0; p < NG; ++p) {
        const int idx = base + p * stride;
        const float hval = hp[p];

        du1dxi += u1[idx] * hval;
        du2dxi += u2[idx] * hval;
        du3dxi += u3[idx] * hval;
    }
}

/// detail::compute_dchidxi_single: d chi / d xi_ic at (i,j,k)
template <typename PU, typename PH>
inline void compute_dchidxi_single(PU chi, PH h, int i, int j, int k, int ic,
                                   thread float &dchidxi)
{
    constexpr int NG = NGLL;
    constexpr int NG2 = NG * NG;

    const int base_x = k * NG2 + j * NG;
    const int base_y = k * NG2 + i;
    const int base_z = j * NG  + i;

    const PH hi = h + i * NG;
    const PH hj = h + j * NG;
    const PH hk = h + k * NG;

    PH hp = hi;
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

    dchidxi = 0.0f;

    for (int p = 0; p < NG; ++p) {
        const int idx = base + p * stride;
        const float hval = hp[p];

        dchidxi += chi[idx] * hval;
    }
}

// ---------------------------------------------------------------------------
//  Atomics. MSL atomics need atomic types; the buffers are plain float, so the
//  element address is cast (Metal 3+: atomic_float add on device memory).
//  The warp reductions of the CUDA kernels map onto simd_sum / simd_max
//  (SIMD-group width 32 = WSEM_WARP_SIZE, checked by the backend at start-up).
// ---------------------------------------------------------------------------

/// atomicAdd(float*, v)
inline void atomic_add(device float *addr, float v)
{
    atomic_fetch_add_explicit((device atomic_float*)addr, v, memory_order_relaxed);
}

/// atomicAdd(int*, v)
inline void atomic_add(device int *addr, int v)
{
    atomic_fetch_add_explicit((device atomic_int*)addr, v, memory_order_relaxed);
}

/// atomic max of a NON-NEGATIVE float through its bits (reduceAbsMax)
inline void atomic_max_nonneg(device float *addr, float v)
{
    atomic_fetch_max_explicit((device atomic_uint*)addr, as_type<uint>(v),
                              memory_order_relaxed);
}

// ---------------------------------------------------------------------------
//  Constitutive models of kernels/constituitive.hpp, line for line. A kernel
//  templated on a model gets it member by member through args() (see
//  gpu::metal::launch): its Views as buffers, extents and bools as params. The
//  kernel rebuilds the struct from those slots in args() order.
// ---------------------------------------------------------------------------

/// kernels::LinearElastic. args(): buffers mu, kappa, c21; params their
/// extents (2, 2, 3 words), then anisotropy
struct LinearElastic {
    device const float *mu; uint mu_e1;
    device const float *kappa; uint kappa_e1;
    device const float *c21; uint c21_e1, c21_e2;
    bool anisotropy;

    void compute_stress(int ispec, int q,
                        float exx, float eyy, float ezz,
                        float eyz, float exz, float exy,
                        thread float &sxx, thread float &syy, thread float &szz,
                        thread float &syz, thread float &sxz, thread float &sxy) const
    {
        if(this->anisotropy) {
            this->compute_stress_aniso(ispec,q,exx,eyy,ezz,eyz,exz,exy,
                                       sxx,syy,szz,syz,sxz,sxy);
        }
        else {
            this->compute_stress_iso(ispec,q,exx,eyy,ezz,eyz,exz,exy,
                                     sxx,syy,szz,syz,sxz,sxy);
        }
    }

    void compute_stress_iso(int ispec, int q,
                            float exx, float eyy, float ezz,
                            float eyz, float exz, float exy,
                            thread float &sxx, thread float &syy, thread float &szz,
                            thread float &syz, thread float &sxz, thread float &sxy) const
    {
        const float tr = exx + eyy + ezz;
        const float kappa_q = this->kappa[ispec * kappa_e1 + q];
        const float mu_q = this->mu[ispec * mu_e1 + q];

        // kappa is the bulk modulus K = lambda + (2/3) mu
        const float lambda_q = kappa_q - (2.0f / 3.0f) * mu_q;

        sxx = lambda_q * tr + 2.0f * mu_q * exx;
        syy = lambda_q * tr + 2.0f * mu_q * eyy;
        szz = lambda_q * tr + 2.0f * mu_q * ezz;
        syz = 2.0f * mu_q * eyz;
        sxz = 2.0f * mu_q * exz;
        sxy = 2.0f * mu_q * exy;
    }

    void compute_stress_aniso(int ispec, int q,
                              float exx, float eyy, float ezz,
                              float eyz, float exz, float exy,
                              thread float &sxx, thread float &syy, thread float &szz,
                              thread float &syz, thread float &sxz, thread float &sxy) const
    {
        const float c11 = this->c21[(ispec * c21_e1) * c21_e2 + q];
        const float c12 = this->c21[(ispec * c21_e1 + 1) * c21_e2 + q];
        const float c13 = this->c21[(ispec * c21_e1 + 2) * c21_e2 + q];
        const float c14 = this->c21[(ispec * c21_e1 + 3) * c21_e2 + q];
        const float c15 = this->c21[(ispec * c21_e1 + 4) * c21_e2 + q];
        const float c16 = this->c21[(ispec * c21_e1 + 5) * c21_e2 + q];

        const float c22 = this->c21[(ispec * c21_e1 + 6) * c21_e2 + q];
        const float c23 = this->c21[(ispec * c21_e1 + 7) * c21_e2 + q];
        const float c24 = this->c21[(ispec * c21_e1 + 8) * c21_e2 + q];
        const float c25 = this->c21[(ispec * c21_e1 + 9) * c21_e2 + q];
        const float c26 = this->c21[(ispec * c21_e1 + 10) * c21_e2 + q];

        const float c33 = this->c21[(ispec * c21_e1 + 11) * c21_e2 + q];
        const float c34 = this->c21[(ispec * c21_e1 + 12) * c21_e2 + q];
        const float c35 = this->c21[(ispec * c21_e1 + 13) * c21_e2 + q];
        const float c36 = this->c21[(ispec * c21_e1 + 14) * c21_e2 + q];

        const float c44 = this->c21[(ispec * c21_e1 + 15) * c21_e2 + q];
        const float c45 = this->c21[(ispec * c21_e1 + 16) * c21_e2 + q];
        const float c46 = this->c21[(ispec * c21_e1 + 17) * c21_e2 + q];

        const float c55 = this->c21[(ispec * c21_e1 + 18) * c21_e2 + q];
        const float c56 = this->c21[(ispec * c21_e1 + 19) * c21_e2 + q];
        const float c66 = this->c21[(ispec * c21_e1 + 20) * c21_e2 + q];
        const float two = 2.0f;

        sxx = c11 * exx + c16 * two * exy + c12 * eyy +
            c15 * two * exz + c14 * two * eyz + c13 * ezz;
        syy = c12 * exx + c26 * two * exy + c22 * eyy +
            c25 * two * exz + c24 * two * eyz + c23 * ezz;
        szz = c13 * exx + c36 * two * exy + c23 * eyy +
            c35 * two * exz + c34 * two * eyz + c33 * ezz;
        // rows 4,5,6 = yz,xz,xy
        syz = c14 * exx + c46 * two * exy + c24 * eyy +
            c45 * two * exz + c44 * two * eyz + c34 * ezz;
        sxz = c15 * exx + c56 * two * exy + c25 * eyy +
            c55 * two * exz + c45 * two * eyz + c35 * ezz;
        sxy = c16 * exx + c66 * two * exy + c26 * eyy +
            c56 * two * exz + c46 * two * eyz + c36 * ezz;
    }
};

/// kernels::ViscoElastic. args(): buffers scale_k, scale_m, xkappa, xmu, Dfac_k,
/// Dfac_m, att_eps, att_eps_rhs, mem_coef, c21; params the extents of the first
/// nine (2,2,2,2,3,3,4,4,2 words), is_rk, the extents of c21 (3), anisotropy.
/// compute_stress advances att_eps (Newmark): call once per point per step.
struct ViscoElastic {
    device const float *scale_k; uint scale_k_e1;
    device const float *scale_m; uint scale_m_e1;
    device const float *xkappa; uint xkappa_e1;
    device const float *xmu; uint xmu_e1;
    device const float *Dfac_k; uint Dfac_k_e1, Dfac_k_e2;
    device const float *Dfac_m; uint Dfac_m_e1, Dfac_m_e2;
    device float *att_eps; uint att_eps_e1, att_eps_e2, att_eps_e3;
    device float *att_eps_rhs; uint att_eps_rhs_e1, att_eps_rhs_e2, att_eps_rhs_e3;
    device const float *mem_coef; uint mem_coef_e1;
    bool is_rk;
    device const float *c21; uint c21_e1, c21_e2;
    bool anisotropy;

    void step_memory(int ispec, int p, int q,
                     float exx, float eyy, float ezz,
                     float eyz, float exz, float exy,
                     thread float &mxx, thread float &myy, thread float &mzz,
                     thread float &myz, thread float &mxz, thread float &mxy) const
    {
        if(!is_rk) {
            // Newmark: att_eps stores the shifted b = att + r s
            const float c0 = mem_coef[p * mem_coef_e1], c1 = mem_coef[p * mem_coef_e1 + 1], c2 = mem_coef[p * mem_coef_e1 + 2];
            const float r = c1 / c0;

            mxx = c0 * att_eps[((ispec * att_eps_e1 + p) * att_eps_e2) * att_eps_e3 + q] + c2 * exx;
            myy = c0 * att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 1) * att_eps_e3 + q] + c2 * eyy;
            mzz = c0 * att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 2) * att_eps_e3 + q] + c2 * ezz;
            myz = c0 * att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 3) * att_eps_e3 + q] + c2 * eyz;
            mxz = c0 * att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 4) * att_eps_e3 + q] + c2 * exz;
            mxy = c0 * att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 5) * att_eps_e3 + q] + c2 * exy;

            att_eps[((ispec * att_eps_e1 + p) * att_eps_e2) * att_eps_e3 + q] = mxx + r * exx;
            att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 1) * att_eps_e3 + q] = myy + r * eyy;
            att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 2) * att_eps_e3 + q] = mzz + r * ezz;
            att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 3) * att_eps_e3 + q] = myz + r * eyz;
            att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 4) * att_eps_e3 + q] = mxz + r * exz;
            att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 5) * att_eps_e3 + q] = mxy + r * exy;
        }
        else {
            // RK: att_eps is att; only its derivative is produced here
            const float w = mem_coef[p * mem_coef_e1];

            mxx = att_eps[((ispec * att_eps_e1 + p) * att_eps_e2) * att_eps_e3 + q];
            myy = att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 1) * att_eps_e3 + q];
            mzz = att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 2) * att_eps_e3 + q];
            myz = att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 3) * att_eps_e3 + q];
            mxz = att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 4) * att_eps_e3 + q];
            mxy = att_eps[((ispec * att_eps_e1 + p) * att_eps_e2 + 5) * att_eps_e3 + q];

            att_eps_rhs[((ispec * att_eps_rhs_e1 + p) * att_eps_rhs_e2) * att_eps_rhs_e3 + q] = -w * mxx + exx;
            att_eps_rhs[((ispec * att_eps_rhs_e1 + p) * att_eps_rhs_e2 + 1) * att_eps_rhs_e3 + q] = -w * myy + eyy;
            att_eps_rhs[((ispec * att_eps_rhs_e1 + p) * att_eps_rhs_e2 + 2) * att_eps_rhs_e3 + q] = -w * mzz + ezz;
            att_eps_rhs[((ispec * att_eps_rhs_e1 + p) * att_eps_rhs_e2 + 3) * att_eps_rhs_e3 + q] = -w * myz + eyz;
            att_eps_rhs[((ispec * att_eps_rhs_e1 + p) * att_eps_rhs_e2 + 4) * att_eps_rhs_e3 + q] = -w * mxz + exz;
            att_eps_rhs[((ispec * att_eps_rhs_e1 + p) * att_eps_rhs_e2 + 5) * att_eps_rhs_e3 + q] = -w * mxy + exy;
        }
    }

    void compute_stress(int ispec, int q,
                        float exx, float eyy, float ezz,
                        float eyz, float exz, float exy,
                        thread float &sxx, thread float &syy, thread float &szz,
                        thread float &syz, thread float &sxz, thread float &sxy) const
    {
        if(this->anisotropy) {
            this->compute_stress_aniso(ispec,q,exx,eyy,ezz,eyz,exz,exy,
                                       sxx,syy,szz,syz,sxz,sxy);
        }
        else {
            this->compute_stress_iso(ispec,q,exx,eyy,ezz,eyz,exz,exy,
                                     sxx,syy,szz,syz,sxz,sxy);
        }
    }

    void compute_stress_iso(int ispec, int q,
                            float exx, float eyy, float ezz,
                            float eyz, float exz, float exy,
                            thread float &sxx, thread float &syy, thread float &szz,
                            thread float &syz, thread float &sxz, thread float &sxy) const
    {
        const float two = 2.0f;
        const float twothirds = 2.0f / 3.0f;
        const float tr = exx + eyy + ezz;

        const float sk = scale_k[ispec * scale_k_e1 + q];
        const float sm = scale_m[ispec * scale_m_e1 + q];
        const int nsls = int(Dfac_k_e1);

        {
            const float kappa_q = this->xkappa[ispec * xkappa_e1 + q];
            const float mu_q = this->xmu[ispec * xmu_e1 + q];

            float coef_iso = kappa_q * sk - twothirds * mu_q * sm;
            float coef_shr = two * mu_q * sm;

            float term_tr = coef_iso * tr;
            sxx = term_tr + coef_shr * exx;
            syy = term_tr + coef_shr * eyy;
            szz = term_tr + coef_shr * ezz;
            syz = coef_shr * eyz;
            sxz = coef_shr * exz;
            sxy = coef_shr * exy;

            for(int p = 0; p < nsls; p++) {
                const float sk_p = Dfac_k[(ispec * Dfac_k_e1 + p) * Dfac_k_e2 + q];
                const float sm_p = Dfac_m[(ispec * Dfac_m_e1 + p) * Dfac_m_e2 + q];

                float mxx, myy, mzz, myz, mxz, mxy;
                this->step_memory(ispec,p,q,exx,eyy,ezz,eyz,exz,exy,mxx,myy,mzz,myz,mxz,mxy);
                const float m_tr = mxx + myy + mzz;

                coef_iso = kappa_q * sk_p - twothirds * mu_q * sm_p;
                coef_shr = two * mu_q * sm_p;

                term_tr = coef_iso * m_tr;
                sxx += term_tr + coef_shr * mxx;
                syy += term_tr + coef_shr * myy;
                szz += term_tr + coef_shr * mzz;
                syz += coef_shr * myz;
                sxz += coef_shr * mxz;
                sxy += coef_shr * mxy;
            }
        }
    }

    void compute_stress_aniso(int ispec, int q,
                              float exx, float eyy, float ezz,
                              float eyz, float exz, float exy,
                              thread float &sxx, thread float &syy, thread float &szz,
                              thread float &syz, thread float &sxz, thread float &sxy) const
    {
        const float two = 2.0f;
        const float third = 1.0f / 3.0f;
        const float tr = exx + eyy + ezz;

        const float sk = scale_k[ispec * scale_k_e1 + q];
        const float sm = scale_m[ispec * scale_m_e1 + q];
        const int nsls = int(Dfac_k_e1);

        const float c11 = c21[(ispec * c21_e1) * c21_e2 + q], c12 = c21[(ispec * c21_e1 + 1) * c21_e2 + q], c13 = c21[(ispec * c21_e1 + 2) * c21_e2 + q];
        const float c14 = c21[(ispec * c21_e1 + 3) * c21_e2 + q], c15 = c21[(ispec * c21_e1 + 4) * c21_e2 + q], c16 = c21[(ispec * c21_e1 + 5) * c21_e2 + q];
        const float c22 = c21[(ispec * c21_e1 + 6) * c21_e2 + q], c23 = c21[(ispec * c21_e1 + 7) * c21_e2 + q], c24 = c21[(ispec * c21_e1 + 8) * c21_e2 + q];
        const float c25 = c21[(ispec * c21_e1 + 9) * c21_e2 + q], c26 = c21[(ispec * c21_e1 + 10) * c21_e2 + q], c33 = c21[(ispec * c21_e1 + 11) * c21_e2 + q];
        const float c34 = c21[(ispec * c21_e1 + 12) * c21_e2 + q], c35 = c21[(ispec * c21_e1 + 13) * c21_e2 + q], c36 = c21[(ispec * c21_e1 + 14) * c21_e2 + q];
        const float c44 = c21[(ispec * c21_e1 + 15) * c21_e2 + q], c45 = c21[(ispec * c21_e1 + 16) * c21_e2 + q], c46 = c21[(ispec * c21_e1 + 17) * c21_e2 + q];
        const float c55 = c21[(ispec * c21_e1 + 18) * c21_e2 + q], c56 = c21[(ispec * c21_e1 + 19) * c21_e2 + q], c66 = c21[(ispec * c21_e1 + 20) * c21_e2 + q];

        const float Ebar  = (c11 + c22 + c33) * third;
        const float mubar = (c44 + c55 + c66) * third;
        const float Kbar  = Ebar - (4.0f / 3.0f) * mubar;

        // engineering shear strains
        const float gyz = two * eyz, gxz = two * exz, gxy = two * exy;

        // purely elastic remainder
        sxx = (c11 - Ebar) * exx + (c12 - Ebar + two*mubar) * eyy + (c13 - Ebar + two*mubar) * ezz
            + c14 * gyz + c15 * gxz + c16 * gxy;
        syy = (c12 - Ebar + two*mubar) * exx + (c22 - Ebar) * eyy + (c23 - Ebar + two*mubar) * ezz
            + c24 * gyz + c25 * gxz + c26 * gxy;
        szz = (c13 - Ebar + two*mubar) * exx + (c23 - Ebar + two*mubar) * eyy + (c33 - Ebar) * ezz
            + c34 * gyz + c35 * gxz + c36 * gxy;
        syz = c14 * exx + c24 * eyy + c34 * ezz + c45 * gxz + c46 * gxy;
        sxz = c15 * exx + c25 * eyy + c35 * ezz + c45 * gyz + c56 * gxy;
        sxy = c16 * exx + c26 * eyy + c36 * ezz + c46 * gyz + c56 * gxz;

        // instantaneous (unrelaxed) part of Kbar M1 and mubar M2
        {
            const float tk = Kbar * sk * tr;
            const float ts = two * mubar * sm;
            sxx += tk + ts * (exx - tr * third);
            syy += tk + ts * (eyy - tr * third);
            szz += tk + ts * (ezz - tr * third);
            syz += c44 * sm * gyz;
            sxz += c55 * sm * gxz;
            sxy += c66 * sm * gxy;
        }

        // memory-variable part, one mechanism at a time
        for(int p = 0; p < nsls; p++) {
            const float sk_p = Dfac_k[(ispec * Dfac_k_e1 + p) * Dfac_k_e2 + q];
            const float sm_p = Dfac_m[(ispec * Dfac_m_e1 + p) * Dfac_m_e2 + q];

            float mxx, myy, mzz, myz, mxz, mxy;
            this->step_memory(ispec,p,q,exx,eyy,ezz,eyz,exz,exy,mxx,myy,mzz,myz,mxz,mxy);
            const float m_tr = mxx + myy + mzz;

            const float tk = Kbar * sk_p * m_tr;
            const float ts = two * mubar * sm_p;
            sxx += tk + ts * (mxx - m_tr * third);
            syy += tk + ts * (myy - m_tr * third);
            szz += tk + ts * (mzz - m_tr * third);
            syz += c44 * sm_p * two * myz;
            sxz += c55 * sm_p * two * mxz;
            sxy += c66 * sm_p * two * mxy;
        }
    }
};

} // namespace wsem


#else // !__METAL_VERSION__: the C++ side of the launchers

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "tensor.hpp"
#include "constants.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"   // mpi::abort, for the launchers not ported to Metal

namespace WaveSem3D
{

namespace gpu
{

// as in kernels/gpu/common.cuh
constexpr int WAVESEM_BLOCK = 256;

/** @brief number of blocks needed to cover n work items at the given block size */
inline unsigned int grid_size(int n, int block = WAVESEM_BLOCK)
{
    return static_cast<unsigned int>((n + block - 1) / block);
}

// as in share/gpu/utils.cuh: WSEM_WARP_SIZE = 32, the Apple SIMD-group width,
// checked against threadExecutionWidth by resource_metal.cpp
#ifndef WSEM_WARP_SIZE
#error "WSEM_WARP_SIZE is undefined: it is set by CMake (32 for METAL)"
#endif
constexpr int warp_size = WSEM_WARP_SIZE;
constexpr int max_block_threads = 1024;
constexpr int max_block_warps   = max_block_threads / warp_size;

namespace metal
{

/// tag of a template argument in an MSL kernel name: float f, double d, a
/// constitutive model its `name`
template <typename T>
const char* type_tag()
{
    if constexpr (std::is_same_v<T, float>)       return "f";
    else if constexpr (std::is_same_v<T, double>) return "d";
    else                                          return T::name;
}

/// the MSL name of k<T...>: k plus "_" and the tag of each type, as in its
/// [[host_name("...")]], e.g. reduceAbsMax_f, compute_internal_force_from_strain_el_kernel_ViscoElastic
template <typename... T>
std::string kernel_name(const char *k)
{
    std::string s = k;
    ((s += '_', s += type_tag<T>()), ...);
    return s;
}

/// rank of a View argument, 0 for anything else
template <typename T> struct view_rank : std::integral_constant<std::size_t, 0> {};
template <typename T, std::size_t R>
struct view_rank<View<T,R>> : std::integral_constant<std::size_t, R> {};

/// a struct passed by value (a constitutive model) that lists its members
/// through `args()`, a std::tie of them in declaration order
template <typename T, typename = void> struct has_args : std::false_type {};
template <typename T>
struct has_args<T, std::void_t<decltype(std::declval<const T&>().args())>> : std::true_type {};

/**
 * @brief one launch of the MSL kernel `name`, the counterpart of
 *        name<<<grid, block, shmem, stream>>>(args...):
 *
 *     gpu::metal::launch("k", grid, block, shmem)(args...);
 *
 * The arguments are the CUDA launch's, in its order. A View<T,R> or a pointer
 * takes the next buffer slot; a View also appends its R extents to the params.
 * A scalar is appended to the params. Every param is one 4-byte word (int,
 * unsigned, float; bool and char widened to int), and the params block goes into
 * the slot after the last buffer. A struct with `args()` (the constitutive
 * models) is expanded in place, member by member. Any other argument (another
 * struct by value, a double, a 64-bit integer) does not compile. grid and block
 * are 1-D; both stream ids are the one Metal queue, so there is no stream.
 */
struct launch
{
    std::string name;
    int grid, block;
    std::size_t shmem;

    launch(std::string name_, int grid_, int block_, std::size_t shmem_)
        : name(std::move(name_)), grid(grid_), block(block_), shmem(shmem_) {}

    template <typename... Args>
    void operator()(const Args &...args) const
    {
        constexpr std::size_t nwords = (words<Args>() + ... + std::size_t(0));
        std::uint32_t params[nwords > 0 ? nwords : 1];
        int slot = 0;
        std::size_t w = 0;
        (put(args, slot, params, w), ...);
        if(nwords > 0) bind_params(params, nwords * sizeof(std::uint32_t), slot);
        dispatch(name.c_str(), grid, block, shmem);
    }

private:
    template <typename T>
    static constexpr std::size_t words()
    {
        if constexpr (has_args<T>::value)
            return members_words(static_cast<decltype(std::declval<const T&>().args())*>(nullptr));
        else if constexpr (view_rank<T>::value > 0) return view_rank<T>::value;
        else if constexpr (std::is_pointer_v<T>) return 0;
        else return 1;
    }

    template <typename... M>
    static constexpr std::size_t members_words(std::tuple<M...>*)
    {
        return (words<std::decay_t<M>>() + ... + std::size_t(0));
    }

    template <typename T>
    void put(const T &a, int &slot, std::uint32_t *params, std::size_t &w) const
    {
        if constexpr (has_args<T>::value) {
            std::apply([&](const auto &...m) { (put(m, slot, params, w), ...); }, a.args());
        }
        else if constexpr (view_rank<T>::value > 0) {
            bind_buffer(a.data_handle(), slot++);
            for(std::size_t r = 0; r < view_rank<T>::value; ++r) {
                const std::size_t e = a.extent(r);
                if(e > UINT32_MAX) {
                    std::fprintf(stderr, "%s: extent %zu does not fit a 32-bit kernel parameter\n",
                                 name.c_str(), e);
                    std::abort();
                }
                params[w++] = static_cast<std::uint32_t>(e);
            }
        }
        else if constexpr (std::is_pointer_v<T>) {
            bind_buffer(a, slot++);
        }
        else {
            static_assert(std::is_arithmetic_v<T> || std::is_enum_v<T>,
                          "gpu::metal::launch: a kernel argument must be a View, a pointer or a "
                          "4-byte scalar; a struct by value has no Metal binding");
            static_assert(!(std::is_arithmetic_v<T> || std::is_enum_v<T>) ||
                          sizeof(T) <= sizeof(std::uint32_t),
                          "gpu::metal::launch: a scalar kernel argument must be a 4-byte word "
                          "(int, unsigned, float); no double, no 64-bit integer");
            if constexpr (sizeof(T) < sizeof(std::uint32_t)) {
                const std::int32_t v = static_cast<std::int32_t>(a);   // bool, char
                std::memcpy(&params[w++], &v, sizeof v);
            }
            else {
                std::memcpy(&params[w++], &a, sizeof a);
            }
        }
    }
};

} // namespace metal

} // namespace gpu
} // namespace WaveSem3D

#endif // __METAL_VERSION__

#endif
