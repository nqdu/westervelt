// Metal counterpart of kernels/gpu/westervelt.cu (gpu-portability plan 4.10):
// the MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal
// launchers (C++ compiler, -x c++), line for line with the CUDA ones.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// params of westervelt_solve_accel_kernel, in launcher order: dt, is_rk, n
struct westervelt_solve_accel_params {
    float dt;
    int is_rk;
    int n;
};

/** @brief one node per thread, the formulas of kernels::westervelt_solve_accel() */
[[kernel]] void westervelt_solve_accel_kernel(
    device float       *ddchi    [[buffer(0)]],
    device const float *rmassinv [[buffer(1)]],
    device const float *dnl      [[buffer(2)]],
    device const float *chi      [[buffer(3)]],
    device const float *dchi     [[buffer(4)]],
    device int         *nfail    [[buffer(5)]],
    constant westervelt_solve_accel_params &p [[buffer(6)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]],
    uint gridDim_x   [[threadgroups_per_grid]])
{
    const float dt = p.dt;
    const bool is_rk = p.is_rk != 0;
    const int n = p.n;
    for(int i = blockIdx_x * blockDim_x + threadIdx_x; i < n; i += blockDim_x * gridDim_x) {
        const float d = dnl[i];
        if(d == 0.0f) {
            ddchi[i] *= rmassinv[i];
            continue;
        }

        const float m = 1.0f / rmassinv[i];
        const float P = chi[i], v = dchi[i], r = ddchi[i];
        const float rhs = r + 2.0f * d * v * v;
        const float mt = m - 2.0f * d * P;

        if(is_rk) {
            if(!(mt > 0.0f)) { atomic_add(nfail, 1); continue; }
            ddchi[i] = rhs / mt;
            continue;
        }

        const float b = mt - 2.0f * d * dt * v;
        const float disc = b * b - 4.0f * d * dt * dt * rhs;
        if(!(mt > 0.0f) || !(b > 0.0f) || !(disc > 0.0f)) {
            atomic_add(nfail, 1);
            continue;
        }
        ddchi[i] = 2.0f * rhs / (b + sqrt(disc));
    }
}

/// params of compute_nl_kl_ac_kernel, in launcher order: w, conn(2), kl(2)
/// extents, nspec, ngllem
struct nl_kl_ac_params {
    float w;
    uint conn_e0, conn_e1;
    uint kl_e0, kl_e1;
    int nspec, ngllem;
};

/** @brief one thread per (element, padded GLL point), q < NGLLEM only */
[[kernel]] void compute_nl_kl_ac_kernel(
    device const float *b_chi   [[buffer(0)]],
    device const float *a_ddchi [[buffer(1)]],
    device const int   *conn_p  [[buffer(2)]],
    device float       *kl_p    [[buffer(3)]],
    constant nl_kl_ac_params &p [[buffer(4)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const int ispec = blockIdx_x;
    const int q = threadIdx_x;
    if(ispec >= p.nspec || q >= p.ngllem) return;
    const int inode = conn_p[ispec * p.conn_e1 + q];
    const float pb = b_chi[inode];
    kl_p[ispec * p.kl_e1 + q] += p.w * a_ddchi[inode] * pb * pb;
}

#else // the launchers

#include "kernels/metal/common.h"
#include "tensor.hpp"
#include "numerical.hpp"
#include "constants.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * @brief launch westervelt_solve_accel_kernel; nfail is the caller's device
 *        counter, zeroed here and read back (one synchronisation per call)
 */
int westervelt_solve_accel_gpu(View<Real,1> ddchi,
                               View<const Real,1> rmassinv,
                               View<const Real,1> dnl,
                               View<const Real,1> chi,
                               View<const Real,1> dchi,
                               Real dt, bool is_rk,
                               View<int,1> nfail)
{
    const int n = ddchi.size();

    // a rank may hold no fluid dofs: no launch
    if(n <= 0) return 0;

    int h_nfail = 0;
    (void)gpu::memcpy_async(nfail.data_handle(), &h_nfail, sizeof(int), gpu::MemcpyKind::HostToDevice, gpu::stream_compute);

    const int blockSize = 256;
    const int numBlocks = (n + blockSize - 1) / blockSize;
    gpu::metal::launch("westervelt_solve_accel_kernel", numBlocks, blockSize, 0)(
        ddchi.data_handle(), rmassinv.data_handle(), dnl.data_handle(),
        chi.data_handle(), dchi.data_handle(), dt, is_rk, n, nfail.data_handle());

    (void)gpu::memcpy_async(&h_nfail, nfail.data_handle(), sizeof(int), gpu::MemcpyKind::DeviceToHost, gpu::stream_compute);
    (void)gpu::stream_synchronize(gpu::stream_compute);
    return h_nfail;
}

/** @brief launch compute_nl_kl_ac_kernel, one threadgroup per element */
void compute_nl_kl_ac_gpu(Real w, View<const Real,1> b_chi, View<const Real,1> a_ddchi,
                          View<const int,2> conn, View<Real,2> kl)
{
    const int nspec = kl.extent(0);
    if(nspec <= 0) return;
    const int block = static_cast<int>(kl.extent(1));     // NGLL3PAD
    gpu::metal::launch("compute_nl_kl_ac_kernel", nspec, block, 0)(
        w, b_chi.data_handle(), a_ddchi.data_handle(), conn, kl, nspec, constants::NGLLEM);
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
