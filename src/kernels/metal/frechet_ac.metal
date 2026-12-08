// Metal counterpart of kernels/gpu/frechet_ac.cu (gpu-portability plan 4.10):
// the MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal
// launchers (C++ compiler, -x c++), line for line with the CUDA ones.
// One threadgroup per element, NGLL3PAD threads, of which the first NGLLEM work.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// params of compute_rho_kl_ac_kernel, in launcher order: dt, b_displ(3),
/// a_accel(3), xrho(2), rho_kl(2) extents
struct rho_kl_ac_params {
    float dt;
    uint b_displ_e0, b_displ_e1, b_displ_e2;
    uint a_accel_e0, a_accel_e1, a_accel_e2;
    uint xrho_e0, xrho_e1;
    uint rho_kl_e0, rho_kl_e1;
};

/** @brief density kernel, one threadgroup per element and one thread per GLL point */
[[kernel]] void compute_rho_kl_ac_kernel(
    device const float *b_displ_p [[buffer(0)]],
    device const float *a_accel_p [[buffer(1)]],
    device const float *xrho_p    [[buffer(2)]],
    device float       *rho_kl_p  [[buffer(3)]],
    constant rho_kl_ac_params &p  [[buffer(4)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *b_displ = b_displ_p;
    const uint b_displ_e1 = p.b_displ_e1, b_displ_e2 = p.b_displ_e2;
    device const float *a_accel = a_accel_p;
    const uint a_accel_e1 = p.a_accel_e1, a_accel_e2 = p.a_accel_e2;
    device const float *xrho = xrho_p;
    const uint xrho_e1 = p.xrho_e1;
    device float *rho_kl = rho_kl_p;
    const uint rho_kl_e1 = p.rho_kl_e1;

    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;

    float s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_displ[(ispec * b_displ_e1 + d) * b_displ_e2 + q] * a_accel[(ispec * a_accel_e1 + d) * a_accel_e2 + q];
    }
    rho_kl[ispec * rho_kl_e1 + q] += -p.dt * xrho[ispec * xrho_e1 + q] * s;
}

/// params of compute_hess_kl_ac_kernel, in launcher order: dt, b_accel(3),
/// a_accel(3), hess_kl(2) extents
struct hess_kl_ac_params {
    float dt;
    uint b_accel_e0, b_accel_e1, b_accel_e2;
    uint a_accel_e0, a_accel_e1, a_accel_e2;
    uint hess_kl_e0, hess_kl_e1;
};

/** @brief pseudo-Hessian kernel, one threadgroup per element and one thread per GLL point */
[[kernel]] void compute_hess_kl_ac_kernel(
    device const float *b_accel_p [[buffer(0)]],
    device const float *a_accel_p [[buffer(1)]],
    device float       *hess_kl_p [[buffer(2)]],
    constant hess_kl_ac_params &p [[buffer(3)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *b_accel = b_accel_p;
    const uint b_accel_e1 = p.b_accel_e1, b_accel_e2 = p.b_accel_e2;
    device const float *a_accel = a_accel_p;
    const uint a_accel_e1 = p.a_accel_e1, a_accel_e2 = p.a_accel_e2;
    device float *hess_kl = hess_kl_p;
    const uint hess_kl_e1 = p.hess_kl_e1;

    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;

    float s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_accel[(ispec * b_accel_e1 + d) * b_accel_e2 + q] * a_accel[(ispec * a_accel_e1 + d) * a_accel_e2 + q];
    }
    hess_kl[ispec * hess_kl_e1 + q] += s * p.dt;
}

/// params of compute_noatt_kl_ac_kernel, in launcher order: dt, b_chi(1),
/// a_ddchi(1), conn(2), xkappa(2), kappa_kl(2) extents
struct noatt_kl_ac_params {
    float dt;
    uint b_chi_e0;
    uint a_ddchi_e0;
    uint conn_e0, conn_e1;
    uint xkappa_e0, xkappa_e1;
    uint kappa_kl_e0, kappa_kl_e1;
};

/** @brief bulk-modulus kernel, one threadgroup per element and one thread per GLL point */
[[kernel]] void compute_noatt_kl_ac_kernel(
    device const float *b_chi_p    [[buffer(0)]],
    device const float *a_ddchi_p  [[buffer(1)]],
    device const int   *conn_p     [[buffer(2)]],
    device const float *xkappa_p   [[buffer(3)]],
    device float       *kappa_kl_p [[buffer(4)]],
    constant noatt_kl_ac_params &p [[buffer(5)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *b_chi = b_chi_p;
    device const float *a_ddchi = a_ddchi_p;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *xkappa = xkappa_p;
    const uint xkappa_e1 = p.xkappa_e1;
    device float *kappa_kl = kappa_kl_p;
    const uint kappa_kl_e1 = p.kappa_kl_e1;

    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;

    const int inode = conn[ispec * conn_e1 + q];
    kappa_kl[ispec * kappa_kl_e1 + q] += -p.dt * b_chi[inode] * a_ddchi[inode] / xkappa[ispec * xkappa_e1 + q];
}

/// params of compute_att_kl_ac_kernel, in launcher order: dt, NSLS, b_chi(1),
/// a_ddchi(1), a_att_ddchi(3), conn(2), xkappa(2), scale_kappa(2),
/// scale_kappa_dqi(2), Dfac_k(3), Dfac_k_dqi(3), kappa_kl(2), Qk_kl(2) extents
struct att_kl_ac_params {
    float dt;
    int NSLS;
    uint b_chi_e0;
    uint a_ddchi_e0;
    uint a_att_ddchi_e0, a_att_ddchi_e1, a_att_ddchi_e2;
    uint conn_e0, conn_e1;
    uint xkappa_e0, xkappa_e1;
    uint scale_kappa_e0, scale_kappa_e1;
    uint scale_kappa_dqi_e0, scale_kappa_dqi_e1;
    uint Dfac_k_e0, Dfac_k_e1, Dfac_k_e2;
    uint Dfac_k_dqi_e0, Dfac_k_dqi_e1, Dfac_k_dqi_e2;
    uint kappa_kl_e0, kappa_kl_e1;
    uint Qk_kl_e0, Qk_kl_e1;
};

/** @brief attenuating kappa and Q kernels, one threadgroup per element and one thread per GLL point */
[[kernel]] void compute_att_kl_ac_kernel(
    device const float *b_chi_p           [[buffer(0)]],
    device const float *a_ddchi_p         [[buffer(1)]],
    device const float *a_att_ddchi_p     [[buffer(2)]],
    device const int   *conn_p            [[buffer(3)]],
    device const float *xkappa_p          [[buffer(4)]],
    device const float *scale_kappa_p     [[buffer(5)]],
    device const float *scale_kappa_dqi_p [[buffer(6)]],
    device const float *Dfac_k_p          [[buffer(7)]],
    device const float *Dfac_k_dqi_p      [[buffer(8)]],
    device float       *kappa_kl_p        [[buffer(9)]],
    device float       *Qk_kl_p           [[buffer(10)]],
    constant att_kl_ac_params &p          [[buffer(11)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *b_chi = b_chi_p;
    device const float *a_ddchi = a_ddchi_p;
    device const float *a_att_ddchi = a_att_ddchi_p;
    const uint a_att_ddchi_e1 = p.a_att_ddchi_e1, a_att_ddchi_e2 = p.a_att_ddchi_e2;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *xkappa = xkappa_p;
    const uint xkappa_e1 = p.xkappa_e1;
    device const float *scale_kappa = scale_kappa_p;
    const uint scale_kappa_e1 = p.scale_kappa_e1;
    device const float *scale_kappa_dqi = scale_kappa_dqi_p;
    const uint scale_kappa_dqi_e1 = p.scale_kappa_dqi_e1;
    device const float *Dfac_k = Dfac_k_p;
    const uint Dfac_k_e1 = p.Dfac_k_e1, Dfac_k_e2 = p.Dfac_k_e2;
    device const float *Dfac_k_dqi = Dfac_k_dqi_p;
    const uint Dfac_k_dqi_e1 = p.Dfac_k_dqi_e1, Dfac_k_dqi_e2 = p.Dfac_k_dqi_e2;
    device float *kappa_kl = kappa_kl_p;
    const uint kappa_kl_e1 = p.kappa_kl_e1;
    device float *Qk_kl = Qk_kl_p;
    const uint Qk_kl_e1 = p.Qk_kl_e1;

    const int q = threadIdx_x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx_x;

    const int inode = conn[ispec * conn_e1 + q];
    float s = scale_kappa[ispec * scale_kappa_e1 + q] * a_ddchi[inode];
    float s_dqi = scale_kappa_dqi[ispec * scale_kappa_dqi_e1 + q] * a_ddchi[inode];
    for (int ip = 0; ip < p.NSLS; ++ip) {
        const float g = a_att_ddchi[(ispec * a_att_ddchi_e1 + ip) * a_att_ddchi_e2 + q];
        s += Dfac_k[(ispec * Dfac_k_e1 + ip) * Dfac_k_e2 + q] * g;
        s_dqi += Dfac_k_dqi[(ispec * Dfac_k_dqi_e1 + ip) * Dfac_k_dqi_e2 + q] * g;
    }
    const float w = -p.dt * b_chi[inode] / xkappa[ispec * xkappa_e1 + q];
    kappa_kl[ispec * kappa_kl_e1 + q] += w * s;
    Qk_kl[ispec * Qk_kl_e1 + q] += w * s_dqi;
}

#else // the launchers

#include "kernels/metal/common.h"
#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

using gpu::NGLL3PAD;

void compute_rho_kl_ac_gpu(
    Real dt,
    View<const Real,3> b_displ,
    View<const Real,3> a_accel,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
{
    const int nspec = static_cast<int>(rho_kl.extent(0));
    if (nspec <= 0) return;

    gpu::metal::launch("compute_rho_kl_ac_kernel", nspec, NGLL3PAD, 0)(dt, b_displ, a_accel, xrho, rho_kl);
}

void compute_hess_kl_ac_gpu(
    Real dt,
    View<const Real,3> b_accel,
    View<const Real,3> a_accel,
    View<Real,2> hess_kl)
{
    const int nspec = static_cast<int>(hess_kl.extent(0));
    if (nspec <= 0) return;

    gpu::metal::launch("compute_hess_kl_ac_kernel", nspec, NGLL3PAD, 0)(dt, b_accel, a_accel, hess_kl);
}

void compute_noatt_kl_ac_gpu(
    Real dt,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<Real,2> kappa_kl)
{
    const int nspec = static_cast<int>(kappa_kl.extent(0));
    if (nspec <= 0) return;

    gpu::metal::launch("compute_noatt_kl_ac_kernel", nspec, NGLL3PAD, 0)(dt, b_chi, a_ddchi, conn, xkappa, kappa_kl);
}

void compute_att_kl_ac_gpu(
    Real dt, int NSLS,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const Real,3> a_att_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_k_dqi,
    View<Real,2> kappa_kl,
    View<Real,2> Qk_kl)
{
    const int nspec = static_cast<int>(kappa_kl.extent(0));
    if (nspec <= 0) return;

    gpu::metal::launch("compute_att_kl_ac_kernel", nspec, NGLL3PAD, 0)(
        dt, NSLS, b_chi, a_ddchi, a_att_ddchi, conn, xkappa,
        scale_kappa, scale_kappa_dqi, Dfac_k, Dfac_k_dqi, kappa_kl, Qk_kl);
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
