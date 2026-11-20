#include "constants.hpp"
#include "tensor.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D {

namespace kernels {

using constants::NGLLEM;
using constants::NDIM;
using gpu::NGLL3PAD;

namespace {

// One GPU block handles one element; blockDim.x == gpu::NGLL3PAD threads, of
// which only the first NGLLEM participate. See frechet_ac.cpp for the parameters.

/** @brief density kernel, one block per element and one thread per GLL point */
__global__ void compute_rho_kl_ac_kernel(
    Real dt,
    View<const Real,3> b_displ,
    View<const Real,3> a_accel,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    Real s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_displ(ispec, d, q) * a_accel(ispec, d, q);
    }
    rho_kl(ispec, q) += -dt * xrho(ispec, q) * s;
}

/** @brief pseudo-Hessian kernel, one block per element and one thread per GLL point */
__global__ void compute_hess_kl_ac_kernel(
    Real dt,
    View<const Real,3> b_accel,
    View<const Real,3> a_accel,
    View<Real,2> hess_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    Real s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_accel(ispec, d, q) * a_accel(ispec, d, q);
    }
    hess_kl(ispec, q) += s * dt;
}

/** @brief bulk-modulus kernel, one block per element and one thread per GLL point */
__global__ void compute_noatt_kl_ac_kernel(
    Real dt,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<Real,2> kappa_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    const int inode = conn(ispec, q);
    kappa_kl(ispec, q) += -dt * b_chi(inode) * a_ddchi(inode) / xkappa(ispec, q);
}

/** @brief attenuating kappa and Q kernels, one block per element and one thread per GLL point */
__global__ void compute_att_kl_ac_kernel(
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
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    const int inode = conn(ispec, q);
    Real s = scale_kappa(ispec, q) * a_ddchi(inode);
    Real s_dqi = scale_kappa_dqi(ispec, q) * a_ddchi(inode);
    for (int p = 0; p < NSLS; ++p) {
        s += Dfac_k(ispec, p, q) * a_att_ddchi(ispec, p, q);
        s_dqi += Dfac_k_dqi(ispec, p, q) * a_att_ddchi(ispec, p, q);
    }
    const Real w = -dt * b_chi(inode) / xkappa(ispec, q);
    kappa_kl(ispec, q) += w * s;
    Qk_kl(ispec, q) += w * s_dqi;
}

} // namespace

void compute_rho_kl_ac_gpu(
    Real dt,
    View<const Real,3> b_displ,
    View<const Real,3> a_accel,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
{
    const int nspec = static_cast<int>(rho_kl.extent(0));
    if (nspec <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_rho_kl_ac_kernel<<<nspec, NGLL3PAD, 0, stream>>>(dt, b_displ, a_accel, xrho, rho_kl);
}

void compute_hess_kl_ac_gpu(
    Real dt,
    View<const Real,3> b_accel,
    View<const Real,3> a_accel,
    View<Real,2> hess_kl)
{
    const int nspec = static_cast<int>(hess_kl.extent(0));
    if (nspec <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_hess_kl_ac_kernel<<<nspec, NGLL3PAD, 0, stream>>>(dt, b_accel, a_accel, hess_kl);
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

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_noatt_kl_ac_kernel<<<nspec, NGLL3PAD, 0, stream>>>(dt, b_chi, a_ddchi, conn, xkappa, kappa_kl);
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

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    compute_att_kl_ac_kernel<<<nspec, NGLL3PAD, 0, stream>>>(
        dt, NSLS, b_chi, a_ddchi, a_att_ddchi, conn, xkappa,
        scale_kappa, scale_kappa_dqi, Dfac_k, Dfac_k_dqi, kappa_kl, Qk_kl);
}

} // namespace kernels
} // namespace WaveSem3D
