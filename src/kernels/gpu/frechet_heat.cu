#include "tensor.hpp"
#include "numerical.hpp"
#include "constants.hpp"
#include "kernels/gpu/common.cuh"        // gpu::NGLL3PAD
// libgll.hpp BEFORE mxm.cuh: mxm.cuh uses libgll::NGLL but does not include it
#include "share/quadrature/libgll.hpp"   // libgll::d_hprime
#include "kernels/gpu/mxm.cuh"           // detail::compute_dchidxi_single

// Device implementations of the thermal sensitivity kernels; each mirrors its
// host loop in src/kernels/frechet_heat.cpp, whose header documents the formulas
// and shapes. One block per element, NGLL3PAD threads, of which the first NGLLEM
// do the work. Every (element, point) is written by one thread, so no atomics.

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
using gpu::NGLL3PAD;
constexpr int NGLL2 = NGLL * NGLL;

namespace {

/** @brief K_h and K_k of one element; the two gradients through shared memory */
__global__ void heat_kl_kernel(
    Real w,
    View<const Real,1> b_theta,
    View<const Real,1> a_theta,
    View<const Real,1> a_rate,
    View<const int,2> conn,
    View<const Real,4> jacomat,
    View<const Real,2> cvxrho,
    View<const Real,3> kappa_T,
    const Real* __restrict hprime,
    int ielem_start,
    View<Real,2> h_kl,
    View<Real,3> k_kl)
{
    extern __shared__ Real shmem[];
    auto sh_b = ViewFixed<Real, NGLL3PAD>(shmem);
    auto sh_a = ViewFixed<Real, NGLL3PAD>(shmem + sh_b.size());
    auto sh_h = ViewFixed<Real, NGLL, NGLL>(shmem + 2 * sh_b.size());

    const int ielem = blockIdx.x + ielem_start;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const int inode = conn(ielem, igll3);
    sh_b(q) = (q < NGLLEM) ? b_theta(inode) : Real(0);
    sh_a(q) = (q < NGLLEM) ? a_theta(inode) : Real(0);
    if(q < NGLL2) {
        const int r = q / NGLL, s = q % NGLL;
        sh_h(r,s) = hprime[r * NGLL + s];
    }
    __syncthreads();

    Real db[NDIM], da[NDIM];
    for(int c = 0; c < NDIM; ++c) {
        detail::compute_dchidxi_single(sh_b.data_handle(), sh_h.data_handle(), i, j, k, c, db[c]);
        detail::compute_dchidxi_single(sh_a.data_handle(), sh_h.data_handle(), i, j, k, c, da[c]);
    }
    if(q >= NGLLEM) return;

    h_kl(ielem, q) += -w * cvxrho(ielem, q) * b_theta(inode) * a_rate(inode);
    for(int d = 0; d < NDIM; ++d) {
        const Real gb = db[0] * jacomat(ielem,0,d,q) + db[1] * jacomat(ielem,1,d,q) +
                        db[2] * jacomat(ielem,2,d,q);
        const Real ga = da[0] * jacomat(ielem,0,d,q) + da[1] * jacomat(ielem,1,d,q) +
                        da[2] * jacomat(ielem,2,d,q);
        k_kl(ielem, d, q) += -w * kappa_T(ielem, d, q) * gb * ga;
    }
}

/** @brief solid K_alpha, also into the solid K_kappa */
__global__ void thermo_solid_kl_kernel(
    Real w,
    View<const Real,3> b_strain,
    View<const Real,3> a_strain,
    View<const Real,1> b_theta,
    View<const Real,1> a_rate,
    View<const int,2> conn_theta,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real T0, int offset,
    View<Real,2> alpha_kl,
    View<Real,2> kappa_kl)
{
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;
    const int ispec = blockIdx.x;
    const int ielem = ispec + offset;

    const int inode = conn_theta(ielem, q);
    const Real b_div = b_strain(ispec,0,q) + b_strain(ispec,1,q) + b_strain(ispec,2,q);
    const Real a_div = a_strain(ispec,0,q) + a_strain(ispec,1,q) + a_strain(ispec,2,q);
    const Real gamma = 3 * kappa(ispec, q) * alpha_T(ielem, q);
    const Real K = w * gamma * (b_theta(inode) * a_div - T0 * a_rate(inode) * b_div);
    alpha_kl(ielem, q) += K;
    kappa_kl(ispec, q) += K;
}

/** @brief fluid K_alpha, and the thermal part of the fluid K_kappa (stored as -K) */
__global__ void thermo_fluid_kl_kernel(
    Real w,
    View<const Real,1> b_ddchi,
    View<const Real,1> a_chi,
    View<const int,2> conn_chi,
    View<const Real,1> b_theta,
    View<const Real,1> a_rate,
    View<const int,2> conn_theta,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real T0, int offset,
    View<Real,2> alpha_kl,
    View<Real,2> kappa_kl)
{
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;
    const int ispec = blockIdx.x;
    const int ielem = ispec + offset;

    const int ix = conn_chi(ispec, q), it = conn_theta(ielem, q);
    const Real a = alpha_T(ielem, q), k = kappa(ispec, q);
    const Real gamma = 3 * k * a;
    const Real th = b_theta(it), rate = a_rate(it);
    alpha_kl(ielem, q) += w * (-3 * a * th * a_chi(ix)
                               - 3 * a * T0 * (2 * gamma * th + b_ddchi(ix)) * rate);
    kappa_kl(ispec, q) += w * 9 * a * a * k * T0 * th * rate;
}

} // namespace


void compute_heat_kl_gpu(
    Real w, View<const Real,1> b_theta, View<const Real,1> a_theta,
    View<const Real,1> a_rate, View<const int,2> conn, View<const Real,4> jacomat,
    View<const Real,2> cvxrho, View<const Real,3> kappa_T,
    int ielem_start, int nelem, View<Real,2> h_kl, View<Real,3> k_kl)
{
    if(nelem <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const size_t shmem = (2 * NGLL3PAD + NGLL2) * sizeof(Real);
    heat_kl_kernel<<<nelem, NGLL3PAD, shmem, stream>>>(
        w, b_theta, a_theta, a_rate, conn, jacomat, cvxrho, kappa_T,
        libgll::d_hprime.data_handle(), ielem_start, h_kl, k_kl);
}

void compute_thermo_solid_kl_gpu(
    Real w, View<const Real,3> b_strain, View<const Real,3> a_strain,
    View<const Real,1> b_theta, View<const Real,1> a_rate, View<const int,2> conn_theta,
    View<const Real,2> kappa, View<const Real,2> alpha_T, Real T0,
    int nspec, int offset, View<Real,2> alpha_kl, View<Real,2> kappa_kl)
{
    if(nspec <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    thermo_solid_kl_kernel<<<nspec, NGLL3PAD, 0, stream>>>(
        w, b_strain, a_strain, b_theta, a_rate, conn_theta, kappa, alpha_T,
        T0, offset, alpha_kl, kappa_kl);
}

void compute_thermo_fluid_kl_gpu(
    Real w, View<const Real,1> b_ddchi, View<const Real,1> a_chi, View<const int,2> conn_chi,
    View<const Real,1> b_theta, View<const Real,1> a_rate, View<const int,2> conn_theta,
    View<const Real,2> kappa, View<const Real,2> alpha_T, Real T0,
    int nspec, int offset, View<Real,2> alpha_kl, View<Real,2> kappa_kl)
{
    if(nspec <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    thermo_fluid_kl_kernel<<<nspec, NGLL3PAD, 0, stream>>>(
        w, b_ddchi, a_chi, conn_chi, b_theta, a_rate, conn_theta, kappa, alpha_T,
        T0, offset, alpha_kl, kappa_kl);
}

} // namespace kernels
} // namespace WaveSem3D
