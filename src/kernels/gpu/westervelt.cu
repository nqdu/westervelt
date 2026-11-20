#include "share/gpu/utils.cuh"
#include "share/gpu/gpu.hpp"
#include "tensor.hpp"
#include "numerical.hpp"
#include "constants.hpp"

namespace WaveSem3D {
namespace kernels {

namespace {

/** @brief one node per thread, the formulas of kernels::westervelt_solve_accel() */
__global__ void
westervelt_solve_accel_kernel(Real *__restrict__ ddchi,
                              const Real *__restrict__ rmassinv,
                              const Real *__restrict__ dnl,
                              const Real *__restrict__ chi,
                              const Real *__restrict__ dchi,
                              Real dt, bool is_rk, int n, int *nfail)
{
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const Real d = dnl[i];
        if(d == (Real)0.) {
            ddchi[i] *= rmassinv[i];
            continue;
        }

        const Real m = (Real)1. / rmassinv[i];
        const Real P = chi[i], v = dchi[i], r = ddchi[i];
        const Real rhs = r + (Real)2. * d * v * v;
        const Real mt = m - (Real)2. * d * P;

        if(is_rk) {
            if(!(mt > (Real)0.)) { atomicAdd(nfail, 1); continue; }
            ddchi[i] = rhs / mt;
            continue;
        }

        const Real b = mt - (Real)2. * d * dt * v;
        const Real disc = b * b - (Real)4. * d * dt * dt * rhs;
        if(!(mt > (Real)0.) || !(b > (Real)0.) || !(disc > (Real)0.)) {
            atomicAdd(nfail, 1);
            continue;
        }
        ddchi[i] = (Real)2. * rhs / (b + sqrt(disc));
    }
}

} // namespace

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
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;

    // a rank may hold no fluid dofs; gridDim.x == 0 is an invalid launch
    if(n <= 0) return 0;

    int h_nfail = 0;
    (void)gpu::memcpy_async(nfail.data_handle(), &h_nfail, sizeof(int), gpu::MemcpyKind::HostToDevice, gpu::stream_compute);

    const int blockSize = 256;
    const int numBlocks = (n + blockSize - 1) / blockSize;
    westervelt_solve_accel_kernel<<<numBlocks, blockSize, 0, stream>>>(
        ddchi.data_handle(), rmassinv.data_handle(), dnl.data_handle(),
        chi.data_handle(), dchi.data_handle(), dt, is_rk, n, nfail.data_handle());

    (void)gpu::memcpy_async(&h_nfail, nfail.data_handle(), sizeof(int), gpu::MemcpyKind::DeviceToHost, gpu::stream_compute);
    (void)gpu::stream_synchronize(gpu::stream_compute);
    return h_nfail;
}

namespace {

/** @brief one thread per (element, padded GLL point), q < NGLLEM only */
__global__ void
compute_nl_kl_ac_kernel(Real w, const Real *__restrict__ b_chi,
                        const Real *__restrict__ a_ddchi, View<const int,2> conn,
                        View<Real,2> kl, int nspec, int ngllem)
{
    const int ispec = blockIdx.x;
    const int q = threadIdx.x;
    if(ispec >= nspec || q >= ngllem) return;
    const int inode = conn(ispec, q);
    const Real p = b_chi[inode];
    kl(ispec, q) += w * a_ddchi[inode] * p * p;
}

} // namespace

/** @brief launch compute_nl_kl_ac_kernel, one block per element */
void compute_nl_kl_ac_gpu(Real w, View<const Real,1> b_chi, View<const Real,1> a_ddchi,
                          View<const int,2> conn, View<Real,2> kl)
{
    const int nspec = kl.extent(0);
    if(nspec <= 0) return;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;
    const int block = static_cast<int>(kl.extent(1));     // NGLL3PAD
    compute_nl_kl_ac_kernel<<<nspec, block, 0, stream>>>(
        w, b_chi.data_handle(), a_ddchi.data_handle(), conn, kl, nspec, constants::NGLLEM);
}

} // namespace kernels
} // namespace WaveSem3D
