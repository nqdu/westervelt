#include "constants.hpp"
#include "tensor.hpp"
#include "share/quadrature/libgll.hpp"
#include "kernels/gpu/common.cuh"
#include "kernels/gpu/mxm.cuh"

namespace WaveSem3D {

namespace kernels {

using constants::NDIM;
using constants::NGLL;
using constants::NGLLEM;
using gpu::NGLL3PAD;

namespace {

/**
 * @brief att = b - (c1/c0) s, one block per element, one thread per GLL point
 */
__global__ void unshift_att_memory_el_kernel(
    View<const Real,4> att_b,
    View<const Real,3> strain,
    View<const Real,2> mem_coef,
    View<Real,4> att)
{
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;
    const int ispec = blockIdx.x;
    const int nsls = static_cast<int>(att.extent(1));

    for(int p = 0; p < nsls; ++p) {
        const Real r = mem_coef(p,1) / mem_coef(p,0);
        for(int c = 0; c < 6; ++c) {
            att(ispec,p,c,q) = att_b(ispec,p,c,q) - r * strain(ispec,c,q);
        }
    }
}

/**
 * @brief ds(ispec,m,n,q) = d u_m / d x_n from the element's values staged in sh_u,
 *        the tail of compute_strain_el_kernel without the symmetrisation
 */
__device__ __forceinline__ void store_gradient(
    const Real *sh_u, const Real *sh_hp,
    View<const Real,4> jacomat, int ispec, int ielem, int q,
    View<Real,4> ds)
{
    constexpr int NGLL2 = NGLL * NGLL;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    Real dudxi[3][3];
    detail::compute_dudxi<Real>(sh_u, sh_u + NGLL3PAD, sh_u + 2 * NGLL3PAD,
                                sh_hp, i, j, k, dudxi);

    if(q >= NGLLEM) return;
    for(int m = 0; m < NDIM; ++m) {
    for(int n = 0; n < NDIM; ++n) {
        ds(ispec,m,n,q) = dudxi[m][0] * jacomat(ielem,0,n,q)
                        + dudxi[m][1] * jacomat(ielem,1,n,q)
                        + dudxi[m][2] * jacomat(ielem,2,n,q);
    }}
}

__global__ void compute_displ_grad_el_kernel(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2> conn,
    int offset,
    View<Real,4> ds,
    const Real* __restrict hprime)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;                    // [NDIM][NGLL3PAD]
    Real *sh_hp = shmem + NDIM * NGLL3PAD; // [NGLL][NGLL]

    const int ispec = blockIdx.x;
    const int q = threadIdx.x;
    if(q < NGLLEM) {
        const int inode = conn(ispec,q);
        for(int d = 0; d < NDIM; ++d) sh_u[d * NGLL3PAD + q] = displ(inode,d);
    }
    else {
        for(int d = 0; d < NDIM; ++d) sh_u[d * NGLL3PAD + q] = 0;
    }
    if(q < NGLL * NGLL) sh_hp[q] = hprime[q];
    __syncthreads();

    store_gradient(sh_u, sh_hp, jacomat, ispec, ispec + offset, q, ds);
}

__global__ void compute_displ_grad_elem_kernel(
    View<const Real,3> u,
    View<const Real,4> jacomat,
    int offset,
    View<Real,4> ds,
    const Real* __restrict hprime)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;
    Real *sh_hp = shmem + NDIM * NGLL3PAD;

    const int ispec = blockIdx.x;
    const int q = threadIdx.x;
    for(int d = 0; d < NDIM; ++d) {
        sh_u[d * NGLL3PAD + q] = (q < NGLLEM) ? u(ispec,d,q) : Real(0);
    }
    if(q < NGLL * NGLL) sh_hp[q] = hprime[q];
    __syncthreads();

    store_gradient(sh_u, sh_hp, jacomat, ispec, ispec + offset, q, ds);
}

} // namespace

void unshift_att_memory_el_gpu(
    View<const Real,4> att_b,
    View<const Real,3> strain,
    View<const Real,2> mem_coef,
    View<Real,4> att)
{
    const int nspec = static_cast<int>(att.extent(0));
    if(nspec <= 0) return;
    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    unshift_att_memory_el_kernel<<<nspec, NGLL3PAD, 0, stream>>>(att_b, strain, mem_coef, att);
}

void compute_displ_grad_el_gpu(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2> conn,
    int offset,
    View<Real,4> ds)
{
    const int nspec = static_cast<int>(ds.extent(0));
    if(nspec <= 0) return;
    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const size_t shmem = (NDIM * NGLL3PAD + NGLL * NGLL) * sizeof(Real);
    compute_displ_grad_el_kernel<<<nspec, NGLL3PAD, shmem, stream>>>(
        displ, jacomat, conn, offset, ds, libgll::d_hprime.data_handle());
}

void compute_displ_grad_elem_gpu(
    View<const Real,3> u,
    View<const Real,4> jacomat,
    int offset,
    View<Real,4> ds)
{
    const int nspec = static_cast<int>(ds.extent(0));
    if(nspec <= 0) return;
    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const size_t shmem = (NDIM * NGLL3PAD + NGLL * NGLL) * sizeof(Real);
    compute_displ_grad_elem_kernel<<<nspec, NGLL3PAD, shmem, stream>>>(
        u, jacomat, offset, ds, libgll::d_hprime.data_handle());
}

} // namespace kernels
} // namespace WaveSem3D
