// Metal counterpart of kernels/gpu/adjoint_ops.cu (gpu-portability plan 4.10):
// the MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal
// launchers (C++ compiler, -x c++), line for line with the CUDA ones.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// params of unshift_att_memory_el_kernel, in launcher order: att_b(4),
/// strain(3), mem_coef(2), att(4) extents
struct unshift_att_memory_el_params {
    uint att_b_e0, att_b_e1, att_b_e2, att_b_e3;
    uint strain_e0, strain_e1, strain_e2;
    uint mem_coef_e0, mem_coef_e1;
    uint att_e0, att_e1, att_e2, att_e3;
};

/**
 * @brief att = b - (c1/c0) s, one threadgroup per element, one thread per GLL point
 */
[[kernel]] void unshift_att_memory_el_kernel(
    device const float *att_b_p    [[buffer(0)]],
    device const float *strain_p   [[buffer(1)]],
    device const float *mem_coef_p [[buffer(2)]],
    device float       *att_p      [[buffer(3)]],
    constant unshift_att_memory_el_params &p [[buffer(4)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *att_b = att_b_p;
    const uint att_b_e1 = p.att_b_e1, att_b_e2 = p.att_b_e2, att_b_e3 = p.att_b_e3;
    device const float *strain = strain_p;
    const uint strain_e1 = p.strain_e1, strain_e2 = p.strain_e2;
    device const float *mem_coef = mem_coef_p;
    const uint mem_coef_e1 = p.mem_coef_e1;
    device float *att = att_p;
    const uint att_e1 = p.att_e1, att_e2 = p.att_e2, att_e3 = p.att_e3;

    const int q = threadIdx_x;
    if(q >= NGLLEM) return;
    const int ispec = blockIdx_x;
    const int nsls = static_cast<int>(att_e1);

    for(int ip = 0; ip < nsls; ++ip) {
        const float r = mem_coef[ip * mem_coef_e1 + 1] / mem_coef[ip * mem_coef_e1];
        for(int c = 0; c < 6; ++c) {
            att[((ispec * att_e1 + ip) * att_e2 + c) * att_e3 + q] =
                att_b[((ispec * att_b_e1 + ip) * att_b_e2 + c) * att_b_e3 + q]
                - r * strain[(ispec * strain_e1 + c) * strain_e2 + q];
        }
    }
}

/**
 * @brief ds(ispec,m,n,q) = d u_m / d x_n from the element's values staged in sh_u,
 *        the tail of compute_strain_el_kernel without the symmetrisation
 */
static inline void store_gradient(
    threadgroup const float *sh_u, threadgroup const float *sh_hp,
    device const float *jacomat, uint jacomat_e1, uint jacomat_e2, uint jacomat_e3,
    int ispec, int ielem, int q,
    device float *ds, uint ds_e1, uint ds_e2, uint ds_e3)
{
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    float dudxi[3][3];
    compute_dudxi(sh_u, sh_u + NGLL3PAD, sh_u + 2 * NGLL3PAD,
                  sh_hp, i, j, k, dudxi);

    if(q >= NGLLEM) return;
    for(int m = 0; m < NDIM; ++m) {
    for(int n = 0; n < NDIM; ++n) {
        ds[((ispec * ds_e1 + m) * ds_e2 + n) * ds_e3 + q]
            = dudxi[m][0] * jacomat[((ielem * jacomat_e1) * jacomat_e2 + n) * jacomat_e3 + q]
            + dudxi[m][1] * jacomat[((ielem * jacomat_e1 + 1) * jacomat_e2 + n) * jacomat_e3 + q]
            + dudxi[m][2] * jacomat[((ielem * jacomat_e1 + 2) * jacomat_e2 + n) * jacomat_e3 + q];
    }}
}

/// params of compute_displ_grad_el_kernel, in launcher order: displ(2),
/// jacomat(4), conn(2) extents, offset, ds(4) extents
struct displ_grad_el_params {
    uint displ_e0, displ_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    int offset;
    uint ds_e0, ds_e1, ds_e2, ds_e3;
};

/// displacement gradient of the global field; shmem: sh_u[3][NGLL3PAD] then sh_hp[NGLL][NGLL]
[[kernel]] void compute_displ_grad_el_kernel(
    device const float *displ_p   [[buffer(0)]],
    device const float *jacomat_p [[buffer(1)]],
    device const int   *conn_p    [[buffer(2)]],
    device float       *ds_p      [[buffer(3)]],
    constant float     *hprime    [[buffer(4)]],
    constant displ_grad_el_params &p [[buffer(5)]],
    threadgroup float  *shmem     [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *displ = displ_p;
    const uint displ_e1 = p.displ_e1;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;

    threadgroup float *sh_u = shmem;                    // [NDIM][NGLL3PAD]
    threadgroup float *sh_hp = shmem + NDIM * NGLL3PAD; // [NGLL][NGLL]

    const int ispec = blockIdx_x;
    const int q = threadIdx_x;
    if(q < NGLLEM) {
        const int inode = conn[ispec * conn_e1 + q];
        for(int d = 0; d < NDIM; ++d) sh_u[d * NGLL3PAD + q] = displ[inode * displ_e1 + d];
    }
    else {
        for(int d = 0; d < NDIM; ++d) sh_u[d * NGLL3PAD + q] = 0;
    }
    if(q < NGLL * NGLL) sh_hp[q] = hprime[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    store_gradient(sh_u, sh_hp, jacomat_p, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3,
                   ispec, ispec + p.offset, q, ds_p, p.ds_e1, p.ds_e2, p.ds_e3);
}

/// params of compute_displ_grad_elem_kernel, in launcher order: u(3),
/// jacomat(4) extents, offset, ds(4) extents
struct displ_grad_elem_params {
    uint u_e0, u_e1, u_e2;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    int offset;
    uint ds_e0, ds_e1, ds_e2, ds_e3;
};

/// displacement gradient of an element-wise field; shmem as compute_displ_grad_el_kernel
[[kernel]] void compute_displ_grad_elem_kernel(
    device const float *u_p       [[buffer(0)]],
    device const float *jacomat_p [[buffer(1)]],
    device float       *ds_p      [[buffer(2)]],
    constant float     *hprime    [[buffer(3)]],
    constant displ_grad_elem_params &p [[buffer(4)]],
    threadgroup float  *shmem     [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *u = u_p;
    const uint u_e1 = p.u_e1, u_e2 = p.u_e2;

    threadgroup float *sh_u = shmem;
    threadgroup float *sh_hp = shmem + NDIM * NGLL3PAD;

    const int ispec = blockIdx_x;
    const int q = threadIdx_x;
    for(int d = 0; d < NDIM; ++d) {
        sh_u[d * NGLL3PAD + q] = (q < NGLLEM) ? u[(ispec * u_e1 + d) * u_e2 + q] : 0.0f;
    }
    if(q < NGLL * NGLL) sh_hp[q] = hprime[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    store_gradient(sh_u, sh_hp, jacomat_p, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3,
                   ispec, ispec + p.offset, q, ds_p, p.ds_e1, p.ds_e2, p.ds_e3);
}

#else // the launchers

#include "kernels/metal/common.h"
#include "constants.hpp"
#include "tensor.hpp"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLL;
using gpu::NGLL3PAD;

void unshift_att_memory_el_gpu(
    View<const Real,4> att_b,
    View<const Real,3> strain,
    View<const Real,2> mem_coef,
    View<Real,4> att)
{
    const int nspec = static_cast<int>(att.extent(0));
    if(nspec <= 0) return;
    gpu::metal::launch("unshift_att_memory_el_kernel", nspec, NGLL3PAD, 0)(att_b, strain, mem_coef, att);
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
    const size_t shmem = (NDIM * NGLL3PAD + NGLL * NGLL) * sizeof(Real);
    gpu::metal::launch("compute_displ_grad_el_kernel", nspec, NGLL3PAD, shmem)(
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
    const size_t shmem = (NDIM * NGLL3PAD + NGLL * NGLL) * sizeof(Real);
    gpu::metal::launch("compute_displ_grad_elem_kernel", nspec, NGLL3PAD, shmem)(
        u, jacomat, offset, ds, libgll::d_hprime.data_handle());
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
