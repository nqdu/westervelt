// Metal counterpart of kernels/gpu/utils.cu (gpu-portability plan 4.10): the
// MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal launchers
// (C++ compiler, -x c++), line for line with the CUDA ones.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// params of reduceAbsMax<float>: n
struct reduceAbsMax_f_params {
    int n;
};

/**
 * @brief threadgroup-reduce max(|data_i|) via SIMD shuffles, then an atomic max
 *        into *result (reduceAbsMax<float>)
 *
 * one warpMax slot per SIMD-group of WARP_SIZE lanes, so blockDim.x <=
 * 1024, which the launcher asserts.
 */
[[host_name("reduceAbsMax_f")]] [[kernel]] void reduceAbsMax_f(
    device const float *data   [[buffer(0)]],
    device float       *result [[buffer(1)]],
    constant reduceAbsMax_f_params &p [[buffer(2)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]],
    uint gridDim_x   [[threadgroups_per_grid]])
{
    float m = 0.0f;                                  // abs max is >= 0
    for (int i = blockIdx_x * blockDim_x + threadIdx_x;
         i < p.n;
         i += blockDim_x * gridDim_x)
        m = fmax(m, fabs(data[i]));

    // warp max over WARP_SIZE lanes; lane 0 of each SIMD-group ends with the max
    auto warp_max = [](float v) {
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            v = fmax(v, simd_shuffle_down(v, ushort(off)));
        return v;
    };

    m = warp_max(m);

    threadgroup float warpMax[MAX_BLOCK_WARPS];
    int lane = threadIdx_x % WARP_SIZE;
    int warp = threadIdx_x / WARP_SIZE;
    if (lane == 0) warpMax[warp] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0) {
        int nWarps = (blockDim_x + WARP_SIZE - 1) / WARP_SIZE;
        m = (lane < nWarps) ? warpMax[lane] : 0.0f;
        m = warp_max(m);
        // atomic max through the bit pattern: non-negative IEEE values order
        // like their unsigned integer bits
        if (lane == 0) {
            atomic_max_nonneg(result, m);
        }
    }
}

/// params of apply_massinv_kernel: n
struct apply_massinv_params {
    int n;
};

/// force *= rmassinv elementwise, grid-stride over n
[[kernel]] void apply_massinv_kernel(
    device float       *force    [[buffer(0)]],
    device const float *rmassinv [[buffer(1)]],
    constant apply_massinv_params &p [[buffer(2)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]],
    uint gridDim_x   [[threadgroups_per_grid]])
{
    int idx = blockIdx_x * blockDim_x + threadIdx_x;
    int stride = blockDim_x * gridDim_x;
    for (int i = idx; i < p.n; i += stride) {
        force[i] *= rmassinv[i];
    }
}

/// params of fill_abs_buffer_kernel, in launcher order: f0(2), f1(2), f2(2),
/// field_abs_inner(3) extents, ipt_start, elem_offset, node_ids(2), conn(2)
/// extents, write
struct fill_abs_buffer_params {
    uint f0_e0, f0_e1;
    uint f1_e0, f1_e1;
    uint f2_e0, f2_e1;
    uint field_abs_inner_e0, field_abs_inner_e1, field_abs_inner_e2;
    int ipt_start, elem_offset;
    uint node_ids_e0, node_ids_e1;
    uint conn_e0, conn_e1;
    int write;
};

/// copy the (f0,f1,f2) triple to/from the inner-boundary staging buffer field_abs_inner, per node_ids/conn
[[kernel]] void fill_abs_buffer_kernel(
    device float     *f0_p              [[buffer(0)]],
    device float     *f1_p              [[buffer(1)]],
    device float     *f2_p              [[buffer(2)]],
    device float     *field_abs_inner_p [[buffer(3)]],
    device const int *node_ids_p        [[buffer(4)]],
    device const int *conn_p            [[buffer(5)]],
    constant fill_abs_buffer_params &p  [[buffer(6)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device float *f0 = f0_p;
    const uint f0_e1 = p.f0_e1;
    device float *f1 = f1_p;
    const uint f1_e1 = p.f1_e1;
    device float *f2 = f2_p;
    const uint f2_e1 = p.f2_e1;
    device float *field_abs_inner = field_abs_inner_p;
    const uint field_abs_inner_e0 = p.field_abs_inner_e0, field_abs_inner_e1 = p.field_abs_inner_e1, field_abs_inner_e2 = p.field_abs_inner_e2;
    device const int *node_ids = node_ids_p;
    const uint node_ids_e1 = p.node_ids_e1;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;

    int idx = blockIdx_x * blockDim_x + threadIdx_x;
    int ncomp = f0_e1;
    int npts = field_abs_inner_e0;
    if (idx >= npts * ncomp) return;

    int ipt0 = idx / ncomp;
    int icomp = idx - ipt0 * ncomp;
    int ipt = p.ipt_start + ipt0;
    int ielem = node_ids[ipt * node_ids_e1];
    int igll3 = node_ids[ipt * node_ids_e1 + 1];
    int ispec = ielem - p.elem_offset;
    int inode = conn[ispec * conn_e1 + igll3];

    if(p.write) {
        field_abs_inner[(ipt0 * field_abs_inner_e1) * field_abs_inner_e2 + icomp] = f0[inode * f0_e1 + icomp];
        field_abs_inner[(ipt0 * field_abs_inner_e1 + 1) * field_abs_inner_e2 + icomp] = f1[inode * f1_e1 + icomp];
        field_abs_inner[(ipt0 * field_abs_inner_e1 + 2) * field_abs_inner_e2 + icomp] = f2[inode * f2_e1 + icomp];
    }
    else {
        f0[inode * f0_e1 + icomp] = field_abs_inner[(ipt0 * field_abs_inner_e1) * field_abs_inner_e2 + icomp];
        f1[inode * f1_e1 + icomp] = field_abs_inner[(ipt0 * field_abs_inner_e1 + 1) * field_abs_inner_e2 + icomp];
        f2[inode * f2_e1 + icomp] = field_abs_inner[(ipt0 * field_abs_inner_e1 + 2) * field_abs_inner_e2 + icomp];
    }

}

#else // the launchers

#include "kernels/metal/common.h"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/** @brief max(|f_i|) over the whole field, computed on device */
Real get_field_abs_max_gpu(View<const Real,1> f)
{
    Real result = 0;
    Real* d_result;
    (void)gpu::allocate(d_result, 1);
    (void)gpu::memcpy_async(d_result, &result, sizeof(Real), gpu::MemcpyKind::HostToDevice, gpu::stream_compute);

    int n = f.size();

    // a rank can legitimately hold no dofs of this field: max over an empty set is 0
    if (n <= 0) { (void)gpu::free_device(d_result); return 0; }

    constexpr int blockSize = 256;
    static_assert(blockSize <= gpu::max_block_threads, "reduceAbsMax keeps one slot per warp, max_block_warps slots");
    int numBlocks = (n + blockSize - 1) / blockSize;
    gpu::metal::launch(gpu::metal::kernel_name<Real>("reduceAbsMax"), numBlocks, blockSize, 0)(f.data_handle(), n, d_result);

    (void)gpu::memcpy_async(&result, d_result, sizeof(Real), gpu::MemcpyKind::DeviceToHost, gpu::stream_compute);
    (void)gpu::stream_synchronize(gpu::stream_compute);
    (void)gpu::free_device(d_result);

    return result;
}

/** @brief launch apply_massinv_kernel: force *= rmassinv elementwise */
void apply_massinv_gpu(View<Real,1> force, View<const Real,1> rmassinv)
{
    int n = force.size();
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;

    // no work: no launch
    if (numBlocks <= 0) return;

    gpu::metal::launch("apply_massinv_kernel", numBlocks, blockSize, 0)(
        force.data_handle(), rmassinv.data_handle(), n
    );
}

/** @brief transfer abs inner field to/from file, gpu version (see gpu/utils.cu) */
void fill_abs_buffer_gpu(
    View<Real,2> f0,
    View<Real,2> f1,
    View<Real,2> f2,
    View<Real,3> field_abs_inner,
    int ipt_start,int elem_offset,
    View<const int,2> node_ids,
    View<const int,2> conn,
    bool write)
{
    int blockSize = 256;

    int ncomp = f0.extent(1);
    int npts_inner = field_abs_inner.extent(0);
    int numBlocks = (npts_inner * ncomp + blockSize - 1) / blockSize;

    // no work: no launch
    if (numBlocks <= 0) return;

    gpu::metal::launch("fill_abs_buffer_kernel", numBlocks, blockSize, 0)(
        f0, f1, f2, field_abs_inner, ipt_start, elem_offset, node_ids, conn, write
    );
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
