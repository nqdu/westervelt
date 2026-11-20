#include "share/gpu/utils.cuh"
#include "share/gpu/gpu.hpp"
#include "tensor.hpp"
#include "numerical.hpp"


namespace WaveSem3D
{
namespace kernels {

namespace {

/**
 * @brief block-reduce max(|data_i|) via warp shuffles, then an atomic max into *result
 *
 * one warpMax slot per warp of gpu::warp_size lanes, so
 * blockDim.x <= gpu::max_block_threads, which the launcher asserts.
 */
template <typename T>
__global__ void reduceAbsMax(const T* __restrict__ data, int n, T* result) {
    T m = T(0);                                      // abs max is >= 0
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x)
        m = fmax(m, fabs(data[i]));

    // warp max over gpu::warp_size lanes; lane 0 of each warp ends with the max
    auto warp_max = [](T v) {
        for (int off = gpu::warp_size / 2; off > 0; off >>= 1)
#ifndef WSEM_GPU_HIP
            v = fmax(v, __shfl_down_sync(0xffffffffu, v, off));
#else
            v = fmax(v, __shfl_down(v, off, gpu::warp_size));
#endif
        return v;
    };

    m = warp_max(m);

    __shared__ T warpMax[gpu::max_block_warps];
    int lane = threadIdx.x % gpu::warp_size;
    int warp = threadIdx.x / gpu::warp_size;
    if (lane == 0) warpMax[warp] = m;
    __syncthreads();

    if (warp == 0) {
        int nWarps = (blockDim.x + gpu::warp_size - 1) / gpu::warp_size;
        m = (lane < nWarps) ? warpMax[lane] : T(0);
        m = warp_max(m);
        // atomic max through the bit pattern: non-negative IEEE values order
        // like their unsigned integer bits (unsigned atomicMax exists on CUDA and HIP)
        if (lane == 0) {
            if constexpr (sizeof(T) == sizeof(unsigned int))
                atomicMax(reinterpret_cast<unsigned int*>(result), __float_as_uint(m));
            else
                atomicMax(reinterpret_cast<unsigned long long*>(result),
                          static_cast<unsigned long long>(__double_as_longlong(m)));
        }
    }
}

template __global__ void reduceAbsMax<float>(const float*, int, float*);
template __global__ void reduceAbsMax<double>(const double*, int, double*);

/** @brief force *= rmassinv elementwise, grid-stride over n */
__global__ void
apply_massinv_kernel(Real* __restrict__ force, const Real* __restrict__ rmassinv, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        force[i] *= rmassinv[i];
    }
}

/** @brief copy the (f0,f1,f2) triple to/from the inner-boundary staging buffer field_abs_inner, per node_ids/conn */
__global__ void
fill_abs_buffer_kernel(
    View<Real,2> f0,
    View<Real,2> f1,
    View<Real,2> f2,
    View<Real,3> field_abs_inner,
    int ipt_start,int elem_offset,
    View<const int,2> node_ids,
    View<const int,2> conn,
    bool write)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int ncomp = f0.extent(1);
    int npts = field_abs_inner.extent(0);
    if (idx >= npts * ncomp) return;

    int ipt0 = idx / ncomp;
    int icomp = idx - ipt0 * ncomp;
    int ipt = ipt_start + ipt0;
    int ielem = node_ids(ipt,0);
    int igll3 = node_ids(ipt,1);
    int ispec = ielem - elem_offset;
    int inode = conn(ispec,igll3);

    if(write) {
        field_abs_inner(ipt0,0,icomp) = f0(inode,icomp);
        field_abs_inner(ipt0,1,icomp) = f1(inode,icomp);
        field_abs_inner(ipt0,2,icomp) = f2(inode,icomp);
    }
    else {
        f0(inode,icomp) = field_abs_inner(ipt0,0,icomp);
        f1(inode,icomp) = field_abs_inner(ipt0,1,icomp);
        f2(inode,icomp) = field_abs_inner(ipt0,2,icomp);
    }

}

} // namespace 

/** @brief max(|f_i|) over the whole field, computed on device */
Real get_field_abs_max_gpu(View<const Real,1> f)
{
    // get stream
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;

    Real result = 0;
    Real* d_result;
    (void)gpu::allocate(d_result, 1);
    (void)gpu::memcpy_async(d_result, &result, sizeof(Real), gpu::MemcpyKind::HostToDevice, gpu::stream_compute);

    int n = f.size();

    // a rank can legitimately hold no dofs of this field (e.g. no fluid, so the
    // acoustic ndof is 0). max over an empty set is 0, and launching with
    // gridDim.x == 0 would be an invalid configuration whose sticky error
    // surfaces in the NEXT unrelated runtime call.
    if (n <= 0) { (void)gpu::free_device(d_result); return 0; }

    constexpr int blockSize = 256;
    static_assert(blockSize <= gpu::max_block_threads, "reduceAbsMax keeps one slot per warp, max_block_warps slots");
    int numBlocks = (n + blockSize - 1) / blockSize;
    reduceAbsMax<<<numBlocks, blockSize, 0, stream>>>(f.data_handle(), n, d_result);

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

    // get stream
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;

    // launch kernel
    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (numBlocks <= 0) return;

    apply_massinv_kernel<<<numBlocks, blockSize, 0, stream>>>(
        force.data_handle(), rmassinv.data_handle(), n
    );  
}

/**
 * @brief transfer abs inner field to/from file (collated: every step), gpu version
 *
 * Called once per step (in time order forward, reverse-time-order backward); the
 * WavefieldIO tracks the step and read direction internally, so `it` is unused.
 * @param read_abs if true, read from file; else write to file
 */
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
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    int blockSize = 256;

    int ncomp = f0.extent(1);
    int npts_inner = field_abs_inner.extent(0);
    int numBlocks = (npts_inner * ncomp + blockSize - 1) / blockSize;

    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (numBlocks <= 0) return;

    fill_abs_buffer_kernel<<<numBlocks, blockSize, 0, stream>>>(
        f0, f1, f2, field_abs_inner, ipt_start, elem_offset, node_ids, conn, write
    );
}

} // namespace kernels
} // namespace WaveSem3D