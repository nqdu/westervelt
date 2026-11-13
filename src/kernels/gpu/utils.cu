#include "share/gpu/utils.cuh"
#include "share/gpu/gpu.hpp"
#include "tensor.hpp"
#include "numerical.hpp"


namespace WaveSem3D
{
namespace kernels {

namespace {

/** @brief atomicMax on a non-negative float via its int bit pattern (valid because non-negative IEEE floats order like ints) */
__device__ void atomicMaxNonNeg(float* addr, float val) {
    atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
}
/** @brief atomicMax on a non-negative double via its int64 bit pattern (same trick as the float overload) */
__device__ void atomicMaxNonNeg(double* addr, double val) {
    atomicMax(reinterpret_cast<long long*>(addr), __double_as_longlong(val));
}

/** @brief block-reduce max(|data_i|) via warp shuffle then atomicMaxNonNeg into *result */
template <typename T>
__global__ void reduceAbsMax(const T* __restrict__ data, int n, T* result) {
    T m = T(0);                                      // abs max is >= 0
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x)
        m = fmax(m, fabs(data[i]));

    for (int offset = 16; offset > 0; offset >>= 1)
        m = fmax(m, __shfl_down_sync(0xffffffff, m, offset));

    __shared__ T warpMax[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warpMax[warp] = m;
    __syncthreads();

    if (warp == 0) {
        int nWarps = (blockDim.x + 31) >> 5;
        m = (lane < nWarps) ? warpMax[lane] : T(0);
        for (int offset = 16; offset > 0; offset >>= 1)
            m = fmax(m, __shfl_down_sync(0xffffffff, m, offset));
        if (lane == 0) atomicMaxNonNeg(result, m);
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
    cudaStream_t stream = (cudaStream_t) gpu::stream_compute;

    Real result = 0;
    Real* d_result;
    cudaMalloc(&d_result, sizeof(Real));
    cudaMemcpyAsync(d_result, &result, sizeof(Real), cudaMemcpyHostToDevice, stream);

    int n = f.size();

    // a rank can legitimately hold no dofs of this field (e.g. no fluid, so the
    // acoustic ndof is 0). max over an empty set is 0, and launching with
    // gridDim.x == 0 would be an invalid configuration whose sticky error
    // surfaces in the NEXT unrelated CUDA call.
    if (n <= 0) { cudaFree(d_result); return 0; }

    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;
    reduceAbsMax<<<numBlocks, blockSize, 0, stream>>>(f.data_handle(), n, d_result);

    cudaMemcpyAsync(&result, d_result, sizeof(Real), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_result);

    return result;
}

/** @brief launch apply_massinv_kernel: force *= rmassinv elementwise */
void apply_massinv_gpu(View<Real,1> force, View<const Real,1> rmassinv)
{
    int n = force.size();
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;

    // get stream
    cudaStream_t stream = (cudaStream_t) gpu::stream_compute;

    // launch kernel
    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky CUDA error that surfaces in the NEXT unrelated CUDA call.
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
    auto stream = (cudaStream_t) gpu::stream_compute;
    int blockSize = 256;

    int ncomp = f0.extent(1);
    int npts_inner = field_abs_inner.extent(0);
    int numBlocks = (npts_inner * ncomp + blockSize - 1) / blockSize;

    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky CUDA error that surfaces in the NEXT unrelated CUDA call.
    if (numBlocks <= 0) return;

    fill_abs_buffer_kernel<<<numBlocks, blockSize, 0, stream>>>(
        f0, f1, f2, field_abs_inner, ipt_start, elem_offset, node_ids, conn, write
    );
}

} // namespace kernels
} // namespace WaveSem3D