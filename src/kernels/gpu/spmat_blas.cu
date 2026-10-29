#include "share/gpu/utils.cuh"
#include "share/gpu/gpu.hpp"
#include "kernels/spmat_blas.hpp"

namespace WaveSem3D
{
namespace kernels
{

namespace {

/** @brief portable double atomicAdd via CAS loop (hardware atomicAdd(double*) needs SM 6.0+) */
__device__ double atomicAddDouble(double* address, double val) {
    unsigned long long* addr = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while(assumed != old);
    return __longlong_as_double(old);
}

/** @brief y += a*x, grid-stride over n; accumulates in double, stores in Ty */
template<typename Tx, typename Ty>
__global__ void axpy_kernel(double a, const Tx* __restrict__ x,
                            Ty* __restrict__ y, int64_t n) {
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x)
        y[i] = (Ty)((double)y[i] + a * (double)x[i]);
}

/** @brief y = x*w elementwise, grid-stride over n */
__global__ void hadamard_kernel(const Real* __restrict__ x, const Real* __restrict__ w,
                                Real* __restrict__ y, int64_t n) {
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x)
        y[i] = x[i] * w[i];
}

/** @brief x *= a, grid-stride over n */
__global__ void scal_kernel(Real a, Real* __restrict__ x, int64_t n) {
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x)
        x[i] *= a;
}

/** @brief y = a*x, grid-stride over n; also the Real <-> double conversion */
template<typename Tx, typename Ty>
__global__ void copy_scaled_kernel(double a, const Tx* __restrict__ x,
                                   Ty* __restrict__ y, int64_t n) {
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x)
        y[i] = (Ty)(a * (double)x[i]);
}

/** @brief y = x + b*y, grid-stride over n */
__global__ void xpby_kernel(const Real* __restrict__ x, Real b,
                            Real* __restrict__ y, int64_t n) {
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x)
        y[i] = x[i] + b * y[i];
}

/** @brief block-reduce sum(w_i * x_i * y_i) in double precision, atomically added into *result */
template<typename Tx, typename Ty>
__global__ void wdot_kernel(const Tx* __restrict__ x, const Ty* __restrict__ y,
                            const Real* __restrict__ w, int64_t n, double* result) {
    double s = 0.0;
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x) {
        double wi = w ? (double)w[i] : 1.0;
        s += (double)x[i] * (double)y[i] * wi;
    }

    // warp reduction
    for(int offset = 16; offset > 0; offset >>= 1)
        s += __shfl_down_sync(0xffffffff, s, offset);

    __shared__ double warpSum[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if(lane == 0) warpSum[warp] = s;
    __syncthreads();

    if(warp == 0) {
        int nWarps = (blockDim.x + 31) >> 5;
        s = (lane < nWarps) ? warpSum[lane] : 0.0;
        for(int offset = 16; offset > 0; offset >>= 1)
            s += __shfl_down_sync(0xffffffff, s, offset);
        if(lane == 0) atomicAddDouble(result, s);
    }
}

/** @brief pick a fixed 256-thread block size and a grid-stride-capped block count for n items */
inline void launch_config(int64_t n, int& blocks, int& threads) {
    threads = 256;
    int64_t nb = (n + threads - 1) / threads;
    if(nb > 65535) nb = 65535;      // grid-stride loop handles the remainder
    if(nb < 1) nb = 1;
    blocks = (int)nb;
}

} // namespace

/** @brief launch axpy_kernel: y += a*x */
template<typename Tx, typename Ty>
void spmat_axpy_gpu(double a, View<const Tx,1> x, View<Ty,1> y) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    cudaStream_t stream = (cudaStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated CUDA call.
    if (blocks <= 0) return;

    axpy_kernel<Tx,Ty><<<blocks, threads, 0, stream>>>(a, x.data_handle(),
                                                       y.data_handle(), n);
}

/** @brief launch hadamard_kernel: y = x*w */
void spmat_hadamard_gpu(View<const Real,1> x, View<const Real,1> w, View<Real,1> y) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    cudaStream_t stream = (cudaStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated CUDA call.
    if (blocks <= 0) return;

    hadamard_kernel<<<blocks, threads, 0, stream>>>(x.data_handle(), w.data_handle(),
                                                    y.data_handle(), n);
}

/** @brief launch scal_kernel: x *= a */
void spmat_scal_gpu(Real a, View<Real,1> x) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    cudaStream_t stream = (cudaStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated CUDA call.
    if (blocks <= 0) return;

    scal_kernel<<<blocks, threads, 0, stream>>>(a, x.data_handle(), n);
}

/** @brief launch copy_scaled_kernel: y = a*x */
template<typename Tx, typename Ty>
void spmat_copy_scaled_gpu(double a, View<const Tx,1> x, View<Ty,1> y) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    cudaStream_t stream = (cudaStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated CUDA call.
    if (blocks <= 0) return;

    copy_scaled_kernel<Tx,Ty><<<blocks, threads, 0, stream>>>(a, x.data_handle(),
                                                              y.data_handle(), n);
}

/** @brief launch xpby_kernel: y = x + b*y */
void spmat_xpby_gpu(View<const Real,1> x, Real b, View<Real,1> y) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    cudaStream_t stream = (cudaStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated CUDA call.
    if (blocks <= 0) return;

    xpby_kernel<<<blocks, threads, 0, stream>>>(x.data_handle(), b, y.data_handle(), n);
}

/** @brief weighted dot product sum(w_i * x_i * y_i); w may be empty for an unweighted dot */
template<typename Tx, typename Ty>
double spmat_wdot_gpu(View<const Tx,1> x, View<const Ty,1> y, View<const Real,1> w) {
    const int64_t n = x.extent(0);
    if(n == 0) return 0.0;
    cudaStream_t stream = (cudaStream_t)gpu::stream_compute;

    double result = 0.0;
    double* d_result;
    gpuErrchk(cudaMalloc(&d_result, sizeof(double)));
    gpuErrchk(cudaMemcpyAsync(d_result, &result, sizeof(double),
                              cudaMemcpyHostToDevice, stream));

    int blocks, threads; launch_config(n, blocks, threads);
    const Real* wp = (w.extent(0) == (size_t)n) ? w.data_handle() : nullptr;
    wdot_kernel<Tx,Ty><<<blocks, threads, 0, stream>>>(x.data_handle(), y.data_handle(),
                                                       wp, n, d_result);

    gpuErrchk(cudaMemcpyAsync(&result, d_result, sizeof(double),
                              cudaMemcpyDeviceToHost, stream));
    gpuErrchk(cudaStreamSynchronize(stream));
    gpuErrchk(cudaFree(d_result));
    return result;
}

// ---------------------------------------------------------------------------
// Explicit instantiations. These MUST match the list at the bottom of
// spmat_blas.cpp: that file declares these symbols and calls them, and nothing
// else emits them. float and double are named literally rather than through
// Real because with WSEM_USE_DOUBLE=ON they would collide.
// ---------------------------------------------------------------------------
#define WSEM_INSTANTIATE_SPMAT_BLAS_GPU(TX, TY)                                     \
    template void spmat_axpy_gpu<TX,TY>(double, View<const TX,1>, View<TY,1>);      \
    template void spmat_copy_scaled_gpu<TX,TY>(double, View<const TX,1>, View<TY,1>); \
    template double spmat_wdot_gpu<TX,TY>(View<const TX,1>, View<const TY,1>,       \
                                          View<const Real,1>);

WSEM_INSTANTIATE_SPMAT_BLAS_GPU(double, double)
#ifndef WSEM_USE_DOUBLE
WSEM_INSTANTIATE_SPMAT_BLAS_GPU(float,  float)
WSEM_INSTANTIATE_SPMAT_BLAS_GPU(float,  double)
WSEM_INSTANTIATE_SPMAT_BLAS_GPU(double, float)
#endif

#undef WSEM_INSTANTIATE_SPMAT_BLAS_GPU

} // namespace kernels
} // namespace WaveSem3D
