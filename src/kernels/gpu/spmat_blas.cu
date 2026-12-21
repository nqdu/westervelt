#include "share/gpu/utils.cuh"
#include "share/gpu/gpu.hpp"
#include "kernels/spmat_blas.hpp"

namespace WaveSem3D
{
namespace kernels
{

namespace {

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

/** @brief y(i) = x(nodes(i)), grid-stride over n */
__global__ void gather_kernel(const Real* __restrict__ x, const int* __restrict__ nodes,
                              Real* __restrict__ y, int64_t n) {
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x)
        y[i] = x[nodes[i]];
}

/** @brief x(nodes(i)) = a x(nodes(i)) + b, grid-stride over n; the nodes are distinct */
__global__ void shift_nodes_kernel(const int* __restrict__ nodes, double a, double b,
                                   Real* __restrict__ x, int64_t n) {
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x) {
        const int in = nodes[i];
        x[in] = (Real)(a == 0.0 ? b : a * (double)x[in] + b);
    }
}

// The dot product is reduced in TWO launches, with no atomics.
//
// It used to be one: every block finished by adding its partial sum into a
// single double through a compare-and-swap retry loop. All blocks do the same
// small amount of work, so they reached that add together, one CAS won per
// round and the rest retried on the same word. The cost followed the BLOCK
// count, not the data: 14.8 ms per dot at 2.6M entries (10181 blocks) against
// 0.03 ms for the reduction below, which made the dot 99% of the device time
// of the gravity CG and one H100 no faster than two CPU cores. Measured in
// benchmarks/scaling_gasi (README, wdot_bench/).
//
// Fixed slots also fix the summation order, so on a given rank count the
// result no longer depends on which block happened to land first.

/** @brief stage 1: block-reduce sum(w_i * x_i * y_i) in double precision into partial[blockIdx.x] */
template<typename Tx, typename Ty>
__global__ void wdot_kernel(const Tx* __restrict__ x, const Ty* __restrict__ y,
                            const Real* __restrict__ w, int64_t n,
                            double* __restrict__ partial) {
    double s = 0.0;
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x) {
        double wi = w ? (double)w[i] : 1.0;
        s += (double)x[i] * (double)y[i] * wi;
    }

    // warp sum over gpu::warp_size lanes; lane 0 of each warp ends with the sum
    auto warp_sum = [](double v) {
        for (int off = gpu::warp_size / 2; off > 0; off >>= 1)
#ifndef WSEM_GPU_HIP
            v += __shfl_down_sync(0xffffffffu, v, off);
#else
            v += __shfl_down(v, off, gpu::warp_size);
#endif
        return v;
    };

    // one slot per warp, so blockDim.x <= gpu::max_block_threads
    s = warp_sum(s);

    __shared__ double warpSum[gpu::max_block_warps];
    int lane = threadIdx.x % gpu::warp_size;
    int warp = threadIdx.x / gpu::warp_size;
    if(lane == 0) warpSum[warp] = s;
    __syncthreads();

    if(warp == 0) {
        int nWarps = (blockDim.x + gpu::warp_size - 1) / gpu::warp_size;
        s = (lane < nWarps) ? warpSum[lane] : 0.0;
        s = warp_sum(s);
        if(lane == 0) partial[blockIdx.x] = s;
    }
}

/** @brief stage 2: sum the m block partials into *result; launched on ONE block */
__global__ void wdot_sum_kernel(const double* __restrict__ partial, int m, double* result) {
    double s = 0.0;
    for(int i = threadIdx.x; i < m; i += blockDim.x) s += partial[i];

    // warp sum over gpu::warp_size lanes; lane 0 of each warp ends with the sum
    auto warp_sum = [](double v) {
        for (int off = gpu::warp_size / 2; off > 0; off >>= 1)
#ifndef WSEM_GPU_HIP
            v += __shfl_down_sync(0xffffffffu, v, off);
#else
            v += __shfl_down(v, off, gpu::warp_size);
#endif
        return v;
    };

    // one slot per warp, so blockDim.x <= gpu::max_block_threads
    s = warp_sum(s);

    __shared__ double warpSum[gpu::max_block_warps];
    int lane = threadIdx.x % gpu::warp_size;
    int warp = threadIdx.x / gpu::warp_size;
    if(lane == 0) warpSum[warp] = s;
    __syncthreads();

    if(warp == 0) {
        int nWarps = (blockDim.x + gpu::warp_size - 1) / gpu::warp_size;
        s = (lane < nWarps) ? warpSum[lane] : 0.0;
        s = warp_sum(s);
        if(lane == 0) *result = s;
    }
}

// launch_config() never returns more blocks than this
constexpr int MAX_BLOCKS = 65535;

/** @brief pick a fixed 256-thread block size and a grid-stride-capped block count for n items */
inline void launch_config(int64_t n, int& blocks, int& threads) {
    threads = 256;
    int64_t nb = (n + threads - 1) / threads;
    if(nb > MAX_BLOCKS) nb = MAX_BLOCKS;   // grid-stride loop handles the remainder
    if(nb < 1) nb = 1;
    blocks = (int)nb;
}

// The dot product runs on a short grid of its own: at most WDOT_MAX_BLOCKS
// blocks, and at least WDOT_MIN_PER_THREAD entries per thread. Every block ends
// in a reduction and a write, so unlike the element-wise kernels above it pays
// per block: on an H100, 1024 blocks against launch_config()'s one block per
// 256 entries is 21 vs 38 us per dot at 2.6M entries and 98 vs 208 us at 20.7M
// (benchmarks/scaling_gasi/wdot_bench/wdot_host.cu). Anything from 4 to 16
// blocks per SM measured the same there. The cap is a constant rather than a
// device query so that the summation order depends on n alone.
constexpr int WDOT_MAX_BLOCKS = 1024;
constexpr int WDOT_MIN_PER_THREAD = 8;

/** @brief block count of the dot product for n > 0 items on 256-thread blocks */
inline int wdot_blocks(int64_t n, int threads) {
    const int64_t per_block = (int64_t)threads * WDOT_MIN_PER_THREAD;
    int64_t nb = (n + per_block - 1) / per_block;
    if(nb > WDOT_MAX_BLOCKS) nb = WDOT_MAX_BLOCKS;   // grid-stride loop handles the rest
    return (int)nb;
}

/**
 * @brief device scratch of the dot product: WDOT_MAX_BLOCKS partials, then the result
 *
 * Allocated on first use and kept for the life of the process, on whatever
 * device is current -- a rank selects its device once, in
 * gpuResourceManager::init(), before any solver runs. It used to be a
 * malloc/free pair per dot, three times per CG iteration.
 */
inline double* wdot_scratch() {
    static double* d_buf = nullptr;
    if(d_buf == nullptr) {
        gpuErrchk(gpu::allocate(d_buf, WDOT_MAX_BLOCKS + 1));
    }
    return d_buf;
}

} // namespace

/** @brief launch axpy_kernel: y += a*x */
template<typename Tx, typename Ty>
void spmat_axpy_gpu(double a, View<const Tx,1> x, View<Ty,1> y) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (blocks <= 0) return;

    axpy_kernel<Tx,Ty><<<blocks, threads, 0, stream>>>(a, x.data_handle(),
                                                       y.data_handle(), n);
}

/** @brief launch hadamard_kernel: y = x*w */
void spmat_hadamard_gpu(View<const Real,1> x, View<const Real,1> w, View<Real,1> y) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (blocks <= 0) return;

    hadamard_kernel<<<blocks, threads, 0, stream>>>(x.data_handle(), w.data_handle(),
                                                    y.data_handle(), n);
}

/** @brief launch scal_kernel: x *= a */
void spmat_scal_gpu(Real a, View<Real,1> x) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (blocks <= 0) return;

    scal_kernel<<<blocks, threads, 0, stream>>>(a, x.data_handle(), n);
}

/** @brief launch copy_scaled_kernel: y = a*x */
template<typename Tx, typename Ty>
void spmat_copy_scaled_gpu(double a, View<const Tx,1> x, View<Ty,1> y) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (blocks <= 0) return;

    copy_scaled_kernel<Tx,Ty><<<blocks, threads, 0, stream>>>(a, x.data_handle(),
                                                              y.data_handle(), n);
}

/** @brief launch xpby_kernel: y = x + b*y */
void spmat_xpby_gpu(View<const Real,1> x, Real b, View<Real,1> y) {
    const int64_t n = x.extent(0);
    if(n == 0) return;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (blocks <= 0) return;

    xpby_kernel<<<blocks, threads, 0, stream>>>(x.data_handle(), b, y.data_handle(), n);
}

/** @brief launch gather_kernel: y(i) = x(nodes(i)) */
void spmat_gather_gpu(View<const Real,1> x, View<const int,1> nodes, View<Real,1> y) {
    const int64_t n = nodes.extent(0);
    if(n == 0) return;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    gather_kernel<<<blocks, threads, 0, stream>>>(x.data_handle(), nodes.data_handle(),
                                                  y.data_handle(), n);
}

/** @brief launch shift_nodes_kernel: x(nodes(i)) = a x(nodes(i)) + b */
void spmat_shift_nodes_gpu(View<const int,1> nodes, double a, double b, View<Real,1> x) {
    const int64_t n = nodes.extent(0);
    if(n == 0) return;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;
    int blocks, threads; launch_config(n, blocks, threads);
    shift_nodes_kernel<<<blocks, threads, 0, stream>>>(nodes.data_handle(), a, b,
                                                       x.data_handle(), n);
}

/** @brief weighted dot product sum(w_i * x_i * y_i); w may be empty for an unweighted dot */
template<typename Tx, typename Ty>
double spmat_wdot_gpu(View<const Tx,1> x, View<const Ty,1> y, View<const Real,1> w) {
    const int64_t n = x.extent(0);
    if(n == 0) return 0.0;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;

    double* d_partial = wdot_scratch();
    double* d_result = d_partial + WDOT_MAX_BLOCKS;

    // n > 0 here, so blocks >= 1 and neither launch has an empty grid
    constexpr int threads = 256;
    static_assert(threads <= gpu::max_block_threads, "the dot kernels keep one slot per warp, max_block_warps slots");
    const int blocks = wdot_blocks(n, threads);
    const Real* wp = (w.extent(0) == (size_t)n) ? w.data_handle() : nullptr;
    wdot_kernel<Tx,Ty><<<blocks, threads, 0, stream>>>(x.data_handle(), y.data_handle(),
                                                       wp, n, d_partial);
    // every block writes its slot and stage 2 overwrites the result, so nothing
    // has to be zeroed first
    wdot_sum_kernel<<<1, threads, 0, stream>>>(d_partial, blocks, d_result);

    double result = 0.0;
    gpuErrchk(gpu::memcpy_async(&result, d_result, sizeof(double),
                                gpu::MemcpyKind::DeviceToHost, gpu::stream_compute));
    gpuErrchk(gpu::stream_synchronize(gpu::stream_compute));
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
