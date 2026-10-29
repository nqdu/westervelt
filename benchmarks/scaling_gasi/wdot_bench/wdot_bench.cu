// Standalone timing of the weighted dot product used by the CG solver.
//
// wdot_kernel and atomicAddDouble below are copied VERBATIM from
// src/kernels/gpu/spmat_blas.cu, so that the kernel the profiler blamed can be
// timed in isolation and against two alternatives, without touching the solver:
//
//   as-is        the solver's launch: 256 threads, one block per 256 entries,
//                every block finishing with a CAS-loop add into ONE address
//   few-blocks   the same kernel, but launched on 256 blocks (grid-stride does
//                the rest): same arithmetic, 40x fewer contenders on the CAS
//   two-stage    blocks write their partial sum to their own slot; a second
//                tiny launch sums the slots. No atomics at all.
//
// nvcc -O3 -arch=sm_90 wdot_bench.cu -o wdot_bench ; ./wdot_bench [n]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

typedef float Real;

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

// ---- alternative: identical arithmetic, per-block slot instead of the atomic
template<typename Tx, typename Ty>
__global__ void wdot_partial_kernel(const Tx* __restrict__ x, const Ty* __restrict__ y,
                                    const Real* __restrict__ w, int64_t n, double* partial) {
    double s = 0.0;
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < n; i += (int64_t)blockDim.x * gridDim.x) {
        double wi = w ? (double)w[i] : 1.0;
        s += (double)x[i] * (double)y[i] * wi;
    }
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
        if(lane == 0) partial[blockIdx.x] = s;
    }
}

__global__ void sum_partial_kernel(const double* __restrict__ partial, int m, double* result) {
    double s = 0.0;
    for(int i = threadIdx.x; i < m; i += blockDim.x) s += partial[i];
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
        if(lane == 0) *result = s;
    }
}

static double ms(cudaEvent_t a, cudaEvent_t b) { float t; cudaEventElapsedTime(&t, a, b); return t; }

template<typename T>
void bench(const char* tname, int64_t n, const Real* d_w) {
    std::vector<T> h(n);
    for(int64_t i = 0; i < n; ++i) h[i] = (T)(1.0 + 1e-3 * (double)(i % 1000));
    T *d_x, *d_y; double *d_res, *d_part;
    int blocks = (int)((n + 255) / 256); if(blocks > 65535) blocks = 65535;
    cudaMalloc(&d_x, n * sizeof(T)); cudaMalloc(&d_y, n * sizeof(T));
    cudaMalloc(&d_res, sizeof(double)); cudaMalloc(&d_part, blocks * sizeof(double));
    cudaMemcpy(d_x, h.data(), n * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h.data(), n * sizeof(T), cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int reps = 50;
    double r[3], t[3];

    for(int variant = 0; variant < 3; ++variant) {
        for(int pass = 0; pass < 2; ++pass) {            // pass 0 = warm-up
            cudaEventRecord(e0);
            for(int k = 0; k < reps; ++k) {
                cudaMemset(d_res, 0, sizeof(double));
                if(variant == 0)
                    wdot_kernel<T,T><<<blocks, 256>>>(d_x, d_y, d_w, n, d_res);
                else if(variant == 1)
                    wdot_kernel<T,T><<<256, 256>>>(d_x, d_y, d_w, n, d_res);
                else {
                    wdot_partial_kernel<T,T><<<blocks, 256>>>(d_x, d_y, d_w, n, d_part);
                    sum_partial_kernel<<<1, 256>>>(d_part, blocks, d_res);
                }
            }
            cudaEventRecord(e1); cudaEventSynchronize(e1);
        }
        t[variant] = ms(e0, e1) / reps;
        cudaMemcpy(&r[variant], d_res, sizeof(double), cudaMemcpyDeviceToHost);
    }
    printf("%-7s n=%lld blocks=%d\n", tname, (long long)n, blocks);
    printf("   as-is       %9.4f ms   result %.15e\n", t[0], r[0]);
    printf("   few-blocks  %9.4f ms   result %.15e   (%.0fx faster)\n", t[1], r[1], t[0] / t[1]);
    printf("   two-stage   %9.4f ms   result %.15e   (%.0fx faster)\n", t[2], r[2], t[0] / t[2]);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_res); cudaFree(d_part);
}

int main(int argc, char** argv) {
    // default: ndof of the ne=12 globe at one rank
    const int64_t n = (argc > 1) ? atoll(argv[1]) : 2606329;
    std::vector<Real> hw(n, 1.0f);
    Real* d_w; cudaMalloc(&d_w, n * sizeof(Real));
    cudaMemcpy(d_w, hw.data(), n * sizeof(Real), cudaMemcpyHostToDevice);
    bench<float>("float", n, d_w);
    bench<double>("double", n, d_w);
    cudaFree(d_w);
    return 0;
}
