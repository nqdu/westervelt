// Sweep of the block count for the solver's wdot_kernel (verbatim copy, see
// wdot_bench.cu): how does the single-address CAS add behave as the number of
// blocks goes from 1 x to 8 x the SM count, and up to the solver's n/256?
//
// nvcc -O3 -arch=sm_90 wdot_sweep.cu -o wdot_sweep ; ./wdot_sweep [n]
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

template<typename T>
void sweep(const char* tname, int64_t n, const Real* d_w, int sms) {
    std::vector<T> h(n);
    for(int64_t i = 0; i < n; ++i) h[i] = (T)(1.0 + 1e-3 * (double)(i % 1000));
    T *d_x, *d_y; double* d_res;
    cudaMalloc(&d_x, n * sizeof(T)); cudaMalloc(&d_y, n * sizeof(T));
    cudaMalloc(&d_res, sizeof(double));
    cudaMemcpy(d_x, h.data(), n * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h.data(), n * sizeof(T), cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    int full = (int)((n + 255) / 256); if(full > 65535) full = 65535;
    const int cand[] = {sms, 2 * sms, 4 * sms, 8 * sms, 16 * sms, full};
    const char* name[] = {"1 x SMs", "2 x SMs", "4 x SMs", "8 x SMs", "16 x SMs", "n/256 (now)"};
    printf("%s  n=%lld\n", tname, (long long)n);
    for(int c = 0; c < 6; ++c) {
        int blocks = cand[c] < full ? cand[c] : full;
        const int reps = 200;
        for(int pass = 0; pass < 2; ++pass) {
            cudaEventRecord(e0);
            for(int k = 0; k < reps; ++k) {
                cudaMemset(d_res, 0, sizeof(double));
                wdot_kernel<T,T><<<blocks, 256>>>(d_x, d_y, d_w, n, d_res);
            }
            cudaEventRecord(e1); cudaEventSynchronize(e1);
        }
        float t; cudaEventElapsedTime(&t, e0, e1);
        printf("   %-12s blocks=%6d  %9.4f ms\n", name[c], blocks, t / reps);
    }
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_res);
}

int main(int argc, char** argv) {
    const int64_t n = (argc > 1) ? atoll(argv[1]) : 2606329;
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("device: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    std::vector<Real> hw(n, 1.0f);
    Real* d_w; cudaMalloc(&d_w, n * sizeof(Real));
    cudaMemcpy(d_w, hw.data(), n * sizeof(Real), cudaMemcpyHostToDevice);
    sweep<float>("float ", n, d_w, prop.multiProcessorCount);
    sweep<double>("double", n, d_w, prop.multiProcessorCount);
    return 0;
}
