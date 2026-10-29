// Where should the last stage of the dot product run, and on how many blocks?
//
// The solver's spmat_wdot_gpu (src/kernels/gpu/spmat_blas.cu) writes one partial
// sum per block, adds them in a second one-block kernel and copies 8 bytes to
// the host. The alternative timed here lets the blocks write straight into
// mapped pinned host memory and adds the partials on the CPU, optionally on a
// grid capped at what the device runs at once, and optionally with 16-byte
// loads.
//
// Unlike wdot_bench.cu, every call here ends with the stream synchronise and
// has its result on the host, exactly as the CG needs it: the difference
// between the variants is in the launches and the copy, which a timing of the
// kernels alone would not see.
//
//   solver       wdot_kernel on n/256 blocks + wdot_sum_kernel + 8-byte copy
//   solver-cap   the same on the capped grid
//   host         wdot_kernel on n/256 blocks, partials in pinned host memory,
//                summed on the CPU
//   host-cap     the same on the capped grid
//   host-cap-v   host-cap with float4 / double2 loads
//
// nvcc -O3 -arch=sm_90 wdot_host.cu -o wdot_host ; ./wdot_host [n ...]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e_ = (x); if(e_ != cudaSuccess) {                \
    fprintf(stderr, "CUDA error '%s' at line %d\n", cudaGetErrorString(e_), __LINE__); \
    std::abort(); } } while(0)

typedef float Real;
static const int THREADS = 256;
static const int MAX_BLOCKS = 65535;

// ---- verbatim from src/kernels/gpu/spmat_blas.cu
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
        if(lane == 0) partial[blockIdx.x] = s;
    }
}

__global__ void wdot_sum_kernel(const double* __restrict__ partial, int m, double* result) {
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

// ---- 16-byte loads: float4 for float, double2 for double. x, y and w come
// from cudaMalloc and are aligned; the tail (n not a multiple of the vector
// width) is added by thread 0 of block 0.
template<typename T> struct Vec;
template<> struct Vec<float> {
    typedef float4 type; enum { width = 4 };
    static __device__ double dot(float4 a, float4 b) {
        return (double)a.x * b.x + (double)a.y * b.y + (double)a.z * b.z + (double)a.w * b.w;
    }
    static __device__ double dot(float4 a, float4 b, float4 c) {
        return (double)a.x * b.x * c.x + (double)a.y * b.y * c.y
             + (double)a.z * b.z * c.z + (double)a.w * b.w * c.w;
    }
};
template<> struct Vec<double> {
    typedef double2 type; enum { width = 2 };
    static __device__ double dot(double2 a, double2 b) { return a.x * b.x + a.y * b.y; }
};

// weighted, x y w all float
__global__ void wdot_vec_kernel(const float* __restrict__ x, const float* __restrict__ y,
                                const float* __restrict__ w, int64_t n,
                                double* __restrict__ partial) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    const float4* yv = reinterpret_cast<const float4*>(y);
    const float4* wv = reinterpret_cast<const float4*>(w);
    const int64_t nv = n / 4;
    double s = 0.0;
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < nv; i += (int64_t)blockDim.x * gridDim.x)
        s += Vec<float>::dot(xv[i], yv[i], wv[i]);
    if(blockIdx.x == 0 && threadIdx.x == 0)
        for(int64_t i = nv * 4; i < n; ++i) s += (double)x[i] * (double)y[i] * (double)w[i];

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

// unweighted, x y of one type
template<typename T>
__global__ void dot_vec_kernel(const T* __restrict__ x, const T* __restrict__ y, int64_t n,
                               double* __restrict__ partial) {
    typedef typename Vec<T>::type V;
    const V* xv = reinterpret_cast<const V*>(x);
    const V* yv = reinterpret_cast<const V*>(y);
    const int64_t nv = n / Vec<T>::width;
    double s = 0.0;
    for(int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
        i < nv; i += (int64_t)blockDim.x * gridDim.x)
        s += Vec<T>::dot(xv[i], yv[i]);
    if(blockIdx.x == 0 && threadIdx.x == 0)
        for(int64_t i = nv * Vec<T>::width; i < n; ++i) s += (double)x[i] * (double)y[i];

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

// ---- the five variants; each returns the dot on the host
static cudaStream_t stream;
static double *d_scratch, *h_pin, *d_pin;   // h_pin and d_pin are one buffer
static int cap_blocks;

static int solver_blocks(int64_t n) {
    int64_t nb = (n + THREADS - 1) / THREADS;
    return (int)std::min<int64_t>(std::max<int64_t>(nb, 1), MAX_BLOCKS);
}
// at least 8 entries per thread, at most what the device runs at once
static int capped_blocks(int64_t n) {
    int64_t per = (int64_t)THREADS * 8;
    return (int)std::min<int64_t>((n + per - 1) / per, cap_blocks);
}

template<typename T>
double dot_solver(const T* x, const T* y, const Real* w, int64_t n, int blocks) {
    double* d_result = d_scratch + MAX_BLOCKS;
    wdot_kernel<T,T><<<blocks, THREADS, 0, stream>>>(x, y, w, n, d_scratch);
    wdot_sum_kernel<<<1, THREADS, 0, stream>>>(d_scratch, blocks, d_result);
    double result = 0.0;
    CHECK(cudaMemcpyAsync(&result, d_result, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    return result;
}

static double host_sum(int blocks) {
    CHECK(cudaStreamSynchronize(stream));
    double s = 0.0;
    for(int i = 0; i < blocks; ++i) s += h_pin[i];
    return s;
}

template<typename T>
double dot_host(const T* x, const T* y, const Real* w, int64_t n, int blocks) {
    wdot_kernel<T,T><<<blocks, THREADS, 0, stream>>>(x, y, w, n, d_pin);
    return host_sum(blocks);
}

double dot_host_vec(const float* x, const float* y, const Real* w, int64_t n, int blocks) {
    if(w) wdot_vec_kernel<<<blocks, THREADS, 0, stream>>>(x, y, w, n, d_pin);
    else  dot_vec_kernel<float><<<blocks, THREADS, 0, stream>>>(x, y, n, d_pin);
    return host_sum(blocks);
}
double dot_host_vec(const double* x, const double* y, const Real*, int64_t n, int blocks) {
    dot_vec_kernel<double><<<blocks, THREADS, 0, stream>>>(x, y, n, d_pin);
    return host_sum(blocks);
}

// median of 7 batches of `reps` calls, in microseconds per call
template<typename F>
double time_us(F call, double& result) {
    const int reps = 200;
    std::vector<double> t;
    for(int b = 0; b < 8; ++b) {                  // batch 0 = warm-up
        auto t0 = std::chrono::steady_clock::now();
        for(int k = 0; k < reps; ++k) result = call();
        auto t1 = std::chrono::steady_clock::now();
        if(b) t.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

template<typename T>
void bench(const char* tname, int64_t n, bool weighted) {
    std::vector<T> h(n);
    std::vector<Real> hw(n);
    for(int64_t i = 0; i < n; ++i) {
        h[i] = (T)(1.0 + 1e-3 * (double)(i % 1000));
        hw[i] = (Real)(0.5 + 1e-3 * (double)(i % 500));
    }
    T *x, *y; Real* w = nullptr;
    CHECK(cudaMalloc(&x, n * sizeof(T))); CHECK(cudaMalloc(&y, n * sizeof(T)));
    CHECK(cudaMemcpy(x, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(y, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    if(weighted) {
        CHECK(cudaMalloc(&w, n * sizeof(Real)));
        CHECK(cudaMemcpy(w, hw.data(), n * sizeof(Real), cudaMemcpyHostToDevice));
    }
    const int nb = solver_blocks(n), nc = capped_blocks(n);
    double r[5], t[5];
    t[0] = time_us([&] { return dot_solver(x, y, w, n, nb); }, r[0]);
    t[1] = time_us([&] { return dot_solver(x, y, w, n, nc); }, r[1]);
    t[2] = time_us([&] { return dot_host(x, y, w, n, nb); }, r[2]);
    t[3] = time_us([&] { return dot_host(x, y, w, n, nc); }, r[3]);
    t[4] = time_us([&] { return dot_host_vec(x, y, w, n, nc); }, r[4]);

    const char* name[5] = {"solver", "solver-cap", "host", "host-cap", "host-cap-v"};
    const int blk[5] = {nb, nc, nb, nc, nc};
    printf("%s, %s, n = %lld\n", tname, weighted ? "weighted" : "unweighted", (long long)n);
    for(int v = 0; v < 5; ++v)
        printf("   %-11s %6d blocks  %8.2f us  %5.2fx   rel. diff to solver %9.2e\n",
               name[v], blk[v], t[v], t[0] / t[v], std::fabs(r[v] - r[0]) / std::fabs(r[0]));
    cudaFree(x); cudaFree(y); if(w) cudaFree(w);
}

int main(int argc, char** argv) {
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaMalloc(&d_scratch, (MAX_BLOCKS + 1) * sizeof(double)));
    CHECK(cudaHostAlloc((void**)&h_pin, MAX_BLOCKS * sizeof(double), cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer((void**)&d_pin, h_pin, 0));

    int dev, sms, per_sm;
    CHECK(cudaGetDevice(&dev));
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, wdot_kernel<float,float>,
                                                        THREADS, 0));
    cap_blocks = std::min(sms * per_sm, 4096);
    // WDOT_CAP=<blocks> overrides the cap, to sweep it
    if(const char* e = getenv("WDOT_CAP")) cap_blocks = atoi(e);
    printf("%d SMs x %d blocks = %d, capped grid = %d blocks\n\n", sms, per_sm,
           sms * per_sm, cap_blocks);

    // default: ndof of the ne=12 globe at 16 ranks, 1 rank, and of ne=24 at 1 rank
    std::vector<int64_t> sizes;
    for(int i = 1; i < argc; ++i) sizes.push_back(atoll(argv[i]));
    if(sizes.empty()) sizes = {170000, 2606329, 20700000};
    for(int64_t n : sizes) {
        bench<float>("float", n, true);
        bench<float>("float", n, false);
        bench<double>("double", n, false);
        printf("\n");
    }
    return 0;
}
