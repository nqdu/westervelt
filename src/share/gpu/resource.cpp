#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#ifdef USE_GPU
#include <cuda_runtime.h>
#endif

#include <fmt/core.h>

namespace WaveSem3D
{

namespace gpu {

bool GPU_MODE = false;
int64_t stream_compute = 0;
int64_t stream_copy = 1;


namespace detail {

gpuResourceManager manager_;

void
gpuResourceManager::init()
{
#ifdef USE_GPU
    if(! GPU_MODE) return; 

    cudaStream_t st_compute, st_copy;
    st_compute = cudaStreamDefault;
    cudaStreamCreate(&st_copy);
    stream_compute = reinterpret_cast<int64_t>(st_compute);
    stream_copy = reinterpret_cast<int64_t>(st_copy);

    // allocate jobs to each gpu on this node
    int rank = mpi::rank();
    int dev_count;
    cudaGetDeviceCount(&dev_count);

    if(dev_count == 0) {
        mpi::abort("No CUDA-capable devices found, but GPU_MODE is enabled.");
    }
    cudaSetDevice(rank % dev_count);

    // get gpu info 
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if(rank == 0) {
        fmt::print("\nInitializing GPU resources...\n");
        // print the parsed properties
        fmt::print("\n--- Device {}: {} ---\n", rank % dev_count, prop.name);

        // Compute Capability
        fmt::print("  Compute Capability:          {}.{}\n", prop.major, prop.minor);

        // Memory Info (Convert bytes to Megabytes / Gigabytes)
        double totalGlobalMemGB = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
        fmt::print("  Total Global Memory:         {} GB\n", totalGlobalMemGB);
        fmt::print("  Shared Memory per Block:     {} KB\n", prop.sharedMemPerBlock / 1024.0);
        fmt::print("  Registers per Block:         {}\n", prop.regsPerBlock);

        // Multiprocessor architecture
        fmt::print("  Warp Size:                   {} threads\n", prop.warpSize);
        fmt::print("  Multiprocessor (SM) Count:   {}\n", prop.multiProcessorCount);
        fmt::print("  Max Threads per Block:       {}\n", prop.maxThreadsPerBlock);

        // Max Threads Dimension constraints
        fmt::print("  Max Block Dimensions:        [{}, {}, {}]\n",
                   prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);

        fmt::print("  Max Grid Dimensions:         [{}, {}, {}]\n",
                   prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);

        // Clock rate (Convert kHz to MHz)
        fmt::print("  GPU Clock Rate:              {} MHz\n", prop.clockRate / 1000.0);
        fmt::print("  Memory Clock Rate:           {} MHz\n", prop.memoryClockRate / 1000.0);
        fmt::print("  Memory Bus Width:            {} bits\n", prop.memoryBusWidth);
    }
#endif
}

gpuResourceManager::~gpuResourceManager()
{
#ifdef USE_GPU
    if(! GPU_MODE) return;
    cudaStream_t stream_cpy = reinterpret_cast<cudaStream_t>(stream_copy);
    cudaStreamDestroy(stream_cpy);
#endif
}

} // namespace detail

void initialize (bool has_gpu)
{
    GPU_MODE = has_gpu;

    detail::manager_.init();
}

void sync_copy_stream()
{
#ifdef USE_GPU
    if(! GPU_MODE) return;
    auto stream_cpy = reinterpret_cast<cudaStream_t>(stream_copy);
    cudaStreamSynchronize(stream_cpy);
#endif
}

void sync_compute_stream()
{
#ifdef USE_GPU
    if(! GPU_MODE) return;
    auto stream_cmp = reinterpret_cast<cudaStream_t>(stream_compute);
    cudaStreamSynchronize(stream_cmp);
#endif  
}

} // namespace gpu

} // namespace WaveSem3D