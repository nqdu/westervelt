#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#ifdef WSEM_USE_GPU
#include <cuda_runtime.h>
#endif

#include <fmt/base.h>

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
#ifdef WSEM_USE_GPU
    if(! GPU_MODE) return; 

    // Select the device FIRST. cudaStreamCreate() binds the new stream to
    // whatever device is current, so creating it before cudaSetDevice() gives
    // every rank a stream on device 0 while ranks 1.. go on to compute
    // elsewhere. That is invisible at one rank and wrong at more than one.
    int rank = mpi::rank();
    const int dev_count = device_count();

    if(dev_count == 0) {
        mpi::abort("No CUDA-capable devices found, but GPU_MODE is enabled.");
    }
    const int dev_id = rank % dev_count;
    // checked: an unchecked cudaSetDevice that fails leaves device 0 current
    // while every later allocation is assumed to be on dev_id
    if(cudaSetDevice(dev_id) != cudaSuccess) {
        mpi::abort("cudaSetDevice failed for the device this rank was assigned.");
    }

    cudaStream_t st_compute, st_copy;
    st_compute = cudaStreamDefault;
    // non-blocking: a stream with default flags would serialize with the default
    // stream above, so copies could never overlap kernels. Ordering between the two
    // streams is therefore explicit (see the events in WavefieldIO).
    if(cudaStreamCreateWithFlags(&st_copy, cudaStreamNonBlocking) != cudaSuccess) {
        mpi::abort("cudaStreamCreateWithFlags failed for the copy stream.");
    }
    stream_compute = reinterpret_cast<int64_t>(st_compute);
    stream_copy = reinterpret_cast<int64_t>(st_copy);

    // get gpu info. Query the device this rank actually selected, not device 0:
    // on a multi-GPU node the two differ and the banner would describe a device
    // this rank never touches.
    cudaDeviceProp prop;
    if(cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess) {
        mpi::abort("cudaGetDeviceProperties failed for the selected device.");
    }
    if(rank == 0) {
        fmt::print("\nInitializing GPU resources...\n");
        // print the parsed properties
        fmt::print("\n--- Device {}: {} ---\n", dev_id, prop.name);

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
#ifdef WSEM_USE_GPU
    if(! GPU_MODE) return;
    cudaStream_t stream_cpy = reinterpret_cast<cudaStream_t>(stream_copy);
    cudaStreamDestroy(stream_cpy);
#endif
}

} // namespace detail

/**
 * @brief number of usable CUDA devices, 0 if there are none
 *
 * Returns 0 for a build without GPU support and for a runtime that reports no
 * device -- no driver installed, or no hardware. Never aborts, so it is safe to
 * call before deciding whether GPU work is possible at all.
 *
 * The status check is the point of this function. cudaGetDeviceCount leaves its
 * out-parameter UNTOUCHED when it fails, so an unchecked call yields whatever
 * was on the stack; that stale nonzero value then walks straight past any
 * "do we have a GPU" guard and the failure resurfaces much later as a
 * std::bad_alloc out of the first device allocation.
 */
int device_count()
{
#ifdef WSEM_USE_GPU
    int count = 0;
    if(cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
#else
    return 0;
#endif
}

void initialize (bool has_gpu)
{
    GPU_MODE = has_gpu;

    detail::manager_.init();
}

void sync_copy_stream()
{
#ifdef WSEM_USE_GPU
    if(! GPU_MODE) return;
    auto stream_cpy = reinterpret_cast<cudaStream_t>(stream_copy);
    cudaStreamSynchronize(stream_cpy);
#endif
}

void sync_compute_stream()
{
#ifdef WSEM_USE_GPU
    if(! GPU_MODE) return;
    auto stream_cmp = reinterpret_cast<cudaStream_t>(stream_compute);
    cudaStreamSynchronize(stream_cmp);
#endif  
}

} // namespace gpu

} // namespace WaveSem3D