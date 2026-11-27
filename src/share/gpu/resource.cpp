// The CUDA/HIP backend file: implements share/gpu/gpu.hpp for CUDA and HIP.
// A CPU build compiles only the stubs (GPU_MODE, the stream ids,
// device_count() == 0, ...). Under WSEM_GPU_METAL only the globals,
// initialize() and backend() come from here; resource_metal.cpp has the rest.

#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#if defined(WSEM_USE_GPU) && !defined(WSEM_GPU_METAL)
#include "share/gpu/utils.cuh"   // the vendor runtime header

// Runtime names: HIP's hipX is CUDA's cudaX for every name written GPU(X)
// below. The few that differ by more than the prefix (pinned host memory,
// device properties, pointer attributes, clock-rate attributes) are #ifdef'd
// where they are used.
#ifdef WSEM_GPU_HIP
#define GPU(name) hip##name
#else
#define GPU(name) cuda##name
#endif
#endif

#include <cstdio>
#include <cstdlib>
#include <fmt/base.h>

namespace WaveSem3D
{

namespace gpu {

bool GPU_MODE = false;
int64_t stream_compute = 0;
int64_t stream_copy = 1;


namespace detail {

gpuResourceManager manager_;

} // namespace detail

void initialize (bool has_gpu)
{
    GPU_MODE = has_gpu;

    detail::manager_.init();
}

Backend backend()
{
#if !defined(WSEM_USE_GPU)
    return Backend::None;
#elif defined(WSEM_GPU_METAL)
    return Backend::Metal;
#elif defined(WSEM_GPU_HIP)
    return Backend::Hip;
#else
    return Backend::Cuda;
#endif
}

#ifndef WSEM_GPU_METAL

namespace detail {

void
gpuResourceManager::init()
{
#ifdef WSEM_USE_GPU
    if(! GPU_MODE) return;

    // Select the device FIRST. Creating a stream binds it to whatever device is
    // current, so creating it before SetDevice() gives every rank a stream
    // on device 0 while ranks 1.. go on to compute elsewhere. That is
    // invisible at one rank and wrong at more than one.
    int rank = mpi::rank();
    const int dev_count = device_count();

    if(dev_count == 0) {
        mpi::abort("No GPU devices found, but GPU_MODE is enabled.");
    }
    const int dev_id = rank % dev_count;
    // checked: an unchecked SetDevice that fails leaves device 0 current
    // while every later allocation is assumed to be on dev_id
    if(GPU(SetDevice)(dev_id) != GPU(Success)) {
        mpi::abort("SetDevice failed for the device this rank was assigned.");
    }

    // compute: the legacy default (null) stream
    GPU(Stream_t) st_compute = nullptr, st_copy;
    // non-blocking: a stream with default flags would serialize with the default
    // stream above, so copies could never overlap kernels. Ordering between the two
    // streams is therefore explicit (see the events in WavefieldIO).
    if(GPU(StreamCreateWithFlags)(&st_copy, GPU(StreamNonBlocking)) != GPU(Success)) {
        mpi::abort("StreamCreateWithFlags failed for the copy stream.");
    }
    stream_compute = reinterpret_cast<int64_t>(st_compute);
    stream_copy = reinterpret_cast<int64_t>(st_copy);

    // get gpu info. Query the device this rank actually selected, not device 0:
    // on a multi-GPU node the two differ and the banner would describe a device
    // this rank never touches.
#ifdef WSEM_GPU_HIP
    hipDeviceProp_t prop;
#else
    cudaDeviceProp prop;
#endif
    if(GPU(GetDeviceProperties)(&prop, dev_id) != GPU(Success)) {
        mpi::abort("GetDeviceProperties failed for the selected device.");
    }
    // the clock rates are device attributes: the device-property fields of the
    // same name are deprecated in CUDA 12 and removed in CUDA 13
    int clock_khz = 0, mem_clock_khz = 0;
#ifdef WSEM_GPU_HIP
    (void)hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeClockRate, dev_id);
    (void)hipDeviceGetAttribute(&mem_clock_khz, hipDeviceAttributeMemoryClockRate, dev_id);

    // The device code exists only for the archs CMake built (WSEM_HIP_ARCH_LIST,
    // features stripped), and gpu::warp_size was fixed from them. Refuse any
    // other device now, rather than with "invalid device function" later.
    {
        std::string arch = prop.gcnArchName;            // e.g. gfx90a:sramecc+:xnack-
        arch = arch.substr(0, arch.find(':'));
        const std::string built = "," + std::string(WSEM_HIP_ARCH_LIST) + ",";
        if(built.find("," + arch + ",") == std::string::npos) {
            mpi::abort_rank(rank, "GPU device " + std::to_string(dev_id) + " is " + arch
                            + ", but this build has device code only for " + WSEM_HIP_ARCH_LIST
                            + ". Reconfigure with -DWSEM_HIP_ARCH=\"" + arch
                            + "\" (or empty/native on this machine) and rebuild.");
        }
    }
#else
    (void)cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev_id);
    (void)cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev_id);
#endif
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
        fmt::print("  GPU Clock Rate:              {} MHz\n", clock_khz / 1000.0);
        fmt::print("  Memory Clock Rate:           {} MHz\n", mem_clock_khz / 1000.0);
        fmt::print("  Memory Bus Width:            {} bits\n", prop.memoryBusWidth);
    }
#endif
}

gpuResourceManager::~gpuResourceManager()
{
#ifdef WSEM_USE_GPU
    if(! GPU_MODE) return;
    (void)GPU(StreamDestroy)((GPU(Stream_t))stream_copy);
#endif
}

} // namespace detail

/**
 * @brief number of usable GPU devices, 0 if there are none
 *
 * Returns 0 for a build without GPU support and for a runtime that reports no
 * device -- no driver installed, or no hardware. Never aborts, so it is safe to
 * call before deciding whether GPU work is possible at all.
 *
 * The status check is the point of this function. GetDeviceCount leaves its
 * out-parameter UNTOUCHED when it fails, so an unchecked call yields whatever
 * was on the stack; that stale nonzero value then walks straight past any
 * "do we have a GPU" guard and the failure resurfaces much later as a
 * std::bad_alloc out of the first device allocation.
 */
int device_count()
{
#ifdef WSEM_USE_GPU
    int count = 0;
    if(GPU(GetDeviceCount)(&count) != GPU(Success)) return 0;
    return count;
#else
    return 0;
#endif
}

void sync_copy_stream()
{
#ifdef WSEM_USE_GPU
    if(! GPU_MODE) return;
    (void)GPU(StreamSynchronize)((GPU(Stream_t))stream_copy);
#endif
}

void sync_compute_stream()
{
#ifdef WSEM_USE_GPU
    if(! GPU_MODE) return;
    (void)GPU(StreamSynchronize)((GPU(Stream_t))stream_compute);
#endif
}

#ifdef WSEM_USE_GPU

// ---------------------------------------------------------------------------
//  Byte-level API of gpu.hpp
// ---------------------------------------------------------------------------

namespace {

GPU(MemcpyKind) native_kind(MemcpyKind kind)
{
    switch(kind) {
        case MemcpyKind::HostToHost:     return GPU(MemcpyHostToHost);
        case MemcpyKind::HostToDevice:   return GPU(MemcpyHostToDevice);
        case MemcpyKind::DeviceToHost:   return GPU(MemcpyDeviceToHost);
        case MemcpyKind::DeviceToDevice: return GPU(MemcpyDeviceToDevice);
    }
    return GPU(MemcpyHostToHost);
}

GPU(Event_t) native_event(Event ev)
{
    return static_cast<GPU(Event_t)>(ev.handle);
}

} // namespace

const char* error_string(Error code)
{
    return GPU(GetErrorString)(static_cast<GPU(Error_t)>(code));
}

void check(Error code, const char *file, int line)
{
    if (code != success) {
        printf("GPU Failed: %s, file %s line %d\n", error_string(code), file, line);
        exit(1);
    }
}

Error malloc_device(void **ptr, std::size_t bytes)
{
    return GPU(Malloc)(ptr, bytes);
}

Error malloc_pinned(void **ptr, std::size_t bytes)
{
#ifdef WSEM_GPU_HIP
    return hipHostMalloc(ptr, bytes);
#else
    return cudaMallocHost(ptr, bytes);
#endif
}

Error free_device(void *ptr)
{
    return GPU(Free)(ptr);
}

Error free_pinned(void *ptr)
{
#ifdef WSEM_GPU_HIP
    return hipHostFree(ptr);
#else
    return cudaFreeHost(ptr);
#endif
}

Error memcpy(void *dst, const void *src, std::size_t bytes, MemcpyKind kind)
{
    return GPU(Memcpy)(dst, src, bytes, native_kind(kind));
}

Error memcpy_async(void *dst, const void *src, std::size_t bytes, MemcpyKind kind, int64_t stream)
{
    return GPU(MemcpyAsync)(dst, src, bytes, native_kind(kind), (GPU(Stream_t))stream);
}

Error memcpy2d(void *dst, std::size_t dpitch, const void *src, std::size_t spitch,
               std::size_t width, std::size_t height, MemcpyKind kind)
{
    return GPU(Memcpy2D)(dst, dpitch, src, spitch, width, height, native_kind(kind));
}

Error memcpy2d_async(void *dst, std::size_t dpitch, const void *src, std::size_t spitch,
                     std::size_t width, std::size_t height, MemcpyKind kind, int64_t stream)
{
    return GPU(Memcpy2DAsync)(dst, dpitch, src, spitch, width, height, native_kind(kind),
                                 (GPU(Stream_t))stream);
}

Error stream_synchronize(int64_t stream)
{
    return GPU(StreamSynchronize)((GPU(Stream_t))stream);
}

// Pageable (unregistered) host memory makes the query report an unregistered
// type, or return an error on older runtimes (and, on ROCm, the behaviour has
// varied between releases). Either way it is not device memory, so a failure is
// cleared -- the error would otherwise be sticky -- and reported as Host. This
// keeps plain std::vector host buffers usable as copy endpoints.
PointerKind pointer_kind(const void *ptr)
{
#ifdef WSEM_GPU_HIP
    hipPointerAttribute_t attr{};
#else
    cudaPointerAttributes attr{};
#endif
    if (GPU(PointerGetAttributes)(&attr, ptr) != GPU(Success)) {
        (void)GPU(GetLastError)();   // clear the sticky error
        return PointerKind::Host;
    }
    switch (attr.type) {
        case GPU(MemoryTypeDevice):  return PointerKind::Device;
        case GPU(MemoryTypeHost):    return PointerKind::Pinned;
        case GPU(MemoryTypeManaged): return PointerKind::Managed;
        default:                   return PointerKind::Host;
    }
}

Error event_create(Event &ev)
{
    GPU(Event_t) e;
    const Error err = GPU(EventCreate)(&e);
    ev.handle = (err == success) ? static_cast<void*>(e) : nullptr;
    return err;
}

Error event_destroy(Event &ev)
{
    const Error err = GPU(EventDestroy)(native_event(ev));
    ev.handle = nullptr;
    return err;
}

Error event_record(Event ev, int64_t stream)
{
    return GPU(EventRecord)(native_event(ev), (GPU(Stream_t))stream);
}

Error event_synchronize(Event ev)
{
    return GPU(EventSynchronize)(native_event(ev));
}

Error stream_wait_event(int64_t stream, Event ev)
{
    return GPU(StreamWaitEvent)((GPU(Stream_t))stream, native_event(ev), 0);
}

#endif // WSEM_USE_GPU

#endif // !WSEM_GPU_METAL

} // namespace gpu

} // namespace WaveSem3D
