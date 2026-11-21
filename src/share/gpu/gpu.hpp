#ifndef _WSEM_GPU_H
#define _WSEM_GPU_H

// The host-side GPU API. Vendor-free: no CUDA or HIP header is reachable from
// here, so every host .cpp includes only this file. The one backend file,
// share/gpu/resource.cpp, implements it for CUDA and HIP (the vendor header
// comes from share/gpu/utils.cuh, which only the .cu files, resource.cpp and
// MemoryPool.cpp include). The Metal backend is share/gpu/resource_metal.cpp;
// its launch primitives are declared at the end, METAL only.
//
// Everything below the stream/initialize block exists only in a GPU build
// (WSEM_USE_GPU): a CPU build that calls it fails to link, which is the point.

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace WaveSem3D
{

namespace gpu {

extern bool GPU_MODE;
constexpr int NGLL3PAD = 128; // padded number of GLL points per element (for GPU memory alignment)

// streams used
extern int64_t stream_compute;
extern int64_t stream_copy;

namespace detail {

struct gpuResourceManager {
    gpuResourceManager() = default;
    ~gpuResourceManager();

    void init();
};

extern gpuResourceManager manager_;

} // namespace detail


int device_count(); // number of usable GPU devices, 0 if none (or if built without GPU support)

void initialize (bool has_gpu); // global initialization of GPU resources, including streams and device selection

/// the GPU backend this build was compiled for; None in a CPU build
enum class Backend { Cuda, Hip, Metal, None };
Backend backend();

void sync_copy_stream(); // synchronize the copy stream
void sync_compute_stream(); // synchronize the compute stream

// ---------------------------------------------------------------------------
//  Byte-level backend API (resource.cpp)
// ---------------------------------------------------------------------------

/// status of a backend call: the vendor's error code, 0 on success
using Error = int;
constexpr Error success = 0;

/// the vendor's message for `code`
const char* error_string(Error code);

/// print "GPU Failed: <message>, file <file> line <line>" and exit(1) unless code == success
void check(Error code, const char *file, int line);

// abort with the call site when a backend call fails
#define gpuErrchk(ans) { ::WaveSem3D::gpu::check(static_cast<::WaveSem3D::gpu::Error>(ans), __FILE__, __LINE__); }

/// direction of a copy, named after the vendor kinds
enum class MemcpyKind { HostToHost, HostToDevice, DeviceToHost, DeviceToDevice };

/// what a pointer points at, as the runtime reports it
enum class PointerKind {
    Host,      // pageable host memory the runtime does not know (or the query failed)
    Pinned,    // page-locked host memory from malloc_pinned
    Device,    // device memory from malloc_device
    Managed    // managed memory (never allocated by this code)
};

Error malloc_device(void **ptr, std::size_t bytes);
Error malloc_pinned(void **ptr, std::size_t bytes);
Error free_device(void *ptr);
Error free_pinned(void *ptr);

/// blocking copy on the legacy default stream (device-to-device only queues)
Error memcpy(void *dst, const void *src, std::size_t bytes, MemcpyKind kind);
/// copy queued on `stream`, without blocking the host
Error memcpy_async(void *dst, const void *src, std::size_t bytes, MemcpyKind kind, int64_t stream);

/// 2-D copy of `height` rows of `width` bytes; dpitch/spitch are the row strides in bytes
Error memcpy2d(void *dst, std::size_t dpitch, const void *src, std::size_t spitch,
               std::size_t width, std::size_t height, MemcpyKind kind);
Error memcpy2d_async(void *dst, std::size_t dpitch, const void *src, std::size_t spitch,
                     std::size_t width, std::size_t height, MemcpyKind kind, int64_t stream);

/// block the host until all work queued on `stream` has finished
Error stream_synchronize(int64_t stream);

/// classify `ptr`; a failed query (pageable memory on some runtimes) is Host, with the error cleared
PointerKind pointer_kind(const void *ptr);

/// an opaque event handle; empty until event_create
struct Event {
    void *handle = nullptr;
    explicit operator bool() const { return handle != nullptr; }
};

Error event_create(Event &ev);
Error event_destroy(Event &ev);                 // also resets ev to empty
Error event_record(Event ev, int64_t stream);
Error event_synchronize(Event ev);
Error stream_wait_event(int64_t stream, Event ev); // later work on `stream` waits for ev

// ---------------------------------------------------------------------------
//  Typed wrappers (element counts, not bytes)
// ---------------------------------------------------------------------------

template <typename T>
Error allocate(T *&ptr, std::size_t size)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::allocate only supports arithmetic types");
    void *p = nullptr;
    const Error err = malloc_device(&p, size * sizeof(T));
    ptr = static_cast<T*>(p);
    return err;
}

template <typename T>
Error allocateHost(T *&ptr, std::size_t size)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::allocateHost only supports arithmetic types");
    void *p = nullptr;
    const Error err = malloc_pinned(&p, size * sizeof(T));
    ptr = static_cast<T*>(p);
    return err;
}

template <typename T>
Error copy(T *dst, const T *src, std::size_t size, int dev2host)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::copy only supports arithmetic types");
    const MemcpyKind kind = dev2host ? MemcpyKind::DeviceToHost : MemcpyKind::HostToDevice;
    return memcpy(dst, src, size * sizeof(T), kind);
}

// asynchronous version of gpu::copy, queued on `stream`
template <typename T>
Error copyAsync(T *dst, const T *src, std::size_t size, int dev2host, int64_t stream)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::copyAsync only supports arithmetic types");
    const MemcpyKind kind = dev2host ? MemcpyKind::DeviceToHost : MemcpyKind::HostToDevice;
    return memcpy_async(dst, src, size * sizeof(T), kind, stream);
}

// 2-D host<->device copy of `height` rows of `width` elements. The pitches are
// the row strides of each side in BYTES, given by the caller: nothing here
// guesses the padding of the device rows.
template <typename T>
Error copy2D(T *dst, std::size_t dpitch, const T *src, std::size_t spitch,
             std::size_t width, std::size_t height, int dev2host)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::copy2D only supports arithmetic types");
    const MemcpyKind kind = dev2host ? MemcpyKind::DeviceToHost : MemcpyKind::HostToDevice;
    return memcpy2d(dst, dpitch, src, spitch, width * sizeof(T), height, kind);
}

template <typename T>
Error copy2DAsync(T *dst, std::size_t dpitch, const T *src, std::size_t spitch,
                  std::size_t width, std::size_t height, int dev2host, int64_t stream)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::copy2DAsync only supports arithmetic types");
    const MemcpyKind kind = dev2host ? MemcpyKind::DeviceToHost : MemcpyKind::HostToDevice;
    return memcpy2d_async(dst, dpitch, src, spitch, width * sizeof(T), height, kind, stream);
}

#if defined(WSEM_USE_GPU) && defined(WSEM_GPU_METAL)
// Launch primitives of the Metal backend (resource_metal.cpp), used by
// gpu::metal::launch in kernels/metal/common.h.
namespace metal {

/// the MTL::Buffer holding ptr (any address inside an allocation of this API),
/// at ptr's offset, into buffer slot `slot`; nullptr binds a dummy buffer
void bind_buffer(const void *ptr, int slot);
/// `bytes` of `data` as an inline constant buffer at `slot`
void bind_params(const void *data, std::size_t bytes, int slot);
/// run kernel `name` on grid x block threads, `shmem` bytes at [[threadgroup(0)]]
void dispatch(const char *name, int grid, int block, std::size_t shmem);

} // namespace metal
#endif

} // namespace gpu

} // namespace WaveSem3D

#endif
