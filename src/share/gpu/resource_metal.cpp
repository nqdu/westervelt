// The Metal backend file: implements share/gpu/gpu.hpp, including its METAL
// launch primitives (gpu::metal::bind_buffer / bind_params / dispatch, used by
// gpu::metal::launch in kernels/metal/common.h), on metal-cpp. Compiled only for WSEM_GPU_BACKEND=METAL; the
// globals, initialize() and backend() stay in resource.cpp.
//
// Model (plan 4.3):
// - One device and one command queue. Both stream ids map to that queue, so
//   work is in submission order and there is nothing to overlap.
// - Every allocation (device or pinned) is a StorageModeShared MTL::Buffer and
//   the pointer handed out is its contents(). A registry, sorted by base
//   address, maps any pointer inside an allocation to (buffer, offset).
// - Launches are encoded into one open command buffer / compute encoder and
//   committed only at a sync point: stream_synchronize, any copy,
//   event_synchronize, or a host fill (MemoryPool.cpp). Events are therefore
//   no-ops apart from event_synchronize, which is a full sync.
// - Kernels come from wsem.metallib, next to the executable or at
//   $WSEM_METALLIB; a name missing from it aborts at its first launch.
//
// This is the one translation unit with the metal-cpp implementation macros.

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <mach-o/dyld.h>   // _NSGetExecutablePath

#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <string>
#include <unordered_map>

#include <fmt/base.h>

namespace WaveSem3D
{

namespace gpu {

namespace {

// error codes of this backend (gpu::Error); 0 is success
enum : Error {
    err_alloc = 1,      // newBuffer failed
    err_unknown_ptr,    // a pointer no allocation of this backend contains
    err_command,        // a command buffer completed with an error
};

struct Allocation {
    MTL::Buffer *buffer;
    std::size_t bytes;
    PointerKind kind;
};

struct State {
    MTL::Device *device = nullptr;
    MTL::CommandQueue *queue = nullptr;
    MTL::Library *library = nullptr;
    MTL::Buffer *dummy = nullptr;            // bound for null pointers (empty Views)

    MTL::CommandBuffer *cmd = nullptr;       // the open command buffer, or none
    MTL::ComputeCommandEncoder *enc = nullptr;

    std::unordered_map<std::string, MTL::ComputePipelineState*> pipelines;
    bool width_checked = false;

    std::map<std::uintptr_t, Allocation> registry;   // base address -> allocation
};

State &st()
{
    static State s;
    return s;
}

/// the allocation containing p (p may be one past its end, for empty sub-views), or null
const std::pair<const std::uintptr_t, Allocation> *find_allocation(const void *p)
{
    auto &reg = st().registry;
    const auto a = reinterpret_cast<std::uintptr_t>(p);
    auto it = reg.upper_bound(a);
    if(it == reg.begin()) return nullptr;
    --it;
    if(a - it->first > it->second.bytes) return nullptr;
    return &*it;
}

/// open the command buffer and its compute encoder if none is open
MTL::ComputeCommandEncoder *encoder()
{
    State &s = st();
    if(s.enc == nullptr) {
        NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
        s.cmd = s.queue->commandBuffer()->retain();
        s.enc = s.cmd->computeCommandEncoder()->retain();
        pool->release();
    }
    return s.enc;
}

/// commit the open command buffer, if any, and wait for it
Error flush()
{
    State &s = st();
    if(s.cmd == nullptr) return success;
    s.enc->endEncoding();
    s.cmd->commit();
    s.cmd->waitUntilCompleted();
    Error err = success;
    if(s.cmd->status() == MTL::CommandBufferStatusError) {
        NS::Error *e = s.cmd->error();
        std::fprintf(stderr, "Metal command buffer failed: %s\n",
                     e ? e->localizedDescription()->utf8String() : "(no description)");
        err = err_command;
    }
    s.enc->release();
    s.cmd->release();
    s.enc = nullptr;
    s.cmd = nullptr;
    return err;
}

/// the pipeline of kernel `name`, created on first use
MTL::ComputePipelineState *pipeline(const char *name)
{
    State &s = st();
    auto it = s.pipelines.find(name);
    if(it != s.pipelines.end()) return it->second;

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Function *fn = s.library->newFunction(NS::String::string(name, NS::UTF8StringEncoding));
    if(fn == nullptr) {
        mpi::abort(std::string(name) + ": not implemented on the Metal backend\n");
    }
    NS::Error *err = nullptr;
    MTL::ComputePipelineState *pso = s.device->newComputePipelineState(fn, &err);
    fn->release();
    if(pso == nullptr) {
        mpi::abort(std::string(name) + ": pipeline creation failed: " +
                   (err ? err->localizedDescription()->utf8String() : "(no description)") + "\n");
    }
    pool->release();

    // WSEM_WARP_SIZE (the reductions' lane count) must be the SIMD-group width
    if(!s.width_checked) {
        if(pso->threadExecutionWidth() != static_cast<NS::UInteger>(WSEM_WARP_SIZE)) {
            mpi::abort("Metal: threadExecutionWidth is " + std::to_string(pso->threadExecutionWidth())
                       + ", but this build has WSEM_WARP_SIZE = " + std::to_string(WSEM_WARP_SIZE) + "\n");
        }
        s.width_checked = true;
    }
    s.pipelines.emplace(name, pso);
    return pso;
}

/// wsem.metallib: $WSEM_METALLIB, else next to the executable
std::string metallib_path()
{
    if(const char *env = std::getenv("WSEM_METALLIB")) return env;
    char buf[4096];
    std::uint32_t size = sizeof(buf);
    if(_NSGetExecutablePath(buf, &size) != 0) return "wsem.metallib";
    std::string exe(buf);
    const auto slash = exe.rfind('/');
    return (slash == std::string::npos ? std::string(".") : exe.substr(0, slash)) + "/wsem.metallib";
}

Error new_buffer(void **ptr, std::size_t bytes, PointerKind kind)
{
    *ptr = nullptr;
    if(bytes == 0) return success;
    State &s = st();
    MTL::Buffer *b = s.device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    if(b == nullptr) return err_alloc;
    *ptr = b->contents();
    s.registry.emplace(reinterpret_cast<std::uintptr_t>(*ptr), Allocation{b, bytes, kind});
    return success;
}

Error free_buffer(void *ptr)
{
    if(ptr == nullptr) return success;
    State &s = st();
    auto it = s.registry.find(reinterpret_cast<std::uintptr_t>(ptr));
    if(it == s.registry.end()) return err_unknown_ptr;
    // a launch still queued may read it
    const Error err = flush();
    it->second.buffer->release();
    s.registry.erase(it);
    return err;
}

} // namespace

// ---------------------------------------------------------------------------
//  Device, queue, library
// ---------------------------------------------------------------------------

namespace detail {

void
gpuResourceManager::init()
{
    if(! GPU_MODE) return;
    State &s = st();

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    s.device = MTL::CreateSystemDefaultDevice();
    if(s.device == nullptr) {
        mpi::abort("No Metal device found, but GPU_MODE is enabled.");
    }
    s.queue = s.device->newCommandQueue();

    const std::string path = metallib_path();
    NS::Error *err = nullptr;
    s.library = s.device->newLibrary(NS::String::string(path.c_str(), NS::UTF8StringEncoding), &err);
    if(s.library == nullptr) {
        mpi::abort("Metal: cannot load " + path + " (" +
                   (err ? err->localizedDescription()->utf8String() : "no description") +
                   "); set WSEM_METALLIB or keep wsem.metallib next to the executable\n");
    }
    s.dummy = s.device->newBuffer(16, MTL::ResourceStorageModeShared);

    if(mpi::rank() == 0) {
        fmt::print("\nInitializing GPU resources (Metal)...\n");
        fmt::print("\n--- Device: {} ---\n", s.device->name()->utf8String());
        fmt::print("  Unified Memory:              {}\n", s.device->hasUnifiedMemory());
        fmt::print("  Recommended Working Set:     {} GB\n",
                   s.device->recommendedMaxWorkingSetSize() / (1024.0 * 1024.0 * 1024.0));
        fmt::print("  Threadgroup Memory:          {} KB\n", s.device->maxThreadgroupMemoryLength() / 1024.0);
        fmt::print("  Kernel library:              {}\n", path);
    }
    pool->release();
}

gpuResourceManager::~gpuResourceManager()
{
    // finish queued work; the device objects live until the process ends, since
    // buffers held by static objects may still be freed after this
    if(GPU_MODE && st().queue != nullptr) (void)flush();
}

} // namespace detail

int device_count()
{
    MTL::Device *d = MTL::CreateSystemDefaultDevice();
    if(d == nullptr) return 0;
    d->release();
    return 1;
}

void sync_copy_stream()
{
    if(! GPU_MODE) return;
    gpuErrchk(flush());
}

void sync_compute_stream()
{
    if(! GPU_MODE) return;
    gpuErrchk(flush());
}

// ---------------------------------------------------------------------------
//  Byte-level API of gpu.hpp
// ---------------------------------------------------------------------------

const char* error_string(Error code)
{
    switch(code) {
        case success:         return "no error";
        case err_alloc:       return "Metal buffer allocation failed";
        case err_unknown_ptr: return "pointer not allocated by the Metal backend";
        case err_command:     return "Metal command buffer failed";
    }
    return "unknown Metal backend error";
}

void check(Error code, const char *file, int line)
{
    if (code != success) {
        printf("GPU Failed: %s, file %s line %d\n", error_string(code), file, line);
        exit(1);
    }
}

Error malloc_device(void **ptr, std::size_t bytes) { return new_buffer(ptr, bytes, PointerKind::Device); }
Error malloc_pinned(void **ptr, std::size_t bytes) { return new_buffer(ptr, bytes, PointerKind::Pinned); }
Error free_device(void *ptr) { return free_buffer(ptr); }
Error free_pinned(void *ptr) { return free_buffer(ptr); }

// unified memory: every copy is a host copy once the queued work is done
Error memcpy(void *dst, const void *src, std::size_t bytes, MemcpyKind)
{
    const Error err = flush();
    if(bytes > 0) std::memcpy(dst, src, bytes);
    return err;
}

Error memcpy_async(void *dst, const void *src, std::size_t bytes, MemcpyKind kind, int64_t)
{
    return memcpy(dst, src, bytes, kind);
}

Error memcpy2d(void *dst, std::size_t dpitch, const void *src, std::size_t spitch,
               std::size_t width, std::size_t height, MemcpyKind)
{
    const Error err = flush();
    for(std::size_t r = 0; r < height; ++r) {
        std::memcpy(static_cast<char*>(dst) + r * dpitch,
                    static_cast<const char*>(src) + r * spitch, width);
    }
    return err;
}

Error memcpy2d_async(void *dst, std::size_t dpitch, const void *src, std::size_t spitch,
                     std::size_t width, std::size_t height, MemcpyKind kind, int64_t)
{
    return memcpy2d(dst, dpitch, src, spitch, width, height, kind);
}

Error stream_synchronize(int64_t)
{
    return flush();
}

PointerKind pointer_kind(const void *ptr)
{
    const auto *a = find_allocation(ptr);
    return a ? a->second.kind : PointerKind::Host;
}

// one queue in submission order: an event only has to be waited on
Error event_create(Event &ev)
{
    ev.handle = new int(0);
    return success;
}

Error event_destroy(Event &ev)
{
    delete static_cast<int*>(ev.handle);
    ev.handle = nullptr;
    return success;
}

Error event_record(Event, int64_t) { return success; }
Error event_synchronize(Event) { return flush(); }
Error stream_wait_event(int64_t, Event) { return success; }

// ---------------------------------------------------------------------------
//  Launch primitives of gpu::metal::launch (kernels/metal/common.h)
// ---------------------------------------------------------------------------

namespace metal {

void bind_buffer(const void *ptr, int slot)
{
    State &s = st();
    MTL::ComputeCommandEncoder *enc = encoder();
    if(ptr == nullptr) {
        enc->setBuffer(s.dummy, 0, slot);
        return;
    }
    const auto *a = find_allocation(ptr);
    if(a == nullptr) {
        mpi::abort("Metal: a kernel argument (buffer " + std::to_string(slot) +
                   ") points at memory the Metal backend did not allocate\n");
    }
    const std::size_t offset = reinterpret_cast<std::uintptr_t>(ptr) - a->first;
    if(offset >= a->second.bytes) {       // an empty sub-view at the very end
        enc->setBuffer(s.dummy, 0, slot);
        return;
    }
    enc->setBuffer(a->second.buffer, offset, slot);
}

void bind_params(const void *data, std::size_t bytes, int slot)
{
    encoder()->setBytes(data, bytes, slot);
}

void dispatch(const char *name, int grid, int block, std::size_t shmem)
{
    if(grid <= 0) return;
    State &s = st();
    MTL::ComputePipelineState *pso = pipeline(name);
    if(static_cast<NS::UInteger>(block) > pso->maxTotalThreadsPerThreadgroup()) {
        mpi::abort(std::string(name) + ": " + std::to_string(block) + " threads per threadgroup, the pipeline allows " +
                   std::to_string(pso->maxTotalThreadsPerThreadgroup()) + "\n");
    }
    MTL::ComputeCommandEncoder *enc = encoder();
    enc->setComputePipelineState(pso);
    if(shmem > 0) {
        // the threadgroup memory length must be a multiple of 16 bytes
        const std::size_t len = (shmem + 15) / 16 * 16;
        if(len > s.device->maxThreadgroupMemoryLength()) {
            mpi::abort(std::string(name) + ": " + std::to_string(len) + " bytes of threadgroup memory\n");
        }
        enc->setThreadgroupMemoryLength(len, 0);
    }
    enc->dispatchThreadgroups(MTL::Size(grid, 1, 1), MTL::Size(block, 1, 1));
}

} // namespace metal

} // namespace gpu

} // namespace WaveSem3D
