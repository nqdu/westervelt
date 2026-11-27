#include "MemoryPool.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifdef WSEM_USE_GPU
#include "share/gpu/gpu.hpp"     // gpu::allocate / free_device / memcpy / pointer_kind / gpuErrchk
#ifndef WSEM_GPU_METAL
#include "share/gpu/utils.cuh"   // gpu::gpuStream_t, for Thrust
#include <thrust/fill.h>
#include <thrust/device_ptr.h>
#ifdef WSEM_GPU_HIP
#include <thrust/system/hip/execution_policy.h>     // rocThrust
namespace thrust_device = thrust::hip;
#else
#include <thrust/system/cuda/execution_policy.h>
namespace thrust_device = thrust::cuda;
#endif
#endif
#endif

namespace WaveSem3D
{
namespace detail
{

// ============================================================
//  Concrete allocators (byte-granular). These stay in the source
//  file so vendor (CUDA/HIP) headers never reach the public header.
// ============================================================
namespace {

struct HostAllocator final : Allocator {
    static constexpr std::size_t kAlignment = 32;

    void* allocate(std::size_t nbytes) override {
        if (nbytes == 0) return nullptr;
        // aligned_alloc requires the size to be a multiple of the alignment.
        const std::size_t aligned_bytes =
            (nbytes + kAlignment - 1) & ~(kAlignment - 1);
        void* p = std::aligned_alloc(kAlignment, aligned_bytes);
        if (!p) throw std::bad_alloc();
        return p;
    }
    void deallocate(void* ptr, std::size_t) noexcept override {
        std::free(ptr);
    }
};

#ifdef WSEM_USE_GPU
// Allocate in byte-sized units so the arithmetic-type constraint in
// gpu::allocate/allocateHost is satisfied. Each allocator knows what it handed
// out, so it frees with the matching call -- no guessing from the pointer.
struct DeviceAllocator final : Allocator {
    void* allocate(std::size_t nbytes) override {
        unsigned char* p = nullptr;
        if (gpu::allocate(p, nbytes) != gpu::success) throw std::bad_alloc();
        return p;
    }
    void deallocate(void* ptr, std::size_t) noexcept override {
        if (ptr) gpuErrchk(gpu::free_device(ptr));
    }
};

struct PinnedAllocator final : Allocator {
    void* allocate(std::size_t nbytes) override {
        unsigned char* p = nullptr;
        if (gpu::allocateHost(p, nbytes) != gpu::success) throw std::bad_alloc();
        return p;
    }
    void deallocate(void* ptr, std::size_t) noexcept override {
        if (ptr) gpuErrchk(gpu::free_pinned(ptr));
    }
};
#endif

} // namespace

std::unique_ptr<Allocator> make_allocator(MemorySpace space)
{
    switch (space) {
        case MemorySpace::Host:
            return std::make_unique<HostAllocator>();
#ifdef WSEM_USE_GPU
        case MemorySpace::Device:
            return std::make_unique<DeviceAllocator>();
        case MemorySpace::Pinned:
            return std::make_unique<PinnedAllocator>();
#else
        case MemorySpace::Device:
        case MemorySpace::Pinned:
            throw std::runtime_error(
                "make_allocator — GPU support not compiled in (define WSEM_USE_GPU)");
#endif
    }
    throw std::runtime_error("make_allocator — unknown MemorySpace");
}

#ifdef WSEM_USE_GPU
// True if `p` points at device memory. Anything else -- pinned, managed, or
// pageable host memory the runtime does not know (see gpu::pointer_kind) -- is
// treated as host, which keeps plain std::vector buffers usable as copy endpoints.
static bool is_device_ptr_(const void* p) {
    return gpu::pointer_kind(p) == gpu::PointerKind::Device;
}
#endif

// ============================================================
//  deep_copy_impl_ — byte-wise copy between two 1-D views, used by the
//  detail::deep_copy<> template in tensor.hpp. Lives here (in shared) alongside
//  the allocators so the host/device memory machinery is in one place; the GPU
//  path is guarded by WSEM_USE_GPU and only taken when gpu::GPU_MODE is set.
// ============================================================
void deep_copy_impl_(View<char,1> dst, View<const char,1> src, int64_t stream_id) {
    if (dst.extent(0) != src.extent(0)) {
        throw std::runtime_error("deep_copy: source and destination views must have the same size");
    }

    // if pointers are identical, no need to copy
    if (dst.data_handle() == src.data_handle()) {
        return;
    }

    bool is_allocated_on_device = false;
#ifdef WSEM_USE_GPU
    if (gpu::GPU_MODE) {
        // GPU implementation. Classify each pointer as device or host; anything
        // that is not device memory (e.g. a plain std::vector) counts as host.
        const bool dst_dev = is_device_ptr_(dst.data_handle());
        const bool src_dev = is_device_ptr_(src.data_handle());

        gpu::MemcpyKind kind;
        if (dst_dev && src_dev)       kind = gpu::MemcpyKind::DeviceToDevice;
        else if (dst_dev && !src_dev) kind = gpu::MemcpyKind::HostToDevice;
        else if (!dst_dev && src_dev) kind = gpu::MemcpyKind::DeviceToHost;
        else                          kind = gpu::MemcpyKind::HostToHost;

        if(stream_id == -1) {
            // no stream: a blocking copy on the default stream. It blocks the host unless
            // both sides are device memory: device-to-device only queues, in stream order.
            gpuErrchk(gpu::memcpy(dst.data_handle(), src.data_handle(), dst.extent(0)*sizeof(char), kind));
        } else {
            // a non-blocking copy if a stream is provided
            gpuErrchk(gpu::memcpy_async(dst.data_handle(), src.data_handle(), dst.extent(0)*sizeof(char), kind, stream_id));
        }
        is_allocated_on_device = true;
    }
#endif

    if (!is_allocated_on_device) {
        // CPU implementation
        std::copy(src.data_handle(), src.data_handle() + src.extent(0), dst.data_handle());
    }
}

// ============================================================
//  deep_copy2D_impl_ — 2-D copy honouring a padded device row pitch. Host<->
//  device transfers go through gpu::copy2D(Async), which maps the packed host
//  rows onto the padded device rows; device<->device and host<->host keep the
//  same layout, so they reuse the contiguous deep_copy_impl_.
// ============================================================
void deep_copy2D_impl_(View<char,2> dst, View<const char,2> src, int64_t stream_id) {
    const std::size_t height        = dst.extent(0);
    const std::size_t dst_row_bytes = dst.extent(1);
    const std::size_t src_row_bytes = src.extent(1);
    if (height == 0 || dst_row_bytes == 0 || src_row_bytes == 0) {
        return;
    }

#ifdef WSEM_USE_GPU
    if (gpu::GPU_MODE) {
        const bool dst_dev = is_device_ptr_(dst.data_handle());
        const bool src_dev = is_device_ptr_(src.data_handle());

        // only host<->device crosses the packed/padded boundary and needs a 2-D copy;
        // min() bytes per row are transferred. The pitches are each side's own row
        // stride, i.e. the views' second extent: the padded device row and the
        // packed host row.
        if (dst_dev != src_dev) {
            const std::size_t row_bytes = std::min(dst_row_bytes, src_row_bytes);
            const std::size_t dpitch = dst_row_bytes;
            const std::size_t spitch = src_row_bytes;
            const int dev2host = (src_dev && !dst_dev) ? 1 : 0;
            if (stream_id == -1) {
                gpuErrchk(gpu::copy2D(dst.data_handle(), dpitch, src.data_handle(), spitch,
                                      row_bytes, height, dev2host));
            } else {
                gpuErrchk(gpu::copy2DAsync(dst.data_handle(), dpitch, src.data_handle(), spitch,
                                           row_bytes, height, dev2host, stream_id));
            }
            return;
        }
    }
#endif

    // same memory space (or non-GPU build): a padded row stride only makes sense
    // across the host/device boundary, so here both sides must have identical size
    // and the copy is a single contiguous transfer through deep_copy_impl_.
    if (dst_row_bytes != src_row_bytes) {
        throw std::runtime_error(
            "deep_copy2D: same-space copy requires matching row strides (equal total size)");
    }
    deep_copy_impl_(
        View<char,1>(dst.data_handle(), height * dst_row_bytes),
        View<const char,1>(src.data_handle(), height * src_row_bytes),
        stream_id);
}

// ============================================================
//  fill_impl_ — set every element of a contiguous 1-D view to `value`, backing
//  the detail::fill<> wrapper in tensor.hpp. Host uses std::fill; device memory
//  uses thrust::fill (this TU is compiled as device code under CUDA/HIP builds, see
//  the share CMakeLists), or std::fill after a sync under METAL. Explicitly
//  instantiated below for the element types in use.
// ============================================================
template<typename T>
void fill_impl_(View<T,1> dst, T value, int64_t stream_id) {
    const std::size_t n = dst.extent(0);
    if (n == 0) return;
    T* d = dst.data_handle();

#if defined(WSEM_USE_GPU) && defined(WSEM_GPU_METAL)
    // device memory is shared with the host: wait for the queued work on it,
    // then fill from the host (a queued fill becomes a blocking one)
    if (gpu::GPU_MODE && is_device_ptr_(d)) {
        gpuErrchk(gpu::stream_synchronize(stream_id == -1 ? gpu::stream_compute : stream_id));
        std::fill(d, d + n, value);
        return;
    }
#elif defined(WSEM_USE_GPU)
    if (gpu::GPU_MODE && is_device_ptr_(d)) {
        thrust::device_ptr<T> p(d);
        if (stream_id == -1) {
            // blocking, on the default stream: par waits for the stream to finish
            thrust::fill(thrust_device::par.on((gpu::gpuStream_t)0), p, p + n, value);
        } else {
            // queued: par_nosync returns without waiting for the stream
            thrust::fill(thrust_device::par_nosync.on((gpu::gpuStream_t)stream_id), p, p + n, value);
        }
        return;
    }
#endif

    std::fill(d, d + n, value);
}

// Explicit instantiations for the element types fill() is used with (Real is
// float or double per numerical.hpp; int for connectivity arrays) plus the
// fixed-width unsigned integers for byte/flag buffers.
template void fill_impl_<float >(View<float ,1>, float , int64_t);
template void fill_impl_<double>(View<double,1>, double, int64_t);
template void fill_impl_<int   >(View<int   ,1>, int   , int64_t);
template void fill_impl_<std::uint8_t >(View<std::uint8_t ,1>, std::uint8_t , int64_t);
template void fill_impl_<std::uint16_t>(View<std::uint16_t,1>, std::uint16_t, int64_t);
template void fill_impl_<std::uint32_t>(View<std::uint32_t,1>, std::uint32_t, int64_t);
template void fill_impl_<std::uint64_t>(View<std::uint64_t,1>, std::uint64_t, int64_t);

// ============================================================
//  DataManager::Impl — type-erased buffer table + allocator.
//  (DataManager lives in namespace detail; MemoryPool is the public face.)
// ============================================================
struct DataManager::Impl {
    // One named buffer. Bytes are owned; freed through `alloc`.
    struct Buffer {
        void*                 ptr       = nullptr;
        std::size_t           count     = 0;       // element count
        std::size_t           elem_size = 0;       // sizeof(T)
        const std::type_info* type      = nullptr; // stored element type
        std::size_t bytes() const noexcept { return count * elem_size; }
    };

    detail::MemorySpace                     space;
    std::unique_ptr<detail::Allocator>      alloc;
    std::unordered_map<std::string, Buffer> store;

    explicit Impl(detail::MemorySpace s) : space(s), alloc(detail::make_allocator(s)) {}
    ~Impl() { release_all(); }

    void release_all() noexcept {
        for (auto& kv : store)
            alloc->deallocate(kv.second.ptr, kv.second.bytes());
        store.clear();
    }
};

// ------------------------------------------------------------
//  Lifetime
// ------------------------------------------------------------
DataManager::DataManager(detail::MemorySpace space)
    : impl_(std::make_unique<Impl>(space)) {}

DataManager::~DataManager() = default;
DataManager::DataManager(DataManager&&) noexcept = default;
DataManager& DataManager::operator=(DataManager&&) noexcept = default;

// ------------------------------------------------------------
//  add / get cores
// ------------------------------------------------------------
void* DataManager::allocate_(const std::string& name, std::size_t count,
                             std::size_t elem_size, const std::type_info& type)
{
    auto& store = impl_->store;
    if (store.find(name) != store.end())
        throw std::runtime_error(
            "DataManager::add — field '" + name + "' already exists");

    // Guard the byte-count multiplication against overflow.
    if (elem_size && count > SIZE_MAX / elem_size)
        throw std::runtime_error(
            "DataManager::add — size overflow for field '" + name + "'");

    void* p = impl_->alloc->allocate(count * elem_size);
    store.emplace(name, Impl::Buffer{p, count, elem_size, &type});
    return p;
}

void* DataManager::get_(const std::string& name, std::size_t count,
                        const std::type_info& type) const
{
    const auto& store = impl_->store;
    auto it = store.find(name);
    if (it == store.end())
        throw std::runtime_error(
            "DataManager::get — field '" + name + "' not found");

    const auto& buf = it->second;
    if (*buf.type != type)
        throw std::runtime_error(
            "DataManager::get — type mismatch for field '" + name + "'");
    if (buf.count != count)
        throw std::runtime_error(
            "DataManager::get — size mismatch for '" + name + "': stored " +
            std::to_string(buf.count) + ", requested " + std::to_string(count));

    return buf.ptr;
}

// ------------------------------------------------------------
//  Untyped access / queries
// ------------------------------------------------------------
void* DataManager::raw(const std::string& name) const {
    auto it = impl_->store.find(name);
    return it != impl_->store.end() ? it->second.ptr : nullptr;
}

detail::MemorySpace DataManager::space() const { return impl_->space; }

bool DataManager::contains(const std::string& name) const {
    return impl_->store.count(name) != 0;
}

std::size_t DataManager::size_bytes(const std::string& name) const {
    auto it = impl_->store.find(name);
    return it != impl_->store.end() ? it->second.bytes() : 0;
}

std::size_t DataManager::field_count() const { return impl_->store.size(); }

std::size_t DataManager::total_bytes() const {
    std::size_t total = 0;
    for (const auto& kv : impl_->store) total += kv.second.bytes();
    return total;
}

// ------------------------------------------------------------
//  Mutation
// ------------------------------------------------------------
void DataManager::erase(const std::string& name) {
    auto it = impl_->store.find(name);
    if (it == impl_->store.end()) return;
    impl_->alloc->deallocate(it->second.ptr, it->second.bytes());
    impl_->store.erase(it);
}

void DataManager::clear() { impl_->release_all(); }

} // namespace detail

} // namespace WaveSem3D
