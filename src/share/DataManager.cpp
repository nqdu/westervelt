#include "DataManager.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifdef USE_GPU
#include "share/gpu/gpu.hpp"     // gpu::GPU_MODE / gpu::gpuStream_t
#include "share/gpu/utils.cuh"   // gpu::allocate / allocateHost / deallocate / gpuErrchk
#endif

namespace WaveSem3D
{
namespace detail
{

// ============================================================
//  Concrete allocators (byte-granular). These stay in the source
//  file so CUDA headers never reach the public header.
// ============================================================
namespace {

struct HostAllocator final : Allocator {
    void* allocate(std::size_t nbytes) override {
        void* p = std::malloc(nbytes);
        if (!p && nbytes) throw std::bad_alloc();
        return p;
    }
    void deallocate(void* ptr, std::size_t) noexcept override {
        std::free(ptr);
    }
};

#ifdef USE_GPU
// Allocate in byte-sized units so the arithmetic-type constraint in
// gpu::allocate/allocateHost is satisfied. gpu::deallocate inspects the
// pointer at runtime and frees device vs. pinned memory accordingly.
struct DeviceAllocator final : Allocator {
    void* allocate(std::size_t nbytes) override {
        unsigned char* p = nullptr;
        if (gpu::allocate(p, nbytes) != gpu::gpuSuccess_t) throw std::bad_alloc();
        return p;
    }
    void deallocate(void* ptr, std::size_t) noexcept override {
        if (ptr) gpu::deallocate(static_cast<unsigned char*>(ptr));
    }
};

struct PinnedAllocator final : Allocator {
    void* allocate(std::size_t nbytes) override {
        unsigned char* p = nullptr;
        if (gpu::allocateHost(p, nbytes) != gpu::gpuSuccess_t) throw std::bad_alloc();
        return p;
    }
    void deallocate(void* ptr, std::size_t) noexcept override {
        if (ptr) gpu::deallocate(static_cast<unsigned char*>(ptr));
    }
};
#endif

} // namespace

std::unique_ptr<Allocator> make_allocator(MemorySpace space)
{
    switch (space) {
        case MemorySpace::Host:
            return std::make_unique<HostAllocator>();
#ifdef USE_GPU
        case MemorySpace::Device:
            return std::make_unique<DeviceAllocator>();
        case MemorySpace::Pinned:
            return std::make_unique<PinnedAllocator>();
#else
        case MemorySpace::Device:
        case MemorySpace::Pinned:
            throw std::runtime_error(
                "make_allocator — GPU support not compiled in (define USE_GPU)");
#endif
    }
    throw std::runtime_error("make_allocator — unknown MemorySpace");
}

// ============================================================
//  deep_copy_impl_ — byte-wise copy between two 1-D views, used by the
//  detail::deep_copy<> template in tensor.hpp. Lives here (in shared) alongside
//  the allocators so the host/device memory machinery is in one place; the CUDA
//  path is guarded by USE_GPU and only taken when gpu::GPU_MODE is set.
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
#ifdef USE_GPU
    if (gpu::GPU_MODE) {
        // GPU implementation
        cudaPointerAttributes attr_dst, attr_src;
        gpuErrchk(cudaPointerGetAttributes(&attr_dst, dst.data_handle()));
        gpuErrchk(cudaPointerGetAttributes(&attr_src, src.data_handle()));

        // determine if the destination and source are on the device
        cudaMemcpyKind kind;
        if (attr_dst.type == cudaMemoryTypeDevice && attr_src.type == cudaMemoryTypeDevice) {
            kind = cudaMemcpyDeviceToDevice;
        }
        else if (attr_dst.type == cudaMemoryTypeDevice && attr_src.type == cudaMemoryTypeHost) {
            kind = cudaMemcpyHostToDevice;
        }
        else if (attr_dst.type == cudaMemoryTypeHost && attr_src.type == cudaMemoryTypeDevice) {
            kind = cudaMemcpyDeviceToHost;
        }
        else {
            kind = cudaMemcpyHostToHost;
        }

        if(stream_id == -1) {
            // call blocking cudaMemcpy if no stream is provided
            gpuErrchk(cudaMemcpy(dst.data_handle(), src.data_handle(), dst.extent(0)*sizeof(char), kind));
        } else {
            // call non-blocking cudaMemcpyAsync if a stream is provided
            auto stream = (gpu::gpuStream_t)stream_id;
            gpuErrchk(cudaMemcpyAsync(dst.data_handle(), src.data_handle(), dst.extent(0)*sizeof(char), kind, stream));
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
//  device transfers go through gpu::copy2D(Async) (cudaMemcpy2D), which maps the
//  packed host rows onto the padded device rows; device<->device and host<->host
//  keep the same layout, so they reuse the contiguous deep_copy_impl_.
// ============================================================
void deep_copy2D_impl_(View<char,2> dst, View<const char,2> src, int64_t stream_id) {
    const std::size_t height        = dst.extent(0);
    const std::size_t dst_row_bytes = dst.extent(1);
    const std::size_t src_row_bytes = src.extent(1);
    if (height == 0 || dst_row_bytes == 0 || src_row_bytes == 0) {
        return;
    }

#ifdef USE_GPU
    if (gpu::GPU_MODE) {
        cudaPointerAttributes attr_dst, attr_src;
        gpuErrchk(cudaPointerGetAttributes(&attr_dst, dst.data_handle()));
        gpuErrchk(cudaPointerGetAttributes(&attr_src, src.data_handle()));

        const bool dst_dev = attr_dst.type == cudaMemoryTypeDevice;
        const bool src_dev = attr_src.type == cudaMemoryTypeDevice;

        // only host<->device crosses the packed/padded boundary and needs a 2-D copy;
        // min() bytes per row are transferred (the device pitch is alignUp(row_bytes)).
        if (dst_dev != src_dev) {
            const std::size_t row_bytes = std::min(dst_row_bytes, src_row_bytes);
            const int dev2host = (src_dev && !dst_dev) ? 1 : 0;
            if (stream_id == -1) {
                gpuErrchk(gpu::copy2D(dst.data_handle(), src.data_handle(),
                                      row_bytes, height, dev2host));
            } else {
                auto stream = (gpu::gpuStream_t)stream_id;
                gpuErrchk(gpu::copy2DAsync(dst.data_handle(), src.data_handle(),
                                           row_bytes, height, dev2host, stream));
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
//  memset_impl_ — byte-wise fill of a 1-D view, used by the detail::memset<>
//  template in tensor.hpp. Mirrors deep_copy_impl_: the CUDA path is guarded by
//  USE_GPU and only taken when the target buffer is device memory.
// ============================================================
void memset_impl_(View<char,1> dst, int value, int64_t stream_id) {
    const std::size_t nbytes = dst.extent(0);
    if (nbytes == 0) {
        return;
    }

    bool is_allocated_on_device = false;
#ifdef USE_GPU
    if (gpu::GPU_MODE) {
        // GPU implementation — only device pointers go through cudaMemset
        cudaPointerAttributes attr;
        gpuErrchk(cudaPointerGetAttributes(&attr, dst.data_handle()));

        if (attr.type == cudaMemoryTypeDevice) {
            if (stream_id == -1) {
                // blocking fill if no stream is provided
                gpuErrchk(cudaMemset(dst.data_handle(), value, nbytes));
            } else {
                // non-blocking fill if a stream is provided
                auto stream = (gpu::gpuStream_t)stream_id;
                gpuErrchk(cudaMemsetAsync(dst.data_handle(), value, nbytes, stream));
            }
            is_allocated_on_device = true;
        }
    }
#endif

    if (!is_allocated_on_device) {
        // CPU implementation
        std::memset(dst.data_handle(), value, nbytes);
    }
}

} // namespace detail

// ============================================================
//  DataManager::Impl — type-erased buffer table + allocator.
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

} // namespace WaveSem3D
