#include "DataManager.hpp"

#include <cstdlib>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifdef USE_GPU
#include "gpu/utils.cuh"   // gpu::allocate / allocateHost / deallocate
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
