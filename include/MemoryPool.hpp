#ifndef _WSEM_MEMORYPOOL_H
#define _WSEM_MEMORYPOOL_H

#include <cstddef>
#include <memory>
#include <string>
#include <array>
#include <typeinfo>

#include "tensor.hpp"
#include "share/gpu/gpu.hpp"   // gpu::GPU_MODE (used by MemoryPool below)

namespace WaveSem3D
{

// ============================================================
//  Implementation detail — not part of the public interface.
//
//  MemorySpace and the byte Allocator select *where* a field's
//  bytes live and *how* they are (de)allocated. Callers normally
//  never name these; they just default-construct a DataManager.
// ============================================================
namespace detail
{

// Where a field's bytes live. The concrete allocator is picked from
// this flag at runtime, in the source file, so no vendor GPU headers leak in.
enum class MemorySpace {
    Host,    // plain host memory (malloc/free)
    Device,  // GPU device memory (gpu::malloc_device)
    Pinned,  // page-locked host memory (gpu::malloc_pinned)
};

// Abstract *byte* allocator. Every allocator deals only in raw bytes;
// DataManager reinterprets those bytes as the requested element type T.
// Concrete host/device/pinned subclasses live in the source file.
class Allocator {
public:
    virtual ~Allocator() = default;
    virtual void* allocate(std::size_t nbytes) = 0;
    virtual void  deallocate(void* ptr, std::size_t nbytes) noexcept = 0;
};

// Build the allocator for a memory space (defined in MemoryPool.cpp / .cu).
std::unique_ptr<Allocator> make_allocator(MemorySpace space);

// ============================================================
//  DataManager  (implementation detail — use MemoryPool instead)
//
//  Owns named raw buffers in ONE memory space and hands out
//  lightweight mdspan views. This is the low-level engine that
//  MemoryPool bundles; solver/database code should never name it
//  directly. It lives in `detail` for that reason. The only direct
//  users are MemoryPool and a few transient single-space managers
//  (e.g. Mesh's face/coupling data) that don't fit the 3-space bundle.
//
//  All heavy logic (allocation, the type-erased buffer table, the
//  runtime type/size checks) lives in the source file; only the tiny
//  type-dependent shims that cast bytes -> T and build a View are inline.
// ============================================================
class DataManager {
public:
    explicit DataManager(detail::MemorySpace space = detail::MemorySpace::Host);
    ~DataManager();

    DataManager(const DataManager&)            = delete;
    DataManager& operator=(const DataManager&) = delete;
    DataManager(DataManager&&) noexcept;
    DataManager& operator=(DataManager&&) noexcept;

    // --------------------------------------------------------
    //  add — allocate a new field, return a view.
    //    auto v = dm.add<double>("velocity", nel, 8, 3);  // rank deduced = 3
    // --------------------------------------------------------
    template<typename T, typename... Extents>
    View<T, sizeof...(Extents)>
    add(const std::string& name, Extents... exts)
    {
        static_assert(sizeof...(Extents) > 0, "add: need at least one extent");
        static_assert((std::is_convertible_v<Extents, std::size_t> && ...),
                      "add: extents must be convertible to std::size_t");

        const std::array<std::size_t, sizeof...(Extents)> ext{
            static_cast<std::size_t>(exts)... };
        const std::size_t n = (static_cast<std::size_t>(exts) * ...);

        void* p = allocate_(name, n, sizeof(T), typeid(T));
        return View<T, sizeof...(Extents)>(static_cast<T*>(p), ext);
    }

    // --------------------------------------------------------
    //  get — view onto an existing field; checks type + element count.
    //    auto v = dm.get<double>("velocity", nel, 8, 3);
    // --------------------------------------------------------
    template<typename T, typename... Extents>
    View<T, sizeof...(Extents)>
    get(const std::string& name, Extents... exts) const
    {
        static_assert(sizeof...(Extents) > 0, "get: need at least one extent");
        static_assert((std::is_convertible_v<Extents, std::size_t> && ...),
                      "get: extents must be convertible to std::size_t");

        const std::array<std::size_t, sizeof...(Extents)> ext{
            static_cast<std::size_t>(exts)... };
        const std::size_t n = (static_cast<std::size_t>(exts) * ...);

        void* p = get_(name, n, typeid(T));
        return View<T, sizeof...(Extents)>(static_cast<T*>(p), ext);
    }

    // untyped access (for memcpy / host<->device transfers)
    void*               raw(const std::string& name) const;
    detail::MemorySpace space() const;

    // queries
    bool        contains(const std::string& name)   const;
    std::size_t size_bytes(const std::string& name) const;
    std::size_t field_count() const;
    std::size_t total_bytes() const;

    // mutation
    void erase(const std::string& name);
    void clear();

private:
    // Non-template cores — implemented in the source file.
    void* allocate_(const std::string& name, std::size_t count,
                    std::size_t elem_size, const std::type_info& type);
    void* get_(const std::string& name, std::size_t count,
               const std::type_info& type) const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace detail

// ============================================================
//  MemoryPool
//
//  A per-owner bundle of the memory spaces a class needs (host /
//  device / pinned). Held by value as a class member, so RAII frees
//  every registered buffer when the owning object is destroyed.
//
//  Names are scoped to THIS pool: two instances of the same solver can
//  each register "veloc" without colliding, because each owns its own
//  DataManager map. host()/device()/pinned() are also distinct maps, so
//  a host copy and a device copy may share a name.
//
//  Device/pinned degrade to Host when the GPU is off, so allocation
//  never touches the device backend on a CPU-only build.
// ============================================================
class MemoryPool {
public:
    // Reads gpu::GPU_MODE, so construct pools AFTER gpu::initialize() has run.
    MemoryPool() {
        if (gpu::GPU_MODE) {
            device_ = detail::DataManager(detail::MemorySpace::Device);
            pinned_ = detail::DataManager(detail::MemorySpace::Pinned);
        }
        // else: device_/pinned_ stay the default Host managers.
    }

    // move-only (DataManager is move-only)
    MemoryPool(MemoryPool&&) noexcept            = default;
    MemoryPool& operator=(MemoryPool&&) noexcept = default;
    MemoryPool(const MemoryPool&)                = delete;
    MemoryPool& operator=(const MemoryPool&)     = delete;

    // --- allocate a new field in a chosen space, return its View ---
    template<typename T, typename... E>
    View<T, sizeof...(E)> addHost  (const std::string& name, E... e) { return host_.add<T>(name, e...); }
    template<typename T, typename... E>
    View<T, sizeof...(E)> addDevice(const std::string& name, E... e) { return device_.add<T>(name, e...); }
    template<typename T, typename... E>
    View<T, sizeof...(E)> addPinned(const std::string& name, E... e) { return pinned_.add<T>(name, e...); }

    // --- look up an existing field (within this pool) ---
    template<typename T, typename... E>
    View<T, sizeof...(E)> getHost  (const std::string& name, E... e) const { return host_.get<T>(name, e...); }
    template<typename T, typename... E>
    View<T, sizeof...(E)> getDevice(const std::string& name, E... e) const { return device_.get<T>(name, e...); }
    template<typename T, typename... E>
    View<T, sizeof...(E)> getPinned(const std::string& name, E... e) const { return pinned_.get<T>(name, e...); }

    bool containsHost  (const std::string& name) const { return host_.contains(name);   }
    bool containsDevice(const std::string& name) const { return device_.contains(name); }
    bool containsPinned(const std::string& name) const { return pinned_.contains(name); }

    void eraseHost  (const std::string& name) { host_.erase(name);   }
    void eraseDevice(const std::string& name) { device_.erase(name); }
    void erasePinned(const std::string& name) { pinned_.erase(name); }

    // program-wide reporting is per-pool now; sum these across owners if needed
    std::size_t total_bytes() const {
        return host_.total_bytes() + device_.total_bytes() + pinned_.total_bytes();
    }

private:
    detail::DataManager host_;      // default-constructed => Host
    detail::DataManager device_;    // upgraded to Device in ctor when GPU_MODE
    detail::DataManager pinned_;    // upgraded to Pinned in ctor when GPU_MODE
};

} // namespace WaveSem3D

#endif // _WSEM_MEMORYPOOL_H
