#ifndef _WAVESEM_DATAMANAGER_H
#define _WAVESEM_DATAMANAGER_H

#include <cstddef>
#include <memory>
#include <string>
#include <array>
#include <typeinfo>

#include "tensor.hpp"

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
// this flag at runtime, in the source file, so no CUDA headers leak in.
enum class MemorySpace {
    Host,    // plain host memory (malloc/free)
    Device,  // GPU device memory (cudaMalloc)
    Pinned,  // page-locked host memory (cudaMallocHost)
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

// Build the allocator for a memory space (defined in DataManager.cpp / .cu).
std::unique_ptr<Allocator> make_allocator(MemorySpace space);

} // namespace detail

// ============================================================
//  DataManager
//
//  Owns named raw buffers in one memory space and hands out
//  lightweight mdspan views. All heavy logic (allocation, the
//  type-erased buffer table, the runtime type/size checks) lives
//  in the source file; only the tiny type-dependent shims that
//  cast bytes -> T and build a View are inline here.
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

} // namespace WaveSem3D

#endif // _WAVESEM_DATAMANAGER_H
