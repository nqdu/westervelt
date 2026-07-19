#ifndef _WAVESEM_TENSOR_H
#define _WAVESEM_TENSOR_H

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Pick the mdspan implementation based on whether C++23 <mdspan> is available.
#if defined(__cpp_lib_mdspan) && __cpp_lib_mdspan >= 202207L
    #include <mdspan>
    #define WAVESEM_USE_STD_MDSPAN 1
    // The standard library exposes everything directly in namespace std.
    namespace WaveSem3D { namespace mdspan_ns = std; }
#else
    #include <mdspan/mdspan.hpp>
    #define WAVESEM_USE_STD_MDSPAN 0
    // The reference (Kokkos) implementation exposes everything in namespace Kokkos.
    namespace WaveSem3D { namespace mdspan_ns = Kokkos; }
#endif

namespace WaveSem3D
{
namespace detail
{

#if WAVESEM_USE_STD_MDSPAN

// std::mdspan only offers the multidimensional operator[] (P0009); it has no
// operator(). The Kokkos reference implementation does. Wrap the standard
// mdspan so both code paths support element access via v(i, j, k).
template<typename Mdspan>
struct ParenAccess : Mdspan
{
    using Mdspan::Mdspan;
    constexpr ParenAccess(const Mdspan &m) : Mdspan(m) {}

    template<typename... Indices>
    constexpr typename Mdspan::reference operator()(Indices... indices) const
    {
        return this->operator[](indices...);
    }
};

template<typename Mdspan>
using ViewBase = detail::ParenAccess<Mdspan>;
#else
template<typename Mdspan>
using ViewBase = Mdspan; // Kokkos mdspan already provides operator().
#endif

} // namespace detail

/**
 * @brief A multi-dimensional view with a fixed rank and dynamic extents.
 *
 * @tparam T    element type
 * @tparam rank number of dimensions
 *
 * Example: View<double,3> is a 3-D array whose extents are chosen at runtime.
 * Element access is via v(i, j, k) regardless of the underlying mdspan impl.
 *
 * The rank can either be given explicitly, e.g. View<int,2>(data,m,n), or
 * left for the compiler to deduce from the number of extent arguments via
 * CTAD, e.g. auto a = View(data,m,n) (rank 2) or auto b = View(data,m,n,s,t,p)
 * (rank 5).
 */
template<typename T, std::size_t rank>
class View : public detail::ViewBase<mdspan_ns::mdspan<T, mdspan_ns::dextents<std::size_t, rank>>>
{
    using Base = detail::ViewBase<mdspan_ns::mdspan<T, mdspan_ns::dextents<std::size_t, rank>>>;

public:
    using Base::Base;
    constexpr View(const Base &b) : Base(b) {}
};

// Deduction guide: View(T*, extent_0, ..., extent_{N-1}) -> View<T, N>.
template<typename T, typename... Indices,
         typename = std::enable_if_t<(std::is_convertible_v<Indices, std::int64_t> && ...)>>
View(T*, Indices...) -> View<T, sizeof...(Indices)>;

/**
 * @brief A multi-dimensional view with compile-time (fixed) extents.
 *
 * @tparam T       element type
 * @tparam Extents the static extent of each dimension
 *
 * Example: ViewFixed<double,3,3> is a 3x3 array with extents known at compile time.
 * Extents are template arguments, not constructor arguments, so unlike View
 * they cannot be deduced via CTAD — always specify them explicitly.
 */
template<typename T, std::size_t... Extents>
class ViewFixed : public detail::ViewBase<mdspan_ns::mdspan<T, mdspan_ns::extents<std::size_t, Extents...>>>
{
    using Base = detail::ViewBase<mdspan_ns::mdspan<T, mdspan_ns::extents<std::size_t, Extents...>>>;

public:
    using Base::Base;
    constexpr ViewFixed(const Base &b) : Base(b) {}
};

namespace detail {

void deep_copy_impl_(View<char,1> dst, View<const char,1> src,int64_t stream_id = -1);

// 2-D copy that honours differing (possibly padded) row strides. dst and src are
// byte views of shape (height, row_bytes) — the row length is each side's stride,
// so it may differ (e.g. a padded device row vs a packed host row). host<->device
// transfers go through gpu::copy2D(Async) (cudaMemcpy2D); same-space copies reuse
// deep_copy_impl_. min(dst.extent(1), src.extent(1)) bytes are copied per row.
void deep_copy2D_impl_(View<char,2> dst, View<const char,2> src, int64_t stream_id = -1);



// Dst and Src element types are deduced independently so a mutable source
// view (View<T>) is accepted as well as a const one (View<const T>); they only
// have to name the same underlying element type.
template<typename Dst, typename Src, std::size_t rank>
void deep_copy(View<Dst, rank> dst, View<Src, rank> src, int64_t stream_id = -1)
{
    static_assert(std::is_same_v<std::remove_const_t<Dst>, std::remove_const_t<Src>>,
                  "deep_copy: source and destination must have the same element type");
    static_assert(!std::is_const_v<Dst>,
                  "deep_copy: destination view must be writable (non-const element type)");

    // both views empty: nothing to copy, and their extents may legitimately
    // differ (e.g. an uninitialized (0,0) host view vs a (0,N) device mirror).
    if (dst.size() == 0 && src.size() == 0) {
        return;
    }

    // check that the extents match
    for (std::size_t i = 0; i < rank; ++i) {
        if (dst.extent(i) != src.extent(i)) {
            throw std::runtime_error("deep_copy: source and destination views must have the same extents");
        }
    }

    // warp the views as 1-D and call the 1-D deep_copy
    deep_copy_impl_(
        View<char,1>(reinterpret_cast<char*>(dst.data_handle()), dst.size() * sizeof(Dst)),
        View<const char,1>(reinterpret_cast<const char*>(src.data_handle()), src.size() * sizeof(Src)),     
        stream_id
    );
}

// deep_copy variant for arrays whose device storage is row-padded (pitched).
// The first extent is treated as the number of rows; the remaining extents form
// one packed row. host<->device transfers use cudaMemcpy2D so the packed host
// rows map onto the padded device rows; same-space copies stay contiguous.
template<typename Dst, typename Src, std::size_t rank>
void deep_copy2D(View<Dst, rank> dst, View<Src, rank> src, int64_t stream_id = -1)
{
    static_assert(std::is_same_v<std::remove_const_t<Dst>, std::remove_const_t<Src>>,
                  "deep_copy2D: source and destination must have the same element type");
    static_assert(!std::is_const_v<Dst>,
                  "deep_copy2D: destination view must be writable (non-const element type)");
    static_assert(rank >= 1, "deep_copy2D: view must have at least one extent");

    // both views empty: nothing to copy, and their extents may legitimately
    // differ (e.g. an uninitialized (0,0) host view vs a (0,N) device mirror).
    if (dst.size() == 0 && src.size() == 0) {
        return;
    }

    // Only the leading extents (all but the last) must match; the last extent is
    // the row length and may differ, e.g. a padded device row (128) receiving a
    // packed host row (125). min(last) elements are copied per row.
    for (std::size_t i = 0; i + 1 < rank; ++i) {
        if (dst.extent(i) != src.extent(i)) {
            throw std::runtime_error("deep_copy2D: leading extents (all but the last) must match");
        }
    }

    const std::size_t dst_row = dst.extent(rank - 1);
    const std::size_t src_row = src.extent(rank - 1);
    const std::size_t height  = dst_row ? dst.size() / dst_row : 0;  // product of leading extents

    // wrap each side as a 2-D byte view (height, row_bytes) so the row strides,
    // which may differ, are carried by the views themselves.
    deep_copy2D_impl_(
        View<char,2>(reinterpret_cast<char*>(dst.data_handle()), height, dst_row * sizeof(Dst)),
        View<const char,2>(reinterpret_cast<const char*>(src.data_handle()), height, src_row * sizeof(Src)),
        stream_id
    );
}

// Fill a contiguous 1-D view with `value`. The host path uses std::fill and the
// device path thrust::fill; both live in DataManager.cpp, which is explicitly
// instantiated there for the element types in use (float / double / int). Backs
// the typed fill() below.
template<typename T>
void fill_impl_(View<T,1> dst, T value, int64_t stream_id = -1);

// Prevent the value type from being deduced from the second argument, so T is
// fixed by the destination view alone (e.g. fill(view_of_float, 0) works: the 0
// converts to float instead of forcing T=int).
template<typename T> struct no_deduce { using type = T; };
template<typename T> using no_deduce_t = typename no_deduce<T>::type;

/**
 * @brief Set every element of `dst` to `value` (host or device memory).
 *
 * The host path uses std::fill and the device path thrust::fill. `value` is not
 * a deduced argument, so its type follows the view's element type T.
 */
template<typename T, std::size_t rank>
void fill(View<T, rank> dst, no_deduce_t<T> value, int64_t stream_id = -1)
{
    static_assert(!std::is_const_v<T>,
                  "fill: destination view must be writable (non-const element type)");

    if (dst.size() == 0) return;

    // flatten to a contiguous 1-D view and dispatch to the instantiated impl
    fill_impl_<T>(View<T,1>(dst.data_handle(), dst.size()), value, stream_id);
}

} // namespace detail

} // namespace WaveSem3D

#endif