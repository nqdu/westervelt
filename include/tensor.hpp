#ifndef _WAVESEM_TENSOR_H
#define _WAVESEM_TENSOR_H

#include <cstddef>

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

#include "numerical.hpp"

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
 */
template<typename T, std::size_t rank>
using View = detail::ViewBase<mdspan_ns::mdspan<T, mdspan_ns::dextents<std::size_t, rank>>>;

/**
 * @brief A multi-dimensional view with compile-time (fixed) extents.
 *
 * @tparam T       element type
 * @tparam Extents the static extent of each dimension
 *
 * Example: ViewFixed<double,3,3> is a 3x3 array with extents known at compile time.
 */
template<typename T, std::size_t... Extents>
using ViewFixed = detail::ViewBase<mdspan_ns::mdspan<T, mdspan_ns::extents<std::size_t, Extents...>>>;

} // namespace WaveSem3D

#endif
