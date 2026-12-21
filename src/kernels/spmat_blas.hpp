#ifndef _WSEM_KERNELS_SPMAT_BLAS_HPP
#define _WSEM_KERNELS_SPMAT_BLAS_HPP

#include "numerical.hpp"
#include "tensor.hpp"

#include <type_traits>

namespace WaveSem3D
{
namespace kernels
{

// BLAS-1 helpers used by the Krylov solvers on SpMatOpBase. Each dispatches to a
// GPU kernel (in gpu/spmat_blas.cu) when gpu_mode is true, otherwise runs a
// plain host loop.
//
/**
 * Vector primitives for the Krylov solvers (CG/GMRES on SpMatOpBase). Every routine
 * takes shape(n) rank-1 Views and a gpu_mode flag selecting host or device execution;
 * see spmat_blas.cpp for the per-argument details. spmat_wdot is a LOCAL reduction --
 * the caller must allreduce across MPI ranks.
 *
 * MIXED PRECISION. cg() carries its accumulators (x, b, r) in double while the
 * Krylov directions (p, Ap, z) stay Real, because those are what the operator
 * applies. The routines that move data between the two are therefore templated
 * on the source and destination element types; spmat_scal and spmat_xpby only
 * ever touch the directions and stay Real.
 *
 * The scalar is always double: it comes from parallel_dot, which reduces in
 * double on purpose, and rounding it to float before scaling would throw that
 * away again.
 *
 * These templates are EXPLICITLY INSTANTIATED for every (float, double) pairing
 * at the bottom of spmat_blas.cpp (host) and gpu/spmat_blas.cu (device). No
 * other element type links.
 */

/// @brief y += a*x. See spmat_blas.cpp.
template<typename Tx, typename Ty>
void spmat_axpy(double a, View<const Tx,1> x, View<Ty,1> y, bool gpu_mode = false);

/// @brief y = a*x. See spmat_blas.cpp.
template<typename Tx, typename Ty>
void spmat_copy_scaled(double a, View<const Tx,1> x, View<Ty,1> y, bool gpu_mode = false);

/// @brief LOCAL weighted dot product sum_i x_i y_i w_i, accumulated in double. See spmat_blas.cpp.
template<typename Tx, typename Ty>
double spmat_wdot(View<const Tx,1> x, View<const Ty,1> y, View<const Real,1> w,
                  bool gpu_mode = false);

// Forwarding overloads for a NON-const source view. Template deduction will not
// match View<Real,1> against View<const Tx,1>, and several callers hold their
// vectors as View<Real,1> (heat's force_ and mass_workspace_, TASI's theta_dot_).
// The enable_if removes these from overload resolution when Tx deduces to a
// const type, i.e. when the source is already const and the primary applies.
template<typename Tx, typename Ty,
         typename = std::enable_if_t<!std::is_const_v<Tx>>>
inline void spmat_axpy(double a, View<Tx,1> x, View<Ty,1> y, bool gpu_mode = false)
{
    spmat_axpy<Tx,Ty>(a, View<const Tx,1>(x.data_handle(), x.extent(0)), y, gpu_mode);
}

template<typename Tx, typename Ty,
         typename = std::enable_if_t<!std::is_const_v<Tx>>>
inline void spmat_copy_scaled(double a, View<Tx,1> x, View<Ty,1> y, bool gpu_mode = false)
{
    spmat_copy_scaled<Tx,Ty>(a, View<const Tx,1>(x.data_handle(), x.extent(0)), y, gpu_mode);
}

/// @brief y = x * w, elementwise. See spmat_blas.cpp.
void spmat_hadamard(View<const Real,1> x, View<const Real,1> w, View<Real,1> y,
                    bool gpu_mode = false);

// x *= a
/// @brief x *= a. See spmat_blas.cpp.
void spmat_scal(Real a, View<Real,1> x, bool gpu_mode = false);

// y = x + b * y
/// @brief y = x + b*y. See spmat_blas.cpp.
void spmat_xpby(View<const Real,1> x, Real b, View<Real,1> y, bool gpu_mode = false);

// y(i) = x(nodes(i))
/// @brief gather x at a list of nodes into a packed y. See spmat_blas.cpp.
void spmat_gather(View<const Real,1> x, View<const int,1> nodes, View<Real,1> y,
                  bool gpu_mode = false);

// x(nodes(i)) = a * x(nodes(i)) + b
/// @brief scale and shift x at a list of nodes. See spmat_blas.cpp.
void spmat_shift_nodes(View<const int,1> nodes, double a, double b, View<Real,1> x,
                       bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif // _WSEM_KERNELS_SPMAT_BLAS_HPP
