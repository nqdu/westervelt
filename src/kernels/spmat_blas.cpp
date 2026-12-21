#include "kernels/spmat_blas.hpp"

#include <cstdint>

namespace WaveSem3D
{
namespace kernels
{

// Device counterparts; the real kernels live in gpu/spmat_blas.cu. Without
// WSEM_USE_GPU these are no-op stubs so the host dispatch below can call them
// unconditionally. The templated ones are declared here and explicitly
// instantiated in the .cu, so the pairings must be kept in step between the two
// files.
#ifndef WSEM_USE_GPU
template<typename Tx, typename Ty>
void spmat_axpy_gpu(double, View<const Tx,1>, View<Ty,1>) {}

template<typename Tx, typename Ty>
void spmat_copy_scaled_gpu(double, View<const Tx,1>, View<Ty,1>) {}

template<typename Tx, typename Ty>
double spmat_wdot_gpu(View<const Tx,1>, View<const Ty,1>, View<const Real,1>) { return 0.0; }
#else
template<typename Tx, typename Ty>
void spmat_axpy_gpu(double a, View<const Tx,1> x, View<Ty,1> y);

template<typename Tx, typename Ty>
void spmat_copy_scaled_gpu(double a, View<const Tx,1> x, View<Ty,1> y);

template<typename Tx, typename Ty>
double spmat_wdot_gpu(View<const Tx,1> x, View<const Ty,1> y, View<const Real,1> w);
#endif

void spmat_hadamard_gpu(View<const Real,1> x, View<const Real,1> w, View<Real,1> y)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void spmat_scal_gpu(Real a, View<Real,1> x)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void spmat_xpby_gpu(View<const Real,1> x, Real b, View<Real,1> y)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void spmat_gather_gpu(View<const Real,1> x, View<const int,1> nodes, View<Real,1> y)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void spmat_shift_nodes_gpu(View<const int,1> nodes, double a, double b, View<Real,1> x)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

// y += a * x
/**
 * @brief y += a*x, the Krylov solvers' vector update (CG/GMRES on SpMatOpBase).
 *
 * The product and the sum are formed in double whatever Tx and Ty are: this is
 * the update that accumulates over the whole iteration, so it is exactly where
 * float rounding would compound. Only the store rounds to Ty.
 *
 * @param a        scalar coefficient (always double, see spmat_blas.hpp)
 * @param x        input vector, shape(n)
 * @param y        vector updated in place, shape(n); must match x's extent
 * @param gpu_mode run on the device; both Views must then be device memory
 */
template<typename Tx, typename Ty>
void spmat_axpy(double a, View<const Tx,1> x, View<Ty,1> y, bool gpu_mode) {
    if(gpu_mode) { spmat_axpy_gpu<Tx,Ty>(a, x, y); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) = (Ty)((double)y(i) + a * (double)x(i));
}

// y = x * w
/**
 * @brief y = x * w, elementwise. The Jacobi preconditioner's z = r / diag, with
 *        w the precomputed reciprocal diagonal.
 *
 * @param x        input vector, shape(n)
 * @param w        elementwise multiplier, shape(n)
 * @param y        output, shape(n); must match x's extent
 * @param gpu_mode run on the device; all Views must then be device memory
 */
void spmat_hadamard(View<const Real,1> x, View<const Real,1> w, View<Real,1> y,
                    bool gpu_mode) {
    if(gpu_mode) { spmat_hadamard_gpu(x, w, y); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) = x(i) * w(i);
}

// x *= a
/**
 * @brief x *= a, in-place scaling of a Krylov vector.
 *
 * @param a        scalar coefficient
 * @param x        vector scaled in place, shape(n)
 * @param gpu_mode run on the device; the View must then be device memory
 */
void spmat_scal(Real a, View<Real,1> x, bool gpu_mode) {
    if(gpu_mode) { spmat_scal_gpu(a, x); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) x(i) *= a;
}

// y = a * x
/**
 * @brief y = a*x, overwriting y (no accumulation).
 *
 * With Tx != Ty this is also the precision conversion cg() uses to move between
 * its double accumulators and its Real directions.
 *
 * @param a        scalar coefficient (always double, see spmat_blas.hpp)
 * @param x        input vector, shape(n)
 * @param y        vector overwritten, shape(n); must match x's extent
 * @param gpu_mode run on the device; both Views must then be device memory
 */
template<typename Tx, typename Ty>
void spmat_copy_scaled(double a, View<const Tx,1> x, View<Ty,1> y, bool gpu_mode) {
    if(gpu_mode) { spmat_copy_scaled_gpu<Tx,Ty>(a, x, y); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) = (Ty)(a * (double)x(i));
}

// y = x + b * y
/**
 * @brief y = x + b*y, the search-direction update (note y, not x, carries the scalar).
 *
 * @param x        input vector, shape(n)
 * @param b        scalar coefficient
 * @param y        vector updated in place, shape(n); must match x's extent
 * @param gpu_mode run on the device; both Views must then be device memory
 */
void spmat_xpby(View<const Real,1> x, Real b, View<Real,1> y, bool gpu_mode) {
    if(gpu_mode) { spmat_xpby_gpu(x, b, y); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) = x(i) + b * y(i);
}

// y(i) = x(nodes(i))
/**
 * @brief y(i) = x(nodes(i)), the packed values of a nodal vector on a node list.
 *
 * @param x        nodal vector, shape(ndof)
 * @param nodes    node list, shape(n)
 * @param y        packed output, shape(n)
 * @param gpu_mode run on the device; all Views must then be device memory
 */
void spmat_gather(View<const Real,1> x, View<const int,1> nodes, View<Real,1> y,
                  bool gpu_mode) {
    if(gpu_mode) { spmat_gather_gpu(x, nodes, y); return; }
    const int64_t n = nodes.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) = x(nodes(i));
}

// x(nodes(i)) = a * x(nodes(i)) + b
/**
 * @brief x(nodes(i)) = a x(nodes(i)) + b, formed in double. a = 0 writes b whatever
 *        x held. Each node must appear once in the list.
 *
 * @param nodes    node list, shape(n)
 * @param a        factor of the present value
 * @param b        constant added
 * @param x        nodal vector, updated in place, shape(ndof)
 * @param gpu_mode run on the device; all Views must then be device memory
 */
void spmat_shift_nodes(View<const int,1> nodes, double a, double b, View<Real,1> x,
                       bool gpu_mode) {
    if(gpu_mode) { spmat_shift_nodes_gpu(nodes, a, b, x); return; }
    const int64_t n = nodes.extent(0);
    for(int64_t i = 0; i < n; ++i) {
        const int in = nodes(i);
        x(in) = (Real)(a == 0.0 ? b : a * (double)x(in) + b);
    }
}

// weighted local dot product:  sum_i x_i * y_i * w_i  (w may be empty -> w_i = 1)
/**
 * @brief weighted LOCAL dot product sum_i x_i y_i w_i, accumulated in double.
 *
 * Local to this MPI rank -- the caller must allreduce to get the global inner product.
 * Accumulating in double regardless of Tx/Ty keeps CG's residual meaningful in float32
 * builds. Being a reduction, the GPU path is not bit-reproducible run to run.
 *
 * @param x        first vector, shape(n)
 * @param y        second vector, shape(n)
 * @param w        per-entry weight, shape(n); pass an EMPTY view for unweighted (w_i=1).
 *                 Any extent other than n is treated as empty
 * @param gpu_mode reduce on the device; all Views must then be device memory
 * @return the local weighted sum
 */
template<typename Tx, typename Ty>
double spmat_wdot(View<const Tx,1> x, View<const Ty,1> y, View<const Real,1> w,
                  bool gpu_mode) {
    if(gpu_mode) return spmat_wdot_gpu<Tx,Ty>(x, y, w);
    const int64_t n = x.extent(0);
    const bool has_w = (w.extent(0) == (size_t)n);
    double s = 0.0;
    for(int64_t i = 0; i < n; ++i) {
        const double wi = has_w ? (double)w(i) : 1.0;
        s += (double)x(i) * (double)y(i) * wi;
    }
    return s;
}

// ---------------------------------------------------------------------------
// Explicit instantiations. cg() needs (Real,Real) for the directions,
// (Real,double) to accumulate a Real direction into a double accumulator,
// (double,Real) to hand a double accumulator back to the Real operator, and
// (double,double) for the accumulators themselves.
//
// float and double are named literally rather than through Real: with
// WSEM_USE_DOUBLE=ON, Real IS double, and instantiating both (Real,Real) and
// (double,double) would be the same specialization twice.
// ---------------------------------------------------------------------------
#define WSEM_INSTANTIATE_SPMAT_BLAS(TX, TY)                                       \
    template void spmat_axpy<TX,TY>(double, View<const TX,1>, View<TY,1>, bool);  \
    template void spmat_copy_scaled<TX,TY>(double, View<const TX,1>, View<TY,1>, bool); \
    template double spmat_wdot<TX,TY>(View<const TX,1>, View<const TY,1>,         \
                                      View<const Real,1>, bool);

WSEM_INSTANTIATE_SPMAT_BLAS(double, double)
#ifndef WSEM_USE_DOUBLE
WSEM_INSTANTIATE_SPMAT_BLAS(float,  float)
WSEM_INSTANTIATE_SPMAT_BLAS(float,  double)
WSEM_INSTANTIATE_SPMAT_BLAS(double, float)
#endif

#undef WSEM_INSTANTIATE_SPMAT_BLAS

} // namespace kernels
} // namespace WaveSem3D
