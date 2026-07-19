#include "kernels/spmat_blas.hpp"

#include <cstdint>

namespace WaveSem3D
{
namespace kernels
{

// Device counterparts; the real kernels live in gpu/spmat_blas.cu. Without
// USE_GPU these are no-op stubs so the host dispatch below can call them
// unconditionally.
void spmat_axpy_gpu(Real a, View<const Real,1> x, View<Real,1> y)
#ifndef USE_GPU
{}
#else
;
#endif

void spmat_scal_gpu(Real a, View<Real,1> x)
#ifndef USE_GPU
{}
#else
;
#endif

void spmat_copy_scaled_gpu(Real a, View<const Real,1> x, View<Real,1> y)
#ifndef USE_GPU
{}
#else
;
#endif

void spmat_xpby_gpu(View<const Real,1> x, Real b, View<Real,1> y)
#ifndef USE_GPU
{}
#else
;
#endif

double spmat_wdot_gpu(View<const Real,1> x, View<const Real,1> y, View<const Real,1> w)
#ifndef USE_GPU
{return 0.0;}
#else
;
#endif

// y += a * x
void spmat_axpy(Real a, View<const Real,1> x, View<Real,1> y, bool gpu_mode) {
    if(gpu_mode) { spmat_axpy_gpu(a, x, y); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) += a * x(i);
}

// x *= a
void spmat_scal(Real a, View<Real,1> x, bool gpu_mode) {
    if(gpu_mode) { spmat_scal_gpu(a, x); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) x(i) *= a;
}

// y = a * x
void spmat_copy_scaled(Real a, View<const Real,1> x, View<Real,1> y, bool gpu_mode) {
    if(gpu_mode) { spmat_copy_scaled_gpu(a, x, y); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) = a * x(i);
}

// y = x + b * y
void spmat_xpby(View<const Real,1> x, Real b, View<Real,1> y, bool gpu_mode) {
    if(gpu_mode) { spmat_xpby_gpu(x, b, y); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) = x(i) + b * y(i);
}

// weighted local dot product:  sum_i x_i * y_i * w_i  (w may be empty -> w_i = 1)
double spmat_wdot(View<const Real,1> x, View<const Real,1> y, View<const Real,1> w,
                  bool gpu_mode) {
    if(gpu_mode) return spmat_wdot_gpu(x, y, w);
    const int64_t n = x.extent(0);
    const bool has_w = (w.extent(0) == (size_t)n);
    double s = 0.0;
    for(int64_t i = 0; i < n; ++i) {
        const double wi = has_w ? (double)w(i) : 1.0;
        s += (double)x(i) * (double)y(i) * wi;
    }
    return s;
}

} // namespace kernels
} // namespace WaveSem3D
