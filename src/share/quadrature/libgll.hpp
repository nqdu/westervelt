#ifndef _WSEM_LIBGLL_H
#define _WSEM_LIBGLL_H

#include "tensor.hpp"

#include "constants.hpp"
#include "numerical.hpp"

#include <array>


// constants namespace
namespace WaveSem3D {

/**
 * @brief GLL library
 *
 */
namespace libgll {

// location of GLL nodes/weights on x/y/z
using namespace constants;

// derivative, hprime(i,j) = l_j'(xi_i) ,hprime_wgllT(j,i) = hprime(i,j) * wgll(i)
// hprimeT(j,i) = hprime(i,j) , for transposed access in interpolation
extern std::array<Real,NGLLSF> hprime, hprimeT, hprime_wgllT;

// wgll times in an element: wgll_elem(i,j,k) = wgll[i] * wgll[j] * wgll[k]
extern std::array<Real, NGLLEM> wgll_elem;

// higher-precision (double) buffers used while computing GLL nodes/weights
extern std::array<double, NGLL> knots, wgll;
extern std::array<Real,NGLL> wgll_real;

// functions defined

// GLL nodes and weights
void gauss_legendre_lobatto(double* knots, double* weights, int length);

// initialize gll library: compute nodes/weights and derivative matrices
void initialize();

#ifdef WSEM_USE_GPU
// Device-resident mirrors of the host GLL tables above. The CUDA kernels cannot
// dereference the host-side libgll arrays, so these device views (backed by
// __constant__ memory) are populated once, after initialize(), by to_device()
// and passed into the __global__ kernels. Defined in
// src/share/quadrature/gll_device.cu (compiled into the shared library only when
// WSEM_ENABLE_GPU is set in CMake).
extern ViewFixed<Real, NGLL, NGLL> d_hprime, d_hprimeT, d_hprime_wgllT;
extern ViewFixed<Real, NGLLEM> d_wgll_elem;
extern ViewFixed<Real, NGLL> d_wgll;

// Copy the host GLL tables (hprime, hprimeT, hprime_wgllT, wgll_real, wgll_elem)
// into device __constant__ memory and point the d_* views at those symbols.
// Must be called once, after initialize().
void to_device();
#else
// Host-only build: no-op stub so callers can invoke to_device() unconditionally.
inline void to_device() {}
#endif // WSEM_USE_GPU

} // namespace libgll


// Geometric map of one element. With is_inf = true the third reference
// coordinate is the radial coordinate of a mapped infinite element: that
// direction always has exactly two control nodes, whatever NCTRL is, namely the
// inner and outer skeleton planes, read as the points at zeta = -1 and zeta = 0;
// zeta -> 1 is r = infinity. See jacobians.cpp.
void compute_jacobian_one_element(
    const double *skelcoord,
    const double *gll_loc,
    double *loc, double *deriv,
    double &jaco_loc,
    bool is_inf = false
);

void compute_jacobian_one_element_2or3(
    const double *skelcoord,
    const double *gll_loc,
    double *loc, double *deriv,
    double &jaco_loc
);

} // namespace WaveSem3D

#endif
