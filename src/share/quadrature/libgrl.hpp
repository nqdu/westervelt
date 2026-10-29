#ifndef _WSEM_LIBGRL_H
#define _WSEM_LIBGRL_H

#include "tensor.hpp"

#include "constants.hpp"
#include "numerical.hpp"

#include <array>

namespace WaveSem3D {

/**
 * @brief GRL library
 *
 */
namespace libgrl {

using namespace constants;

// GRL nodes and weights
extern std::array<double, NGLL> knots, wgrl;
extern std::array<Real, NGLL> wgrl_real;
extern std::array<Real,NGLLSF> hprime, hprimeT;
extern std::array<Real, NGLLEM> wgrl_elem;



// GRL nodes and weights
void gauss_radau_legendre(double* xgrl, double* wgrl, size_t length);

void initialize();

#ifdef WSEM_USE_GPU
// Device-resident mirrors of the host GLL tables above. The CUDA kernels cannot
// dereference the host-side libgll arrays, so these device views (backed by
// __constant__ memory) are populated once, after initialize(), by to_device()
// and passed into the __global__ kernels. Defined in
// src/share/quadrature/gll_device.cu (compiled into the shared library only when
// WSEM_ENABLE_GPU is set in CMake).
// device resident mirrors of the GRL tables
extern ViewFixed<Real, NGLL> d_wgrl;
extern ViewFixed<Real, NGLLSF> d_hprime, d_hprimeT;
extern ViewFixed<Real, NGLLEM> d_wgrl_elem;

// Copy the host GLL tables (hprime, hprimeT, hprime_wgllT, wgll_real, wgll_elem)
// into device __constant__ memory and point the d_* views at those symbols.
// Must be called once, after initialize().
void to_device();
#else
// Host-only build: no-op stub so callers can invoke to_device() unconditionally.
inline void to_device() {}
#endif // WSEM_USE_GPU


} // namespace libgrl

} // namespace WaveSem3D

#endif // _WSEM_LIBGRL_H