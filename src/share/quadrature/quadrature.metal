// Metal counterpart of quadrature.cu: the device copies of the GLL/GRL tables.
// Launcher half only (C++, compiled with -x c++ into the shared library under
// WSEM_GPU_BACKEND=METAL); there are no MSL kernels here. Metal has no
// __constant__ symbols, so each table is copied into a device buffer of its own,
// kept for the run, and libgll::d_* / libgrl::d_* point there; the MSL kernels
// read those buffers as `constant float*`.

#if !defined(__METAL_VERSION__)

#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/gpu/gpu.hpp"   // gpu::GPU_MODE, gpu::allocate, gpu::memcpy

#include <cstddef>

namespace WaveSem3D
{

namespace {

/// copy the `n` host values of `src` into a new device buffer; return it
template <typename T>
T* to_buffer(const T* src, std::size_t n)
{
    T* p = nullptr;
    gpuErrchk(gpu::allocate(p, n));
    gpuErrchk(gpu::memcpy(p, src, n * sizeof(T), gpu::MemcpyKind::HostToDevice));
    return p;
}

} // namespace

namespace libgll
{

ViewFixed<Real, NGLL, NGLL> d_hprime(nullptr), d_hprimeT(nullptr), d_hprime_wgllT(nullptr);
ViewFixed<Real, NGLLEM> d_wgll_elem(nullptr);
ViewFixed<Real, NGLL> d_wgll(nullptr);

void to_device()
{
    // only copy to the device when running in GPU mode
    if(!gpu::GPU_MODE) return;

    d_hprime    = ViewFixed<Real, NGLL, NGLL>(to_buffer(hprime.data(), NGLL * NGLL));
    d_hprimeT   = ViewFixed<Real, NGLL, NGLL>(to_buffer(hprimeT.data(), NGLL * NGLL));
    d_wgll_elem = ViewFixed<Real, NGLLEM>(to_buffer(wgll_elem.data(), NGLLEM));
    d_wgll      = ViewFixed<Real, NGLL>(to_buffer(wgll_real.data(), NGLL));
}

} // namespace libgll

namespace libgrl
{
// GRL has no hprime_wgllT counterpart, see libgrl.hpp
ViewFixed<Real, NGLLSF> d_hprime(nullptr), d_hprimeT(nullptr);
ViewFixed<Real, NGLLEM> d_wgrl_elem(nullptr);
ViewFixed<Real, NGLL> d_wgrl(nullptr);

void to_device()
{
    // only copy to the device when running in GPU mode
    if(!gpu::GPU_MODE) return;

    d_hprime    = ViewFixed<Real, NGLLSF>(to_buffer(hprime.data(), NGLLSF));
    d_hprimeT   = ViewFixed<Real, NGLLSF>(to_buffer(hprimeT.data(), NGLLSF));
    d_wgrl_elem = ViewFixed<Real, NGLLEM>(to_buffer(wgrl_elem.data(), NGLLEM));
    d_wgrl      = ViewFixed<Real, NGLL>(to_buffer(wgrl_real.data(), NGLL));
}

} // namespace libgrl

} // namespace WaveSem3D

#endif // !__METAL_VERSION__
