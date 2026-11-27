#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/gpu/gpu.hpp"   // gpu::GPU_MODE
#include "share/gpu/utils.cuh" // the vendor runtime header

#include <cstddef>

namespace WaveSem3D
{

namespace {

/// copy `bytes` of host `src` into the __constant__ array `sym`; return its device address
template <typename T, std::size_t N>
T* to_symbol(T (&sym)[N], const T* src, std::size_t bytes)
{
    void* p = nullptr;
#ifdef WSEM_GPU_HIP
    (void)hipMemcpyToSymbol(HIP_SYMBOL(sym), src, bytes);
    (void)hipGetSymbolAddress(&p, HIP_SYMBOL(sym));
#else
    (void)cudaMemcpyToSymbol(sym, src, bytes);
    (void)cudaGetSymbolAddress(&p, sym);
#endif
    return static_cast<T*>(p);
}

} // namespace
namespace libgll
{

ViewFixed<Real, NGLL, NGLL> d_hprime(nullptr), d_hprimeT(nullptr), d_hprime_wgllT(nullptr);
ViewFixed<Real, NGLLEM> d_wgll_elem(nullptr);
ViewFixed<Real, NGLL> d_wgll(nullptr);

// constant memory
__constant__ Real hprime_const_[NGLL * NGLL];
__constant__ Real hprimeT_const_[NGLL * NGLL];
__constant__ Real wgll_elem_const_[NGLLEM];
__constant__ Real wgll_const_[NGLL];


void to_device()
{
    // only copy to the device when running in GPU mode
    if(!gpu::GPU_MODE) return;

    // copy the host GLL tables into device constant memory and point the
    // d_* views at the constant-memory symbols
    d_hprime    = ViewFixed<Real, NGLL, NGLL>(to_symbol(hprime_const_, hprime.data(), NGLL * NGLL * sizeof(Real)));
    d_hprimeT   = ViewFixed<Real, NGLL, NGLL>(to_symbol(hprimeT_const_, hprimeT.data(), NGLL * NGLL * sizeof(Real)));
    //d_hprime_wgllT = ViewFixed<Real, NGLL, NGLL>(to_symbol(hprime_wgllT_const_, hprime_wgllT.data(), NGLL * NGLL * sizeof(Real)));
    d_wgll_elem = ViewFixed<Real, NGLLEM>(to_symbol(wgll_elem_const_, wgll_elem.data(), NGLLEM * sizeof(Real)));
    d_wgll      = ViewFixed<Real, NGLL>(to_symbol(wgll_const_, wgll_real.data(), NGLL * sizeof(Real)));
}

} // namespace libgll

namespace libgrl
{
// GRL has no hprime_wgllT counterpart, see libgrl.hpp
ViewFixed<Real, NGLLSF> d_hprime(nullptr), d_hprimeT(nullptr);
ViewFixed<Real, NGLLEM> d_wgrl_elem(nullptr);
ViewFixed<Real, NGLL> d_wgrl(nullptr);

// constant memory
__constant__ Real hprime_const_[NGLLSF];
__constant__ Real hprimeT_const_[NGLLSF];
__constant__ Real wgrl_elem_const_[NGLLEM];
__constant__ Real wgrl_const_[NGLL];


void to_device()
{
    // only copy to the device when running in GPU mode
    if(!gpu::GPU_MODE) return;

    // copy the host GRL tables into device constant memory and point the
    // d_* views at the constant-memory symbols
    d_hprime    = ViewFixed<Real, NGLLSF>(to_symbol(hprime_const_, hprime.data(), NGLLSF * sizeof(Real)));
    d_hprimeT   = ViewFixed<Real, NGLLSF>(to_symbol(hprimeT_const_, hprimeT.data(), NGLLSF * sizeof(Real)));
    d_wgrl_elem = ViewFixed<Real, NGLLEM>(to_symbol(wgrl_elem_const_, wgrl_elem.data(), NGLLEM * sizeof(Real)));
    d_wgrl      = ViewFixed<Real, NGLL>(to_symbol(wgrl_const_, wgrl_real.data(), NGLL * sizeof(Real)));
}

} // namespace libgrl

} // namespace WaveSem3D
