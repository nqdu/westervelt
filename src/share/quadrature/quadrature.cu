#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/gpu/gpu.hpp"   // gpu::GPU_MODE

namespace WaveSem3D
{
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

    // copy the host GLL tables into device constant memory
    cudaMemcpyToSymbol(hprime_const_, hprime.data(), NGLL * NGLL * sizeof(Real));
    cudaMemcpyToSymbol(hprimeT_const_, hprimeT.data(), NGLL * NGLL * sizeof(Real));
    //cudaMemcpyToSymbol(hprime_wgllT_const_, hprime_wgllT.data(), NGLL * NGLL * sizeof(Real));
    cudaMemcpyToSymbol(wgll_elem_const_, wgll_elem.data(), NGLLEM * sizeof(Real));
    cudaMemcpyToSymbol(wgll_const_, wgll_real.data(), NGLL * sizeof(Real));

    // point the d_* views at the constant-memory symbols
    Real *ptr_symbol;
    cudaGetSymbolAddress((void**)&ptr_symbol, hprime_const_);
    d_hprime       = ViewFixed<Real, NGLL, NGLL>(ptr_symbol);
    cudaGetSymbolAddress((void**)&ptr_symbol, hprimeT_const_);
    d_hprimeT      = ViewFixed<Real, NGLL, NGLL>(ptr_symbol);
    //cudaGetSymbolAddress((void**)&ptr_symbol, hprime_wgllT_const_);
    //d_hprime_wgllT = ViewFixed<Real, NGLL, NGLL>(ptr_symbol);
    cudaGetSymbolAddress((void**)&ptr_symbol, wgll_elem_const_);
    d_wgll_elem    = ViewFixed<Real, NGLLEM>(ptr_symbol);
    cudaGetSymbolAddress((void**)&ptr_symbol, wgll_const_);
    d_wgll         = ViewFixed<Real, NGLL>(ptr_symbol);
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

    // copy the host GRL tables into device constant memory
    cudaMemcpyToSymbol(hprime_const_, hprime.data(), NGLLSF * sizeof(Real));
    cudaMemcpyToSymbol(hprimeT_const_, hprimeT.data(), NGLLSF * sizeof(Real));
    cudaMemcpyToSymbol(wgrl_elem_const_, wgrl_elem.data(), NGLLEM * sizeof(Real));
    cudaMemcpyToSymbol(wgrl_const_, wgrl_real.data(), NGLL * sizeof(Real));

    // point the d_* views at the constant-memory symbols
    Real *ptr_symbol;
    cudaGetSymbolAddress((void**)&ptr_symbol, hprime_const_);
    d_hprime    = ViewFixed<Real, NGLLSF>(ptr_symbol);
    cudaGetSymbolAddress((void**)&ptr_symbol, hprimeT_const_);
    d_hprimeT   = ViewFixed<Real, NGLLSF>(ptr_symbol);
    cudaGetSymbolAddress((void**)&ptr_symbol, wgrl_elem_const_);
    d_wgrl_elem = ViewFixed<Real, NGLLEM>(ptr_symbol);
    cudaGetSymbolAddress((void**)&ptr_symbol, wgrl_const_);
    d_wgrl      = ViewFixed<Real, NGLL>(ptr_symbol);
}

} // namespace libgrl

} // namespace WaveSem3D
