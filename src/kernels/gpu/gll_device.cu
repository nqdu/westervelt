#include "kernels/gpu/gll_device.cuh"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{
namespace gpu
{

ViewFixed<Real, NGLL, NGLL> d_hprime(nullptr), d_hprimeT(nullptr), d_hprime_wgllT(nullptr);
ViewFixed<Real, NGLLEM> d_wgll_elem(nullptr);
ViewFixed<Real, NGLL> d_wgll(nullptr);

// constant memory 
__constant__ Real hprime_const_[NGLL * NGLL];
__constant__ Real hprimeT_const_[NGLL * NGLL];
__constant__ Real hprime_wgllT_const_[NGLL * NGLL];
__constant__ Real wgll_elem_const_[NGLLEM];
__constant__ Real wgll_const_[NGLL];


void init_device_gll()
{
    // set constant memory
    cudaMemcpyToSymbol(hprime_const_, libgll::hprime.data_handle(), NGLL * NGLL * sizeof(Real));
    cudaMemcpyToSymbol(hprimeT_const_, libgll::hprimeT.data_handle(), NGLL * NGLL * sizeof(Real));
    cudaMemcpyToSymbol(hprime_wgllT_const_, libgll::hprime_wgllT.data_handle(), NGLL * NGLL * sizeof(Real));
    cudaMemcpyToSymbol(wgll_elem_const_, libgll::wgll_elem.data_handle(), NGLLEM * sizeof(Real));
    cudaMemcpyToSymbol(wgll_const_, libgll::wgll.data_handle(), NGLL * sizeof(Real));

    // map constant memory to device views
    d_hprime       = ViewFixed<Real, NGLL, NGLL>(hprime_const_);
    d_hprimeT      = ViewFixed<Real, NGLL, NGLL>(hprimeT_const_);
    d_hprime_wgllT = ViewFixed<Real, NGLL, NGLL>(hprime_wgllT_const_);
    d_wgll_elem    = ViewFixed<Real, NGLLEM>(wgll_elem_const_);
    d_wgll         = ViewFixed<Real, NGLL>(wgll_const_);
}

void finalize_device_gll()
{
    // No need to free constant memory
}

} // namespace gpu
} // namespace WaveSem3D
