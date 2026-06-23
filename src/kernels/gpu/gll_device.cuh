#ifndef _WAVESEM_KERNELS_GPU_GLL_DEVICE_CUH
#define _WAVESEM_KERNELS_GPU_GLL_DEVICE_CUH

#include "tensor.hpp"
#include "constants.hpp"

// NOTE: this extends WaveSem3D::gpu (declared in include/gpu.hpp) rather than
// introducing a separate WaveSem3D::kernels::gpu namespace, so that
// unqualified `gpu::` lookups from within WaveSem3D::kernels resolve to the
// same namespace that holds NGLL3PAD.
namespace WaveSem3D
{
namespace gpu
{

using constants::NGLL;
using constants::NGLLEM;

// Device-resident mirrors of the host GLL tables computed by
// libgll::initialize() (src/share/quadrature/libgll.hpp). The CUDA kernels cannot
// dereference the host-side ViewFixed objects in libgll::*, so these are
// populated once (after libgll::initialize()) by init_device_gll() below and
// passed into the __global__ kernels instead.
extern ViewFixed<Real, NGLL, NGLL> d_hprime, d_hprimeT, d_hprime_wgllT;
extern ViewFixed<Real, NGLLEM> d_wgll_elem;
extern ViewFixed<Real, NGLL> d_wgll;

// Allocate device storage and copy the current contents of libgll::hprime,
// libgll::hprimeT, libgll::hprime_wgllT, libgll::wgll, libgll::wgll_elem to
// the device. Must be called once, after libgll::initialize().
void init_device_gll();

// Free the device storage allocated by init_device_gll().
void finalize_device_gll();

} // namespace gpu
} // namespace WaveSem3D

#endif
