// Metal counterpart of kernels/gpu/heat_eq.cu (gpu-portability plan 4.10).
// Not ported: every launcher aborts. Reason: heat solver / TASI only (refused at init on Metal).

#if defined(__METAL_VERSION__)

// no MSL kernels

#else // the launchers

#include "kernels/metal/common.h"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{
namespace kernels
{

void compute_forces_heat_gpu(
    View<const Real,1> temperature,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    View<const Real,3> k_off,
    int ispec_start, int nspec_used,
    View<Real,1> force)
{ mpi::abort("compute_forces_heat_gpu: not available on the Metal backend"); }

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
