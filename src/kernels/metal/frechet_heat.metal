// Metal counterpart of kernels/gpu/frechet_heat.cu (gpu-portability plan 4.10).
// Not ported: every launcher aborts. Reason: TASI/heat adjoint only (refused at init on Metal).

#if defined(__METAL_VERSION__)

// no MSL kernels

#else // the launchers

#include "kernels/metal/common.h"
#include "tensor.hpp"
#include "numerical.hpp"
#include "constants.hpp"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{
namespace kernels
{

void compute_heat_kl_gpu(
    Real w, View<const Real,1> b_theta, View<const Real,1> a_theta,
    View<const Real,1> a_rate, View<const int,2> conn, View<const Real,4> jacomat,
    View<const Real,2> cvxrho, View<const Real,3> kappa_T,
    int ielem_start, int nelem, View<Real,2> h_kl, View<Real,3> k_kl)
{ mpi::abort("compute_heat_kl_gpu: not available on the Metal backend"); }

void compute_thermo_solid_kl_gpu(
    Real w, View<const Real,3> b_strain, View<const Real,3> a_strain,
    View<const Real,1> b_theta, View<const Real,1> a_rate, View<const int,2> conn_theta,
    View<const Real,2> kappa, View<const Real,2> alpha_T, Real T0,
    int nspec, int offset, View<Real,2> alpha_kl, View<Real,2> kappa_kl)
{ mpi::abort("compute_thermo_solid_kl_gpu: not available on the Metal backend"); }

void compute_thermo_fluid_kl_gpu(
    Real w, View<const Real,1> b_ddchi, View<const Real,1> a_chi, View<const int,2> conn_chi,
    View<const Real,1> b_theta, View<const Real,1> a_rate, View<const int,2> conn_theta,
    View<const Real,2> kappa, View<const Real,2> alpha_T, Real T0,
    int nspec, int offset, View<Real,2> alpha_kl, View<Real,2> kappa_kl)
{ mpi::abort("compute_thermo_fluid_kl_gpu: not available on the Metal backend"); }

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
