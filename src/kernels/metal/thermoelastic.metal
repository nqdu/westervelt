// Metal counterpart of kernels/gpu/thermoelastic.cu (gpu-portability plan 4.10).
// Not ported: every launcher aborts. Reason: TASI only (refused at init on Metal).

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

void add_thermal_stress_force_gpu(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_u,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,2> force)
{ mpi::abort("add_thermal_stress_force_gpu: not available on the Metal backend"); }

void add_strain_rate_heat_solid_gpu(
    View<const Real,2> veloc,
    View<const int,2> conn_u,
    View<const int,2> conn_theta,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> load)
{ mpi::abort("add_strain_rate_heat_solid_gpu: not available on the Metal backend"); }

void add_thermo_acoustic_coupling_gpu(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_chi,
    View<const Real,2> jacodet,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> out)
{ mpi::abort("add_thermo_acoustic_coupling_gpu: not available on the Metal backend"); }

void add_thermo_acoustic_coupling_transpose_gpu(
    View<const Real,1> chi,
    View<const int,2> conn_chi,
    View<const int,2> conn_theta,
    View<const Real,2> jacodet,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> out)
{ mpi::abort("add_thermo_acoustic_coupling_transpose_gpu: not available on the Metal backend"); }

void add_interface_normal_scatter_gpu(
    View<const Real,1> in,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal, int offset_scal,
    View<const int,2> conn_vec, int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T, int offset_kappa,
    Real scale,
    View<Real,2> force)
{ mpi::abort("add_interface_normal_scatter_gpu: not available on the Metal backend"); }

void add_interface_normal_gather_gpu(
    View<const Real,2> displ,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal, int offset_scal,
    View<const int,2> conn_vec, int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T, int offset_kappa,
    Real scale,
    View<Real,1> out)
{ mpi::abort("add_interface_normal_gather_gpu: not available on the Metal backend"); }

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
