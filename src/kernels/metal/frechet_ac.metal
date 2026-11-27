// Metal counterpart of kernels/gpu/frechet_ac.cu (gpu-portability plan 4.10).
// Not ported: every launcher aborts. Reason: adjoint only (--adjoint, refused at init on Metal).

#if defined(__METAL_VERSION__)

// no MSL kernels

#else // the launchers

#include "kernels/metal/common.h"
#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

void compute_rho_kl_ac_gpu(
    Real dt,
    View<const Real,3> b_displ,
    View<const Real,3> a_accel,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
{ mpi::abort("compute_rho_kl_ac_gpu: not available on the Metal backend"); }

void compute_hess_kl_ac_gpu(
    Real dt,
    View<const Real,3> b_accel,
    View<const Real,3> a_accel,
    View<Real,2> hess_kl)
{ mpi::abort("compute_hess_kl_ac_gpu: not available on the Metal backend"); }

void compute_noatt_kl_ac_gpu(
    Real dt,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<Real,2> kappa_kl)
{ mpi::abort("compute_noatt_kl_ac_gpu: not available on the Metal backend"); }

void compute_att_kl_ac_gpu(
    Real dt, int NSLS,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const Real,3> a_att_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_k_dqi,
    View<Real,2> kappa_kl,
    View<Real,2> Qk_kl)
{ mpi::abort("compute_att_kl_ac_gpu: not available on the Metal backend"); }

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
