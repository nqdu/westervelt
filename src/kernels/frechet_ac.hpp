#ifndef _WSEM_KERNELS_FRECHET_AC_HPP
#define _WSEM_KERNELS_FRECHET_AC_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * Frechet (sensitivity) kernels for the acoustic adjoint run, the counterpart of
 * frechet_el.hpp. All of these ACCUMULATE over time steps into their `*_kl` output, so
 * the caller zeroes those once before the time loop, not per step; `dt` is each sample's
 * weight in that time integral. `b_*` arguments are the forward/backward wavefield, `a_*`
 * the adjoint one. Shapes use N for the trailing GLL extent (constants::NGLLEM on the
 * host, gpu::NGLL3PAD under gpu_mode). Full per-parameter documentation lives beside each
 * definition in frechet_ac.cpp.
 */

/**
 * @brief density kernel, with respect to ln(rho).
 *        Accumulated over time steps; see frechet_ac.cpp for the full parameter list.
 */
void compute_rho_kl_ac(
    Real dt,
    View<const Real,3> b_displ,
    View<const Real,3> a_accel,
    View<const Real,2> xrho,
    View<Real,2> rho_kl,bool gpu_mode = false);

/**
 * @brief pseudo-Hessian (adjoint-adjoint) kernel, for preconditioning the gradient.
 *        Accumulated over time steps; see frechet_ac.cpp for the full parameter list.
 */
void compute_hess_kl_ac(
    Real dt,
    View<const Real,3> b_accel,
    View<const Real,3> a_accel,
    View<Real,2> hess_kl,bool gpu_mode = false);

/**
 * @brief bulk-modulus kernel, non-attenuating fluid, with respect to ln(kappa).
 *        Accumulated over time steps; see frechet_ac.cpp for the full parameter list.
 */
void compute_noatt_kl_ac(
    Real dt,
    View<const Real,1> b_chi,
    View<const Real,1> a_ddchi,
    View<const int,2> conn,
    View<const Real,2> xkappa,
    View<Real,2> kappa_kl,bool gpu_mode = false);

/**
 * @brief bulk-modulus and quality-factor kernels, attenuating fluid.
 *        Accumulated over time steps; see frechet_ac.cpp for the full parameter list.
 */
void compute_att_kl_ac(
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
    View<Real,2> Qk_kl,bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
