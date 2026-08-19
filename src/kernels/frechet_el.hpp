#ifndef _WAVESEM_KERNELS_FRECHET_EL_HPP
#define _WAVESEM_KERNELS_FRECHET_EL_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * Frechet (sensitivity) kernels for the elastic adjoint run. All of these ACCUMULATE
 * over time steps into their `*_kl` output, so the caller zeroes those once before the
 * time loop, not per step; `dt` is each sample's weight in that time integral. `b_*`
 * arguments are the forward/backward wavefield, `a_*` the adjoint one. Shapes use N for
 * the trailing GLL extent (constants::NGLLEM on the host, gpu::NGLL3PAD under gpu_mode).
 * Full per-parameter documentation lives beside each definition in frechet_el.cpp.
 */

void compute_rho_kl_el(
    Real dt,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<Real,2> rho_kl,bool gpu_mode = false);

/**
 * @brief pseudo-Hessian (adjoint-adjoint) kernel, for preconditioning the gradient.
 *        Accumulated over time steps; see frechet_el.cpp for the full parameter list.
 */
void compute_hess_kl_el(
    Real dt,
    View<const int,2> conn,
    View<const Real,2> b_accel,
    View<const Real,2> a_accel,
    View<Real,2> hess_kl,bool gpu_mode = false);

/**
 * @brief isotropic kappa/mu kernels, elastic (non-attenuating) medium.
 *        Accumulated over time steps; see frechet_el.cpp for the full parameter list.
 */
void compute_noatt_kl_iso_el(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl,bool gpu_mode = false);

/**
 * @brief anisotropic c_ij kernels, elastic (non-attenuating) medium.
 *        Accumulated over time steps; see frechet_el.cpp for the full parameter list.
 */
void compute_noatt_kl_aniso_el(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<Real,3> cij_kl,bool gpu_mode = false);

/**
 * @brief isotropic kernels for a viscoelastic medium; also needs the memory variables.
 *        Accumulated over time steps; see frechet_el.cpp for the full parameter list.
 */
void compute_att_kl_iso_el(
    Real dt, int NSLS,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_mu,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,2> scale_mu_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_m,
    View<const Real,3> Dfac_k_dqi,
    View<const Real,3> Dfac_m_dqi,
    View<const Real,4> M_st,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl,bool gpu_mode = false);

/**
 * @brief anisotropic kernels for a viscoelastic medium.
 *        Accumulated over time steps; see frechet_el.cpp for the full parameter list.
 */
void compute_att_kl_aniso_el(
    int count, int startid, int offset,
    Real dt, int NSLS,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,3> xcij,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_mu,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,2> scale_mu_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_m,
    View<const Real,3> Dfac_k_dqi,
    View<const Real,3> Dfac_m_dqi,
    View<const Real,3> M_tr,
    View<const Real,4> M_mu,
    View<Real,3> cij_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl);

/**
 * @brief boundary sensitivity across a solid-solid interface.
 *        Accumulated over time steps; see frechet_el.cpp for the full parameter list.
 */
void compute_boundary_kernels_el(
    View<const int,1> faces1,
    View<const int,1> faces2,
    View<const int,2> gll_nodes1,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,3> xcij,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const Real,4> b_ds,
    View<const Real,4> a_ds,
    const Real dt,
    const int offset,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl,
    bool gpu_mode = false
);


/**
 * @brief boundary sensitivity across the fluid-solid interface.
 *        Accumulated over time steps; see frechet_el.cpp for the full parameter list.
 */
void compute_boundary_kernels_coupling(
    View<const int,1> faces_ac,
    View<const int,1> faces_el,
    View<const int,2> gll_nodes_ac,
    View<const int,2> gll_nodes_el,
    View<const Real,3> norm,
    View<const int,2> conn_ac,
    View<const int,2> conn_el,
    View<const Real,2> xrho_ac,
    View<const Real,2> xrho_el,
    View<const Real,2> xkappa_ac,
    View<const Real,2> xkappa_el,
    View<const Real,2> xmu_el,
    View<const Real,3> xcij_el,
    View<const Real,1> b_chi,
    View<const Real,1> a_chi,
    View<const Real,1> a_ddci,
    View<const Real,3> b_displ_ac,
    View<const Real,3> a_displ_ac,
    View<const Real,3> a_accel_ac,
    View<const Real,2> b_displ_el,
    View<const Real,2> a_displ_el,
    View<const Real,2> a_accel_el,
    View<const Real,4> b_ds_ac,
    View<const Real,4> a_ds_ac,
    View<const Real,4> b_ds_el,
    View<const Real,4> a_ds_el,
    const Real dt,
    const int offset_el,
    const int offset_ac,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl,
    bool gpu_mode = false
);


} // namespace kernels
} // namespace WaveSem3D

#endif
