#ifndef _WAVESEM_KERNELS_FRECHET_EL_HPP
#define _WAVESEM_KERNELS_FRECHET_EL_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

void compute_rho_kl_el(
    Real dt,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<Real,2> rho_kl,bool gpu_mode = false);

void compute_hess_kl_el(
    Real dt,
    View<const int,2> conn,
    View<const Real,2> b_accel,
    View<const Real,2> a_accel,
    View<Real,2> hess_kl,bool gpu_mode = false);

void compute_noatt_kl_iso_el(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl,bool gpu_mode = false);

void compute_noatt_kl_aniso_el(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<Real,3> cij_kl,bool gpu_mode = false);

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

} // namespace kernels
} // namespace WaveSem3D

#endif
