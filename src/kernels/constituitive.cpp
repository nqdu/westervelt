#include "kernels/constituitive.hpp"

namespace WaveSem3D
{

namespace kernels
{

LinearElastic::LinearElastic() = default;

LinearElastic::LinearElastic(View<const Real,2> kappa_in,
                             View<const Real,2> mu_in)
    : mu(mu_in),
      kappa(kappa_in),
      anisotropy(false)
{
}

LinearElastic::LinearElastic(View<const Real,3> c21_in)
    : c21(c21_in),
      anisotropy(true)
{
}

ViscoElastic::ViscoElastic() = default;

ViscoElastic::ViscoElastic(View<const Real,2> scale_k_in,
                           View<const Real,2> scale_m_in,
                           View<const Real,2> xkappa_in,
                           View<const Real,2> xmu_in,
                           View<const Real,3> Dfac_k_in,
                           View<const Real,3> Dfac_m_in,
                           View<Real,4> att_eps_in,
                           View<Real,4> att_eps_rhs_in,
                           View<const Real,2> mem_coef_in,
                           bool is_rk_in)
    : scale_k(scale_k_in),
      scale_m(scale_m_in),
      xkappa(xkappa_in),
      xmu(xmu_in),
      Dfac_k(Dfac_k_in),
      Dfac_m(Dfac_m_in),
      att_eps(att_eps_in),
      att_eps_rhs(att_eps_rhs_in),
      mem_coef(mem_coef_in),
      is_rk(is_rk_in),
      anisotropy(false)
{
}

ViscoElastic::ViscoElastic(View<const Real,2> scale_k_in,
                           View<const Real,2> scale_m_in,
                           View<const Real,3> c21_in,
                           View<const Real,3> Dfac_k_in,
                           View<const Real,3> Dfac_m_in,
                           View<Real,4> att_eps_in,
                           View<Real,4> att_eps_rhs_in,
                           View<const Real,2> mem_coef_in,
                           bool is_rk_in)
    : scale_k(scale_k_in),
      scale_m(scale_m_in),
      Dfac_k(Dfac_k_in),
      Dfac_m(Dfac_m_in),
      att_eps(att_eps_in),
      att_eps_rhs(att_eps_rhs_in),
      mem_coef(mem_coef_in),
      is_rk(is_rk_in),
      c21(c21_in),
      anisotropy(true)
{
}

} // namespace kernels

} // namespace WaveSem3D
