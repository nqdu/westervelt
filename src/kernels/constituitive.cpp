#include "kernels/constituitive.hpp"

namespace WaveSem3D
{

namespace kernels
{

IsoLinearElastic::IsoLinearElastic() = default;

IsoLinearElastic::IsoLinearElastic(View<const Real,2> kappa_in,
                                   View<const Real,2> mu_in)
{
    kappa = kappa_in;
    mu = mu_in;
}

AnisoLinearElastic::AnisoLinearElastic() = default;

AnisoLinearElastic::AnisoLinearElastic(View<const Real,3> c21_in)
    : c21(c21_in)
{
}

ViscoElastic::ViscoElastic() = default;

ViscoElastic::ViscoElastic(View<const Real,2> scale_k_in,
                           View<const Real,2> scale_m_in,
                           View<const Real,2> xkappa_in,
                           View<const Real,2> xmu_in,
                           View<const Real,3> Dfac_k_in,
                           View<const Real,3> Dfac_m_in,
                           View<const Real,4> att_mem_eps_in)
    : scale_k(scale_k_in),
      scale_m(scale_m_in),
      xkappa(xkappa_in),
      xmu(xmu_in),
      Dfac_k(Dfac_k_in),
      Dfac_m(Dfac_m_in),
      att_mem_eps(att_mem_eps_in)
{
}

} // namespace kernels

} // namespace WaveSem3D
