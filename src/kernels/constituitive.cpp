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

using constants::NGLLEM;

void LinearElastic::compute_stress_element(
    int ispec, const Real* __restrict strain, Real (*__restrict stress)[NGLLEM]) const
{
    // Keep the material dispatch outside the contiguous point loops.
    const ViewFixed<const Real,6,NGLLEM> e(strain);
    if(anisotropy) {
        for(int q = 0; q < NGLLEM; ++q) {
            compute_stress_aniso(ispec, q,
                e(0,q), e(1,q), e(2,q),
                e(3,q), e(4,q), e(5,q),
                stress[0][q], stress[1][q], stress[2][q],
                stress[3][q], stress[4][q], stress[5][q]);
        }
    }
    else {
        for(int q = 0; q < NGLLEM; ++q) {
            compute_stress_iso(ispec, q,
                e(0,q), e(1,q), e(2,q),
                e(3,q), e(4,q), e(5,q),
                stress[0][q], stress[1][q], stress[2][q],
                stress[3][q], stress[4][q], stress[5][q]);
        }
    }
}

// Loop over mechanisms in the same order as the point law. Each inner loop
// streams one element's contiguous memory rows and accumulates into local stress.
template<bool Aniso, bool RK>
static void add_relaxation(
    const ViscoElastic& model, int ispec, const Real* __restrict strain,
    Real (*__restrict stress)[NGLLEM], const Real* bulk, const Real* shear)
{
    const int nsls = static_cast<int>(model.Dfac_k.extent(1));

    for(int p = 0; p < nsls; ++p) {
        const Real* dk = &model.Dfac_k(ispec,p,0);
        const Real* dm = &model.Dfac_m(ispec,p,0);
        Real* __restrict state = &model.att_eps(ispec,p,0,0);
        Real* __restrict rhs = RK ? &model.att_eps_rhs(ispec,p,0,0) : nullptr;
        const Real c0 = model.mem_coef(p,0); // decay rate for RK
        const Real c2 = RK ? 0 : model.mem_coef(p,2);
        const Real r = RK ? 0 : model.mem_coef(p,1) / c0;
        auto memory = [&](int v, int q) {
            const int i = v*NGLLEM + q;
            if constexpr(RK) {
                const Real m = state[i];
                rhs[i] = -c0 * m + strain[i];
                return m;
            }
            else {
                const Real m = c0 * state[i] + c2 * strain[i];
                state[i] = m + r * strain[i];
                return m;
            }
        };

        // Only the normal components share a trace. Separate the shear
        // streams to keep the SIMD loop's working set small.
        for(int q = 0; q < NGLLEM; ++q) {
            const Real xx = memory(0,q), yy = memory(1,q), zz = memory(2,q);
            const Real tr = xx + yy + zz;
            const Real ts = 2 * shear[q] * dm[q];
            if constexpr(Aniso) {
                const Real tk = bulk[q] * dk[q] * tr;
                const Real mean = tr * Real(1./3.);
                stress[0][q] += tk + ts * (xx - mean);
                stress[1][q] += tk + ts * (yy - mean);
                stress[2][q] += tk + ts * (zz - mean);
            }
            else {
                const Real tk = (bulk[q] * dk[q] - Real(2./3.) * shear[q] * dm[q]) * tr;
                stress[0][q] += tk + ts * xx;
                stress[1][q] += tk + ts * yy;
                stress[2][q] += tk + ts * zz;
            }
        }
        for(int q = 0; q < NGLLEM; ++q) {
            if constexpr(Aniso) {
                const StiffnessView C(&model.c21(ispec,0,0));
                stress[3][q] += C(15,q) * dm[q] * 2 * memory(3,q);
                stress[4][q] += C(18,q) * dm[q] * 2 * memory(4,q);
                stress[5][q] += C(20,q) * dm[q] * 2 * memory(5,q);
            }
            else {
                const Real ts = 2 * shear[q] * dm[q];
                stress[3][q] += ts * memory(3,q);
                stress[4][q] += ts * memory(4,q);
                stress[5][q] += ts * memory(5,q);
            }
        }
    }
}

void ViscoElastic::compute_stress_element(
    int ispec, const Real* __restrict strain, Real (*__restrict stress)[NGLLEM]) const
{
    const ViewFixed<const Real,6,NGLLEM> e(strain);
    if(anisotropy) {
        alignas(32) Real bulk[NGLLEM], shear[NGLLEM];
        for(int q = 0; q < NGLLEM; ++q) {
            instantaneous_aniso(ispec, q, bulk[q], shear[q],
                e(0,q), e(1,q), e(2,q),
                e(3,q), e(4,q), e(5,q),
                stress[0][q], stress[1][q], stress[2][q],
                stress[3][q], stress[4][q], stress[5][q]);
        }
        if(is_rk) add_relaxation<true,true>(*this, ispec, strain, stress, bulk, shear);
        else      add_relaxation<true,false>(*this, ispec, strain, stress, bulk, shear);
    }
    else {
        const Real* bulk = &xkappa(ispec,0);
        const Real* shear = &xmu(ispec,0);
        for(int q = 0; q < NGLLEM; ++q) {
            const Real tr = e(0,q) + e(1,q) + e(2,q);
            const Real sm = scale_m(ispec,q);
            const Real tk = (bulk[q] * scale_k(ispec,q) - Real(2./3.) * shear[q] * sm) * tr;
            const Real ts = 2 * shear[q] * sm;
            stress[0][q] = tk + ts * e(0,q);
            stress[1][q] = tk + ts * e(1,q);
            stress[2][q] = tk + ts * e(2,q);
            stress[3][q] = ts * e(3,q);
            stress[4][q] = ts * e(4,q);
            stress[5][q] = ts * e(5,q);
        }
        if(is_rk) add_relaxation<false,true>(*this, ispec, strain, stress, bulk, shear);
        else      add_relaxation<false,false>(*this, ispec, strain, stress, bulk, shear);
    }
}

} // namespace kernels

} // namespace WaveSem3D
