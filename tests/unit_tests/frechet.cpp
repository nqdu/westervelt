// Frechet kernels against what they differentiate: the anisotropic kernel against the
// stress law the solver applies, the *_dqi factors against finite differences of the
// factors themselves. Host only: CI has no GPU.

#include <gtest/gtest.h>

#include "constants.hpp"
#include "database/attenuation_table.hpp"
#include "kernels/constituitive.hpp"
#include "kernels/frechet_ac.hpp"
#include "kernels/frechet_el.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

using namespace WaveSem3D;
using constants::NGLLEM;
using constants::NDIM;

namespace {

constexpr int NSLS = 3;
constexpr int NSPEC = 2;
constexpr Real DT = 0.5;

Real value(int seed)
{
    return (Real)(0.25 + std::fmod(0.61803398875 * (seed + 1), 1.0));
}

struct Vec {
    std::vector<Real> data;
    explicit Vec(std::size_t n, int seed) : data(n)
    {
        for(std::size_t i = 0; i < n; i++) data[i] = value(seed + (int)i);
    }
};

// One point's aniso inputs on the host, with memory held in the RK slot so that
// ViscoElastic only reads it and the factors can be swapped per pairing.
struct AnisoInputs {
    Vec eps_a{6 * NSPEC * NGLLEM, 100}, eps_b{6 * NSPEC * NGLLEM, 200};
    Vec c21{21 * NSPEC * NGLLEM, 300}, mem{(std::size_t)NSLS * 6 * NSPEC * NGLLEM, 400};
    Vec sk{NSPEC * NGLLEM, 500}, sm{NSPEC * NGLLEM, 600};
    Vec skq{NSPEC * NGLLEM, 700}, smq{NSPEC * NGLLEM, 800};
    Vec dk{(std::size_t)NSLS * NSPEC * NGLLEM, 900}, dm{(std::size_t)NSLS * NSPEC * NGLLEM, 1000};
    Vec dkq{(std::size_t)NSLS * NSPEC * NGLLEM, 1100}, dmq{(std::size_t)NSLS * NSPEC * NGLLEM, 1200};

    View<const Real,3> a() const { return View<const Real,3>(eps_a.data.data(), NSPEC, 6, NGLLEM); }
    View<const Real,3> b() const { return View<const Real,3>(eps_b.data.data(), NSPEC, 6, NGLLEM); }
    View<const Real,3> c() const { return View<const Real,3>(c21.data.data(), NSPEC, 21, NGLLEM); }
    View<const Real,4> m() const { return View<const Real,4>(mem.data.data(), NSPEC, NSLS, 6, NGLLEM); }
};

View<const Real,2> v2(const Vec &x) { return View<const Real,2>(x.data.data(), NSPEC, NGLLEM); }
View<const Real,3> v3(const Vec &x) { return View<const Real,3>(x.data.data(), NSPEC, NSLS, NGLLEM); }

// sigma(a_eps, att_eps) : b_eps, through the solver's own stress law
Real pairing(const AnisoInputs &in, const std::vector<Real> &c, const std::vector<Real> &sk,
             const std::vector<Real> &sm, const std::vector<Real> &dk,
             const std::vector<Real> &dm, int ispec, int q)
{
    std::vector<Real> mem_copy = in.mem.data, rhs(mem_copy.size()), w(NSLS, 1.);
    kernels::ViscoElastic law(
        View<const Real,2>(sk.data(), NSPEC, NGLLEM), View<const Real,2>(sm.data(), NSPEC, NGLLEM),
        View<const Real,3>(c.data(), NSPEC, 21, NGLLEM),
        View<const Real,3>(dk.data(), NSPEC, NSLS, NGLLEM), View<const Real,3>(dm.data(), NSPEC, NSLS, NGLLEM),
        View<Real,4>(mem_copy.data(), NSPEC, NSLS, 6, NGLLEM), View<Real,4>(rhs.data(), NSPEC, NSLS, 6, NGLLEM),
        View<const Real,2>(w.data(), NSLS, 1), true);
    auto a = in.a(); auto b = in.b();
    Real s[6];
    law.compute_stress(ispec, q, a(ispec,0,q), a(ispec,1,q), a(ispec,2,q), a(ispec,3,q), a(ispec,4,q), a(ispec,5,q),
                       s[0], s[1], s[2], s[3], s[4], s[5]);
    return s[0]*b(ispec,0,q) + s[1]*b(ispec,1,q) + s[2]*b(ispec,2,q)
         + 2*(s[3]*b(ispec,3,q) + s[4]*b(ispec,4,q) + s[5]*b(ispec,5,q));
}

struct AnisoOut {
    std::vector<Real> cij, qk, qm;
    AnisoOut() : cij(21 * NSPEC * NGLLEM, 0.), qk(NSPEC * NGLLEM, 0.), qm(NSPEC * NGLLEM, 0.) {}
};

void run_host(const AnisoInputs &in, AnisoOut &out)
{
    kernels::compute_att_kl_aniso_el(DT, NSLS, in.b(), in.a(), in.c(),
        v2(in.sk), v2(in.sm), v2(in.skq), v2(in.smq), v3(in.dk), v3(in.dm), v3(in.dkq), v3(in.dmq), in.m(),
        View<Real,3>(out.cij.data(), NSPEC, 21, NGLLEM),
        View<Real,2>(out.qk.data(), NSPEC, NGLLEM), View<Real,2>(out.qm.data(), NSPEC, NGLLEM));
}

constexpr double REL = 2e-3;

} // namespace

// The law is linear in every c_ij, also through Ebar, mubar, Kbar, so a unit step gives
// the exact derivative, and each kernel entry must equal it.
TEST(FrechetAniso, EachEntryIsTheDerivativeOfTheStressLaw)
{
    AnisoInputs in;
    AnisoOut out;
    run_host(in, out);
    for(int ispec = 0; ispec < NSPEC; ispec++) {
    for(int q = 0; q < NGLLEM; q += 7) {
        const Real base = pairing(in, in.c21.data, in.sk.data, in.sm.data, in.dk.data, in.dm.data, ispec, q);
        for(int k = 0; k < 21; k++) {
            auto c = in.c21.data;
            c[(ispec * 21 + k) * NGLLEM + q] += (Real)1.;
            const double expected = -DT * (double)(pairing(in, c, in.sk.data, in.sm.data, in.dk.data, in.dm.data, ispec, q) - base);
            const double got = out.cij[(ispec * 21 + k) * NGLLEM + q];
            EXPECT_NEAR(got, expected, REL * (1. + std::fabs(expected))) << "c21 entry " << k;
        }
    }}
}

// The stress law with the dqi factors in place of the bulk (or shear) factors, less the
// part they do not touch, is what the Q kernels contract.
TEST(FrechetAniso, QKernelsFollowTheDqiFactors)
{
    AnisoInputs in;
    AnisoOut out;
    run_host(in, out);
    std::vector<Real> zero2(NSPEC * NGLLEM, 0.), zero3(NSLS * NSPEC * NGLLEM, 0.);
    for(int ispec = 0; ispec < NSPEC; ispec++) {
    for(int q = 0; q < NGLLEM; q += 7) {
        const Real none = pairing(in, in.c21.data, zero2, zero2, zero3, zero3, ispec, q);
        const double qk = -DT * (double)(pairing(in, in.c21.data, in.skq.data, zero2, in.dkq.data, zero3, ispec, q) - none);
        const double qm = -DT * (double)(pairing(in, in.c21.data, zero2, in.smq.data, zero3, in.dmq.data, ispec, q) - none);
        EXPECT_NEAR(out.qk[ispec * NGLLEM + q], qk, REL * (1. + std::fabs(qk)));
        EXPECT_NEAR(out.qm[ispec * NGLLEM + q], qm, REL * (1. + std::fabs(qm)));
    }}
}

// unit scale and no memory: the elastic derivative, -dt d/dc (e_b^T C e_a)
TEST(FrechetAniso, ReducesToElasticWithoutAttenuation)
{
    AnisoInputs in;
    std::fill(in.sk.data.begin(), in.sk.data.end(), (Real)1.);
    std::fill(in.sm.data.begin(), in.sm.data.end(), (Real)1.);
    std::fill(in.dk.data.begin(), in.dk.data.end(), (Real)0.);
    std::fill(in.dm.data.begin(), in.dm.data.end(), (Real)0.);
    AnisoOut out;
    run_host(in, out);
    auto a = in.a(); auto b = in.b();
    const int q = 3;
    EXPECT_NEAR(out.cij[0 * NGLLEM + q], -DT * a(0,0,q) * b(0,0,q), 1e-5);
    EXPECT_NEAR(out.cij[1 * NGLLEM + q], -DT * (a(0,1,q) * b(0,0,q) + a(0,0,q) * b(0,1,q)), 1e-5);
    EXPECT_NEAR(out.cij[15 * NGLLEM + q], -DT * 4 * a(0,3,q) * b(0,3,q), 1e-5);
}

// the elastic kernel must be the zero-attenuation limit of the attenuating one, entry by entry
TEST(FrechetAniso, NoAttenuationKernelIsTheLimitOfTheAttenuatingOne)
{
    AnisoInputs in;
    std::fill(in.sk.data.begin(), in.sk.data.end(), (Real)1.);
    std::fill(in.sm.data.begin(), in.sm.data.end(), (Real)1.);
    std::fill(in.dk.data.begin(), in.dk.data.end(), (Real)0.);
    std::fill(in.dm.data.begin(), in.dm.data.end(), (Real)0.);
    AnisoOut att;
    run_host(in, att);
    std::vector<Real> noatt(21 * NSPEC * NGLLEM, 0.);
    kernels::compute_noatt_kl_aniso_el(DT, in.b(), in.a(), View<Real,3>(noatt.data(), NSPEC, 21, NGLLEM));
    for(std::size_t i = 0; i < noatt.size(); i++) EXPECT_NEAR(noatt[i], att.cij[i], 1e-4) << i;
}

TEST(FrechetRho, ElasticFollowsTheSameFormAsTheStiffnessKernels)
{
    constexpr int NDOF = NSPEC * NGLLEM;
    std::vector<int> conn(NDOF);
    for(int i = 0; i < NDOF; i++) conn[i] = i;
    Vec bu(NDOF * NDIM, 1), aa(NDOF * NDIM, 2000), rho(NDOF, 3000);
    std::vector<Real> kl(NDOF, 0.);
    View<const Real,2> vb(bu.data.data(), NDOF, NDIM), va(aa.data.data(), NDOF, NDIM);
    kernels::compute_rho_kl_el(DT, vb, va, View<const int,2>(conn.data(), NSPEC, NGLLEM), v2(rho),
                               View<Real,2>(kl.data(), NSPEC, NGLLEM));
    for(int i = 0; i < NDOF; i++) {
        double dot = 0.;
        for(int d = 0; d < NDIM; d++) dot += (double)vb(i,d) * va(i,d);
        EXPECT_NEAR(kl[i], -DT * rho.data[i] * dot, 1e-4);
    }
}

// d(scale)/dQ^-1 and d(Dfactor)/dQ^-1 against central differences of set_sls_model()
TEST(FrechetDqi, MatchesFiniteDifferencesOfTheFactors)
{
    std::vector<Real> tau_ref(NSLS), w_ref(NSLS);
    const Real fmin = 0.01, fmax = 1., f_ref = 0.1;
    get_sls_ref_model(fmin, fmax, NSLS, tau_ref.data(), w_ref.data());

    for(bool is_modulus : {true, false}) {
    for(double q0 : {1. / 200., 1. / 50., 1. / 20.}) {
        const double h = 0.02 * q0;
        auto factors = [&](double qinv, std::vector<Real> &s, std::vector<Real> &d) {
            std::vector<Real> Q(NGLLEM, (Real)qinv);
            s.resize(NGLLEM); d.resize(NSLS * NGLLEM);
            set_sls_model(tau_ref.data(), w_ref.data(), NSLS, f_ref, fmin, fmax,
                          View<const Real,2>(Q.data(), 1, NGLLEM), s.data(), d.data(), is_modulus);
        };
        std::vector<Real> sp, dp, sm, dm;
        factors(q0 + h, sp, dp);
        factors(q0 - h, sm, dm);

        std::vector<Real> Q(NGLLEM, (Real)q0), sq(NGLLEM), dq(NSLS * NGLLEM);
        set_sls_model_dqi(tau_ref.data(), w_ref.data(), NSLS, f_ref, fmin, fmax,
                          View<const Real,2>(Q.data(), 1, NGLLEM), sq.data(), dq.data(), is_modulus);

        const double fd_s = ((double)sp[0] - sm[0]) / (2 * h);
        EXPECT_NEAR(sq[0], fd_s, 5e-3 * std::fabs(fd_s) + 1e-3) << "modulus " << is_modulus << " qinv " << q0;
        for(int p = 0; p < NSLS; p++) {
            const double fd = ((double)dp[p * NGLLEM] - dm[p * NGLLEM]) / (2 * h);
            EXPECT_NEAR(dq[p * NGLLEM], fd, 5e-3 * std::fabs(fd) + 1e-3)
                << "mechanism " << p << " modulus " << is_modulus << " qinv " << q0;
        }
    }}
}

TEST(FrechetAcoustic, HostFormulasAndNoAttenuationLimit)
{
    constexpr int NDOF = NSPEC * NGLLEM;
    std::vector<int> conn(NDOF);
    for(int i = 0; i < NDOF; i++) conn[i] = NDOF - 1 - i;
    Vec chi(NDOF, 1), ddchi(NDOF, 2000), rho(NDOF, 3000), kappa(NDOF, 4000);
    Vec bu(NSPEC * NDIM * NGLLEM, 5000), aa(NSPEC * NDIM * NGLLEM, 6000);
    Vec g((std::size_t)NSLS * NDOF, 7000), dkq((std::size_t)NSLS * NDOF, 8000), skq(NDOF, 9000);
    View<const int,2> c(conn.data(), NSPEC, NGLLEM);
    View<const Real,1> vchi(chi.data.data(), NDOF), vdd(ddchi.data.data(), NDOF);
    View<const Real,3> vbu(bu.data.data(), NSPEC, NDIM, NGLLEM), vaa(aa.data.data(), NSPEC, NDIM, NGLLEM);

    std::vector<Real> rho_kl(NDOF, 0.), hess(NDOF, 0.), kn(NDOF, 0.), ka(NDOF, 0.), qk(NDOF, 0.);
    kernels::compute_rho_kl_ac(DT, vbu, vaa, v2(rho), View<Real,2>(rho_kl.data(), NSPEC, NGLLEM));
    kernels::compute_hess_kl_ac(DT, vbu, vaa, View<Real,2>(hess.data(), NSPEC, NGLLEM));
    kernels::compute_noatt_kl_ac(DT, vchi, vdd, c, v2(kappa), View<Real,2>(kn.data(), NSPEC, NGLLEM));

    std::vector<Real> ones(NDOF, 1.), zero3((std::size_t)NSLS * NDOF, 0.);
    kernels::compute_att_kl_ac(DT, NSLS, vchi, vdd, v3(g), c, v2(kappa),
        View<const Real,2>(ones.data(), NSPEC, NGLLEM), v2(skq),
        View<const Real,3>(zero3.data(), NSPEC, NSLS, NGLLEM), v3(dkq),
        View<Real,2>(ka.data(), NSPEC, NGLLEM), View<Real,2>(qk.data(), NSPEC, NGLLEM));

    for(int ispec = 0; ispec < NSPEC; ispec++) {
    for(int q = 0; q < NGLLEM; q++) {
        const int idx = ispec * NGLLEM + q;
        const int node = conn[idx];
        double dot = 0.;
        for(int d = 0; d < NDIM; d++) dot += (double)vbu(ispec,d,q) * vaa(ispec,d,q);
        EXPECT_NEAR(rho_kl[idx], -DT * rho.data[idx] * dot, 1e-4);
        EXPECT_NEAR(hess[idx], DT * dot, 1e-4);
        EXPECT_NEAR(kn[idx], -DT * chi.data[node] * ddchi.data[node] / kappa.data[idx], 1e-4);
        EXPECT_NEAR(ka[idx], kn[idx], 1e-5);

        double s = skq.data[idx] * ddchi.data[node];
        for(int p = 0; p < NSLS; p++) {
            s += (double)dkq.data[(ispec * NSLS + p) * NGLLEM + q] * g.data[(ispec * NSLS + p) * NGLLEM + q];
        }
        EXPECT_NEAR(qk[idx], -DT * chi.data[node] * s / kappa.data[idx], 1e-3);
    }}
}
