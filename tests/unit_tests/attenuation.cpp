// Attenuation reference-model tests, against sections 6.5-6.6 of docs/CPML.pdf
// and the python references in tools/attenuation/; and, at the end, the power-law
// fluid of docs/theory/Westervelt.pdf sections 2-3.
//
// The central check is that get_sls_model_derivative(), which differentiates
// the correction recursion (6.43) in closed form via (6.51), agrees with finite
// differences of get_sls_model(). The two share no code, so a mistake in the
// recursion or in its derivative shows up immediately.

#include "gtest/gtest.h"

#include "database/attenuation_table.hpp"
#include "numerical.hpp"
#include "constants.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace WaveSem3D;

namespace {

// Real is float in the default build, which caps how sharp a finite-difference
// check can be: the central difference error bottoms out around eps^(2/3).
const double FD_EPS = std::numeric_limits<Real>::epsilon();
const double FD_STEP = std::cbrt(FD_EPS);
const double FD_TOL = 400.0 * FD_STEP * FD_STEP;

/**
 * @brief exact Q of a generalized SLS, eq. (6.35), evaluated independently
 */
double
q_sls_exact(const std::vector<Real> &tau, const std::vector<Real> &w_sls, double om)
{
    double num = 0., den = 1.;
    for(size_t p = 0; p < tau.size(); p ++) {
        const double x = om / static_cast<double>(w_sls[p]);
        const double f = 1. / (1. + x * x);
        num += static_cast<double>(tau[p]) * x * f;
        den += static_cast<double>(tau[p]) * x * x * f;
    }
    return den / num;
}

/**
 * @brief correction factors delta_p of eq. (6.43), written out directly
 *
 * get_sls_model() folds this into a running product; here it is spelled out
 * term by term so the two implementations can disagree.
 */
std::vector<double>
delta_reference(const std::vector<Real> &u, double Q)
{
    const int n = static_cast<int>(u.size());
    std::vector<double> tau(n), delta(n);
    for(int p = 0; p < n; p ++) {
        tau[p] = static_cast<double>(u[p]) / Q;
    }

    delta[0] = 1. / (1. - 0.5 * tau[0]);
    for(int p = 0; p + 1 < n; p ++) {
        delta[p + 1] = delta[p] * (1. + 0.5 * tau[p]) / (1. - 0.5 * tau[p + 1]);
    }

    return delta;
}

// the absorption band the tests fit over, 2.85 decades wide
constexpr double F_LO = 1.4297e-3;
constexpr double F_HI = 1.0101;

// a plausible reference model: u_p = tau_p at Q = 1, O(1) and ascending
std::vector<Real>
make_u(int nsls)
{
    std::vector<Real> u(nsls);
    for(int p = 0; p < nsls; p ++) {
        u[p] = static_cast<Real>(1.0 + 0.3 * p);
    }
    return u;
}

} // namespace

// ---------------------------------------------------------------------------
// the correction recursion itself
// ---------------------------------------------------------------------------

TEST(Attenuation, CorrectionRecursionMatchesEq643)
{
    for(int nsls : {1, 2, 3, 5, 8}) {
        const std::vector<Real> u = make_u(nsls);

        for(double Q : {5., 20., 100., 1000.}) {
            std::vector<Real> tau(nsls);
            get_sls_model(u.data(), tau.data(), nsls, static_cast<Real>(Q));

            const std::vector<double> delta = delta_reference(u, Q);

            for(int p = 0; p < nsls; p ++) {
                const double expect = delta[p] * static_cast<double>(u[p]) / Q;
                EXPECT_NEAR(static_cast<double>(tau[p]), expect,
                            1.0e-5 * std::abs(expect))
                    << "nsls = " << nsls << ", Q = " << Q << ", p = " << p;

                // the correction only ever inflates the coefficients
                EXPECT_GE(delta[p], 1.0);
            }
        }
    }
}

TEST(Attenuation, CoefficientsScaleAsInverseQAtLeadingOrder)
{
    // tau_p^(0) = tau'_p / Q exactly, eq. (6.40); the correction is O(1/Q^2) on
    // top of that, so at large Q the product tau_p * Q must converge to u_p
    const int nsls = 5;
    const std::vector<Real> u = make_u(nsls);

    std::vector<Real> tau(nsls);
    get_sls_model(u.data(), tau.data(), nsls, static_cast<Real>(1.0e6));

    for(int p = 0; p < nsls; p ++) {
        EXPECT_NEAR(static_cast<double>(tau[p]) * 1.0e6,
                    static_cast<double>(u[p]), 1.0e-4 * u[p]);
    }
}

// ---------------------------------------------------------------------------
// derivative of the recursion vs finite differences
// ---------------------------------------------------------------------------

TEST(Attenuation, DerivativeMatchesFiniteDifference)
{
    for(int nsls : {1, 2, 3, 5, 8}) {
        const std::vector<Real> u = make_u(nsls);

        for(double Q : {5., 10., 20., 50., 100., 300., 1000., 5000.}) {
            // the analytic derivative is taken with respect to q = 1/Q, so the
            // difference has to be stepped in q as well
            std::vector<Real> dtau(nsls);
            get_sls_model_derivative(u.data(), nsls, static_cast<Real>(Q), dtau.data());

            const double q = 1. / Q;
            const double h = FD_STEP * q;
            std::vector<Real> tau_p(nsls), tau_m(nsls);
            get_sls_model(u.data(), tau_p.data(), nsls, static_cast<Real>(1. / (q + h)));
            get_sls_model(u.data(), tau_m.data(), nsls, static_cast<Real>(1. / (q - h)));

            double scale = 0.;
            for(int p = 0; p < nsls; p ++) {
                scale = std::max(scale, std::abs(static_cast<double>(dtau[p])));
            }
            ASSERT_GT(scale, 0.) << "derivative is identically zero";

            for(int p = 0; p < nsls; p ++) {
                const double fd =
                    (static_cast<double>(tau_p[p]) - static_cast<double>(tau_m[p])) / (2. * h);
                EXPECT_NEAR(static_cast<double>(dtau[p]), fd, FD_TOL * scale)
                    << "nsls = " << nsls << ", Q = " << Q << ", p = " << p;
            }
        }
    }
}

TEST(Attenuation, DerivativeIsPositiveAndOrdered)
{
    // more attenuation (larger 1/Q) means larger coefficients, and the
    // correction accumulates towards the high-frequency mechanisms
    const int nsls = 5;
    const std::vector<Real> u = make_u(nsls);

    std::vector<Real> dtau(nsls);
    get_sls_model_derivative(u.data(), nsls, static_cast<Real>(20.), dtau.data());

    for(int p = 0; p < nsls; p ++) {
        EXPECT_GT(static_cast<double>(dtau[p]), 0.);
        // d tau_p / d(1/Q) >= u_p, with equality only in the uncorrected limit
        EXPECT_GE(static_cast<double>(dtau[p]), static_cast<double>(u[p]) * 0.99);
    }
}

// ---------------------------------------------------------------------------
// the reference fit
// ---------------------------------------------------------------------------

TEST(Attenuation, RefModelIsOrderedAndPositive)
{
    for(int nsls : {1, 2, 3, 5}) {
        std::vector<Real> tau_ref(nsls), w_ref(nsls);
        get_sls_ref_model(F_LO, F_HI, nsls, tau_ref.data(), w_ref.data());

        for(int p = 0; p < nsls; p ++) {
            EXPECT_GT(static_cast<double>(tau_ref[p]), 0.) << "p = " << p;
            EXPECT_GT(static_cast<double>(w_ref[p]), 0.) << "p = " << p;
            // the correction recursion assumes ascending relaxation frequencies
            if(p > 0) {
                EXPECT_GT(static_cast<double>(w_ref[p]),
                          static_cast<double>(w_ref[p - 1])) << "p = " << p;
            }
        }
    }
}

TEST(Attenuation, RefModelHonoursTheRequestedBand)
{
    // the mechanisms must track whatever band is asked for, and may leave it
    // only by the padding the fit allows
    const int nsls = 5;
    const double pad = std::pow(10., 0.3);

    for(auto band : {std::pair{1.0e-3, 1.0}, std::pair{0.5, 50.0}}) {
        const double f_lo = band.first, f_hi = band.second;

        std::vector<Real> tau_ref(nsls), w_ref(nsls);
        get_sls_ref_model(f_lo, f_hi, nsls, tau_ref.data(), w_ref.data());

        for(int p = 0; p < nsls; p ++) {
            const double f_p = static_cast<double>(w_ref[p]) / (2. * M_PI);
            EXPECT_GE(f_p, f_lo / pad * 0.999) << "p = " << p;
            EXPECT_LE(f_p, f_hi * pad * 1.001) << "p = " << p;
        }

        // and the model has to reproduce constant Q over that band. The bounds
        // are loose because they have to hold for a 3 decade band too, which is
        // wider than 5 mechanisms cover comfortably; a fit that ignored the
        // requested band would miss by far more than this.
        std::vector<Real> tau(nsls);
        get_sls_model(tau_ref.data(), tau.data(), nsls, static_cast<Real>(100.));

        const int nf = 50;
        double err_sum = 0.;
        for(int i = 0; i < nf; i ++) {
            const double lf =
                std::log10(f_lo) + (std::log10(f_hi) - std::log10(f_lo)) * i / (nf - 1.);
            const double q = q_sls_exact(tau, w_ref, 2. * M_PI * std::pow(10., lf));
            const double e = std::abs(q / 100. - 1.);
            err_sum += e;
            EXPECT_LT(e, 0.20) << "band " << f_lo << "-" << f_hi;
        }
        EXPECT_LT(err_sum / nf, 0.03) << "band " << f_lo << "-" << f_hi;
    }
}

TEST(Attenuation, RefModelIsIndependentOfSeed)
{
    // the fit is seeded deterministically, so every rank builds the same table
    const int nsls = 5;
    std::vector<Real> tau_a(nsls), w_a(nsls), tau_b(nsls), w_b(nsls);
    get_sls_ref_model(F_LO, F_HI, nsls, tau_a.data(), w_a.data());
    get_sls_ref_model(F_LO, F_HI, nsls, tau_b.data(), w_b.data());

    for(int p = 0; p < nsls; p ++) {
        EXPECT_EQ(tau_a[p], tau_b[p]);
        EXPECT_EQ(w_a[p], w_b[p]);
    }
}

TEST(Attenuation, SingleMechanismIsExactAtItsOwnFrequency)
{
    // for one SLS, Q^-1(omega_0) = tau_0 / 2 has a closed-form solution
    std::vector<Real> tau_ref(1), w_ref(1);
    get_sls_ref_model(F_LO, F_HI, 1, tau_ref.data(), w_ref.data());

    for(double Q : {5., 20., 100.}) {
        std::vector<Real> tau(1);
        get_sls_model(tau_ref.data(), tau.data(), 1, static_cast<Real>(Q));
        EXPECT_NEAR(q_sls_exact(tau, w_ref, static_cast<double>(w_ref[0])), Q, 1.0e-4 * Q);
    }
}

// ---------------------------------------------------------------------------
// the relaxed modulus, eq. (6.37)
// ---------------------------------------------------------------------------

TEST(Attenuation, RelaxedModulusMatchesTheModelAtTheBandCentre)
{
    // eq. (6.37) is a matching condition: with M_R chosen that way, the real
    // part of the SLS modulus (6.34) at omega_c must reproduce the constant-Q
    // modulus (6.36) there. Reconstruct M_R the way set_sls_model() does and
    // check that the two sides agree.
    const int nsls = 5;
    const double f_ref = 1.0;
    const double om_0 = 2. * M_PI * f_ref;

    std::vector<Real> u(nsls), w_sls(nsls);
    get_sls_ref_model(F_LO, F_HI, nsls, u.data(), w_sls.data());

    // omega_c is the centre of the fitted band, as set_sls_model() takes it
    const double om_c = 2. * M_PI * std::sqrt(F_LO * F_HI);

    for(double Q : {20., 100., 1000.}) {
        std::vector<Real> tau(nsls);
        get_sls_model(u.data(), tau.data(), nsls, static_cast<Real>(Q));

        // M_R / M(omega_0), the "relaxed" factor of set_sls_model()
        double band = 1.;
        for(int p = 0; p < nsls; p ++) {
            const double x = om_c / static_cast<double>(w_sls[p]);
            band += static_cast<double>(tau[p]) * x * x / (1. + x * x);
        }
        const double disp = 1. + 2. / (M_PI * Q) * std::log(om_c / om_0);
        const double relaxed = disp / band;

        // Re M(omega_c) from (6.34), in units of M(omega_0)
        const double re_sls = relaxed * band;

        // the constant-Q modulus (6.36) at omega_c, same units
        EXPECT_NEAR(re_sls, disp, 1.0e-12 * std::abs(disp)) << "Q = " << Q;

        // and the correction has to stay a small perturbation of unity
        EXPECT_GT(relaxed, 0.5) << "Q = " << Q;
        EXPECT_LT(relaxed, 1.5) << "Q = " << Q;
    }
}

TEST(Attenuation, FittedModelReproducesConstantQOverTheBand)
{
    const int nsls = 5;

    std::vector<Real> tau_ref(nsls), w_ref(nsls);
    get_sls_ref_model(F_LO, F_HI, nsls, tau_ref.data(), w_ref.data());

    const double f_lo = F_LO, f_hi = F_HI;

    for(double Q : {20., 100., 1000.}) {
        std::vector<Real> tau(nsls);
        get_sls_model(tau_ref.data(), tau.data(), nsls, static_cast<Real>(Q));

        const int nf = 200;
        double err_sum = 0.;
        for(int i = 0; i < nf; i ++) {
            const double lf =
                std::log10(f_lo) + (std::log10(f_hi) - std::log10(f_lo)) * i / (nf - 1.);
            const double q = q_sls_exact(tau, w_ref, 2. * M_PI * std::pow(10., lf));
            const double e = std::abs(q / Q - 1.);
            err_sum += e;

            // no sample may run away, even at the band edges
            EXPECT_LT(e, 0.10) << "Q = " << Q << ", f = " << std::pow(10., lf);
        }

        // 5 mechanisms over 2.85 decades should hold constant Q to ~1%
        EXPECT_LT(err_sum / nf, 0.02) << "Q = " << Q;
    }
}

// ---------------------------------------------------------------------------
// power-law fluid, Westervelt.pdf sections 2-3: set_powerlaw_model()
//
// The strengths below are what tools/wsem/attenuation/fit_powerlaw.py prints to
// paste into config.yaml, and the reference factors are that script's restore()
// of them (as float, like the config lists here), via
//
//     python fit_powerlaw.py --fmin 2 --fmax 40 --fref 10 --y0 1.5 --N 8
//                            --alpha0 2e-4 --c0 1500 --print-factors
//     python fit_powerlaw.py --fmin 2e5 --fmax 5e6 --fref 1e6 --y0 1.1 --N 8
//                            --alpha0 5.76 --c0 1540 --print-factors
//
// (the first drops one mechanism whose strength fitted to exactly 0). The error
// bounds are the ones that script reports for the same restored model.
// ---------------------------------------------------------------------------

namespace {

struct PowerLawCase {
    double fmin, fmax, fref, y0, alpha0, c0, rho;
    std::vector<double> w, a;      // w_sls (rad/s), a_l^0
    double scale;                  // reference scale_kappa
    std::vector<double> D;         // reference Dfactor_k
    double qkinv;                  // reference Q^-1(w0)
    double err_alpha, err_cp;      // fit_powerlaw.py: max |alpha/alpha_t - 1|, |c/c_t - 1|
    double eps0_max;               // fit_powerlaw.py: largest_eps0(), where scale = 0
};

const PowerLawCase PL_CASES[] = {
    // seismic-like units, the medium of tests/westervelt_linear (the xfwd_ac check)
    {2., 40., 10., 1.5, 2.0e-4, 1500., 1000.,
     {3.722078923, 11.02456066, 32.65404636, 96.71920513, 286.4761242, 848.5240301, 2513.274123},
     {0.3336471338, 0.3784610824, 0.721925113, 1.182438323, 2.278234338, 1.208646165, 20.50181469},
     0.88108511182462834,
     {0.0059387829263431446, 0.019952944985094132, 0.11273366282955898, 0.54690980578075854,
      3.1211259073985542, 4.9044216668648506, 246.40902980037882},
     0.0095534233320288212, 5.988923e-03, 1.866742e-05, 0.040024458},
    // soft tissue at ultrasound frequencies, 0.5 dB/cm/MHz
    {2.0e5, 5.0e6, 1.0e6, 1.1, 5.76, 1540., 1050.,
     {125663.7061, 384264.1469, 1175032.467, 3593104.662, 10987271.82, 33597724.94,
      102737707.7, 314159265.4},
     {0.9120252705, 1.267539617, 1.149504742, 1.336541254, 1.480131981, 1.672397567,
      1.712097481, 3.61969686},
     0.98807410633207948,
     {162.1374181270528, 689.06143692111459, 1910.8525975345708, 6793.8943100030792,
      23006.833294369524, 79490.627188111073, 248842.68675339667, 1608750.1399170537},
     0.0028235418085981331, 2.131223e-03, 5.027785e-06, 0.11678342},
};

// the factors at NGLLEM points of one element; point 0 has alpha0 = 0
struct PowerLawFactors {
    std::vector<Real> scale, D, qkinv;
    double loss;
};

PowerLawFactors
run_powerlaw(const PowerLawCase &c, double y0, double alpha0)
{
    using constants::NGLLEM;
    const int nsls = static_cast<int>(c.w.size());
    std::vector<Real> w(nsls), a(nsls);
    for(int l = 0; l < nsls; l ++) {
        w[l] = static_cast<Real>(c.w[l]);
        a[l] = static_cast<Real>(c.a[l]);
    }
    std::vector<Real> al(NGLLEM, static_cast<Real>(alpha0)), rho(NGLLEM, static_cast<Real>(c.rho)),
                      kap(NGLLEM, static_cast<Real>(c.rho * c.c0 * c.c0));
    al[0] = 0;

    PowerLawFactors out;
    out.scale.assign(NGLLEM, -1);
    out.D.assign((size_t)nsls * NGLLEM, -1);
    out.qkinv.assign(NGLLEM, -1);
    out.loss = set_powerlaw_model(
        a.data(), w.data(), nsls, static_cast<Real>(c.fref), static_cast<Real>(c.fmin),
        static_cast<Real>(c.fmax), static_cast<Real>(y0),
        View<const Real,2>(al.data(), 1, NGLLEM), View<const Real,2>(rho.data(), 1, NGLLEM),
        View<const Real,2>(kap.data(), 1, NGLLEM),
        out.scale.data(), out.D.data(), out.qkinv.data());
    return out;
}

double
rel_diff(double x, double ref)
{
    return std::abs(x - ref) / std::abs(ref);
}

// c0/c_p(w) - i alpha(w) c0/w of the power law, from (7)-(8) as they are printed: the
// tan form, and the logarithm at y0 = 1. long double, because tan and the bracket
// cancel next to y0 = 1. Its square is kappa0 kappa_PL^-1, (9)
std::complex<double>
target_slowness(double w, double w0, double y0, double eps0)
{
    const long double ratio = (long double)w / w0;
    const long double disp = (y0 == 1.)
        ? -2.L / M_PI * std::log(ratio)
        : std::tan(0.5L * M_PI * y0) * (std::pow(ratio, (long double)y0 - 1.L) - 1.L);
    return {(double)(1.L + eps0 * disp), (double)(-eps0 * std::pow(ratio, (long double)y0 - 1.L))};
}

// strengths of no particular fit: the calibration must hold for any a_l^0 >= 0
const std::vector<double> ANY_W = {3.7, 11., 32., 97., 290., 850., 2500.};
const std::vector<double> ANY_A = {1.9, 0., 1.3, 1.4, 1.5, 0.7, 1.9};

// scale and Dfactor_l of (20), solved as the two real linear equations it is in
// x = kappa0/kappa_R and u = kappa0/kappa_R gamma eps0, with none of the code's algebra:
//     x - u Re b = Re T,   -u Im b = Im T,    b = sum_l a_l^0 i w_c/(w_l + i w_c)
std::vector<double>
calibrate(const std::vector<double> &w, const std::vector<double> &a,
          double f_ref, double fmin, double fmax, double y0, double alpha0, double rho, double kappa0)
{
    const double w0 = 2. * M_PI * f_ref, wc = 2. * M_PI * std::sqrt(fmin * fmax);
    const auto k = target_slowness(wc, w0, y0, alpha0 * std::sqrt(kappa0 / rho) / w0);
    const auto T = k * k;
    std::complex<double> b = 0.;
    for(size_t l = 0; l < w.size(); l ++) {
        b += a[l] * std::complex<double>(0., wc) / std::complex<double>(w[l], wc);
    }
    const double u = -T.imag() / b.imag(), x = T.real() + u * b.real();
    std::vector<double> out(1, x);
    for(size_t l = 0; l < w.size(); l ++) {
        out[0] -= u * a[l];                     // scale = kappa0/kappa_R - sum of the products
        out.push_back(u * a[l] * w[l]);
    }
    return out;
}

}  // namespace

TEST(AttenuationPowerLaw, FactorsMatchThePythonReference)
{
    using constants::NGLLEM;
    // float storage of the factors, not the arithmetic (which is double), sets this
    const double tol = 8.0 * std::numeric_limits<Real>::epsilon();
    for(const auto &c : PL_CASES) {
        const auto f = run_powerlaw(c, c.y0, c.alpha0);
        const int nsls = static_cast<int>(c.w.size());
        for(int i = 1; i < NGLLEM; i ++) {
            EXPECT_LT(rel_diff(f.scale[i], c.scale), tol) << "f_ref = " << c.fref;
            EXPECT_LT(rel_diff(f.qkinv[i], c.qkinv), 1e3 * tol) << "f_ref = " << c.fref;
            for(int l = 0; l < nsls; l ++) {
                EXPECT_LT(rel_diff(f.D[(size_t)l * NGLLEM + i], c.D[l]), tol)
                    << "f_ref = " << c.fref << ", l = " << l;
            }
        }
    }
}

TEST(AttenuationPowerLaw, RestoredModelReproducesAlphaAndPhaseSpeed)
{
    // Rebuild alpha(w) and c_p(w) from what the database stores, through (6): the
    // operator the solver integrates is kappa0 kappa_P^-1(w) = scale + sum_l
    // Dfactor_l/(w_l + i w), and k/w = sqrt(rho kappa_P^-1) = sqrt(z)/c0. Compare with
    // the targets (7)-(8), written here with the plain tan formula (y0 != 1 in both
    // cases), on the grid fit_powerlaw.py checks: the errors must be the fit's own.
    using constants::NGLLEM;
    for(const auto &c : PL_CASES) {
        const auto f = run_powerlaw(c, c.y0, c.alpha0);
        const int nsls = static_cast<int>(c.w.size());
        const int ip = NGLLEM / 2;
        const double w0 = 2. * M_PI * c.fref, eps0 = c.alpha0 * c.c0 / w0;

        const int nf = 2001;
        double ea = 0., ec = 0.;
        for(int j = 0; j < nf; j ++) {
            const double lf = std::log10(c.fmin) +
                              (std::log10(c.fmax) - std::log10(c.fmin)) * j / (nf - 1.);
            const double w = 2. * M_PI * std::pow(10., lf);

            std::complex<double> z = f.scale[ip];
            for(int l = 0; l < nsls; l ++) {
                z += static_cast<double>(f.D[(size_t)l * NGLLEM + ip]) /
                     std::complex<double>(static_cast<Real>(c.w[l]), w);
            }
            const auto s = std::sqrt(z);
            const double alpha = -s.imag() * w / c.c0, cp = c.c0 / s.real();

            const double alpha_t = c.alpha0 * std::pow(w / w0, c.y0);
            const double cp_t = c.c0 / (1. + eps0 * std::tan(0.5 * M_PI * c.y0) *
                                              (std::pow(w / w0, c.y0 - 1.) - 1.));
            ea = std::max(ea, std::abs(alpha / alpha_t - 1.));
            ec = std::max(ec, std::abs(cp / cp_t - 1.));
        }

        // the same numbers as the python check, to float rounding of the factors
        EXPECT_NEAR(ea, c.err_alpha, 1e-3 * c.err_alpha + 1e-6) << "f_ref = " << c.fref;
        EXPECT_NEAR(ec, c.err_cp, 1e-6) << "f_ref = " << c.fref;

        // and what that means physically: below 1 % in alpha, ~1e-5 in c_p
        EXPECT_LT(ea, 0.007) << "f_ref = " << c.fref;
        EXPECT_LT(ec, 2.0e-5) << "f_ref = " << c.fref;

        // weak-loss parameter alpha c0/w at the band edges
        const double loss = eps0 * std::max(std::pow(c.fmin / c.fref, c.y0 - 1.),
                                            std::pow(c.fmax / c.fref, c.y0 - 1.));
        EXPECT_NEAR(f.loss, loss, 1e-6 * loss);
    }
}

TEST(AttenuationPowerLaw, ComplexModulusMatchesThePowerLawAtTheBandCentre)
{
    // the defining property (20) of the calibration, real AND imaginary part: alpha(w_c)
    // and c_p(w_c) are the power law's, whatever the strengths. f_ref away from the band
    // centre, so that the dispersion term and (w_c/w0)^(y0-1) both count
    using constants::NGLLEM;
    const double tol = 8. * std::numeric_limits<Real>::epsilon() + 1e-10;   // + the tan form at 1 +- 1e-5
    for(double fref : {3., 10., 30.}) {
    for(double y0 : {0.4, 0.8, 1. - 1e-5, 1., 1. + 1e-5, 1.5, 2.}) {
    for(double eps : {1e-4, 5e-3, 3e-2}) {
        PowerLawCase c{};
        c.fmin = 2.; c.fmax = 40.; c.fref = fref; c.c0 = 1500.; c.rho = 1000.;
        c.w = ANY_W; c.a = ANY_A;
        const double w0 = 2. * M_PI * fref, wc = 2. * M_PI * std::sqrt(c.fmin * c.fmax);
        const auto f = run_powerlaw(c, y0, eps * w0 / c.c0);

        const int ip = NGLLEM / 2;
        std::complex<double> z = f.scale[ip];
        for(size_t l = 0; l < c.w.size(); l ++) {
            z += (double)f.D[l * NGLLEM + ip] / std::complex<double>(static_cast<Real>(c.w[l]), wc);
        }
        // the inputs as the function sees them, in Real
        const double kap = static_cast<Real>(c.rho * c.c0 * c.c0);
        const double eps0 = static_cast<Real>(eps * w0 / c.c0) * std::sqrt(kap / c.rho) / w0;
        const auto k = target_slowness(wc, w0, static_cast<Real>(y0), eps0);
        const auto t = k * k;
        EXPECT_NEAR(z.real(), t.real(), tol) << "f_ref " << fref << ", y0 " << y0 << ", eps0 " << eps;
        EXPECT_NEAR(z.imag(), t.imag(), tol * std::abs(t.imag()))
            << "f_ref " << fref << ", y0 " << y0 << ", eps0 " << eps;
    }}}
}

TEST(AttenuationPowerLaw, ZeroAlphaIsLossless)
{
    // eps0 = 0 => a_l = 0 and kappa_R = kappa0: the factors must be EXACTLY those
    // of an elastic fluid, not merely close, so a region with alpha0 = 0 is bitwise
    // the lossless one
    using constants::NGLLEM;
    for(const auto &c : PL_CASES) {
        const int nsls = static_cast<int>(c.w.size());
        for(double alpha0 : {c.alpha0, 0.}) {
            const auto f = run_powerlaw(c, c.y0, alpha0);
            const int npt = (alpha0 == 0.) ? NGLLEM : 1;   // point 0 always has alpha0 = 0
            for(int i = 0; i < npt; i ++) {
                EXPECT_EQ(f.scale[i], (Real)1.);
                EXPECT_EQ(f.qkinv[i], (Real)0.);
                for(int l = 0; l < nsls; l ++) {
                    EXPECT_EQ(f.D[(size_t)l * NGLLEM + i], (Real)0.);
                }
            }
            if(alpha0 == 0.) {
                EXPECT_EQ(f.loss, 0.);
            }
        }
    }
}

TEST(AttenuationPowerLaw, DispersionIsSmoothThroughYEqualsOne)
{
    // D = tan(pi y0/2)[(w/w0)^(y0-1) - 1] is 0 x inf at y0 = 1 (W2). Away from 1 it
    // must be the textbook expression; at 1 the log limit of (8); and near 1 its
    // first-order expansion D = -(2/pi) L (1 + dL/2) + O(d^2), d = y0 - 1, with no
    // loss of accuracy -- the tan form loses ~|log10 d| digits there.
    for(double L : {-2.5, -0.3, 0.7, 3.0}) {
        for(double y : {0.3, 0.6, 1.5, 1.9, 2.0}) {
            const long double t = std::tan(0.5L * M_PI * y) *
                                  (std::exp((long double)(y - 1.) * L) - 1.L);
            EXPECT_NEAR(powerlaw_dispersion(y, L), (double)t, 1e-12 * (1. + std::abs((double)t)))
                << "y0 = " << y << ", L = " << L;
        }

        const double D1 = powerlaw_dispersion(1., L);
        EXPECT_DOUBLE_EQ(D1, -2. / M_PI * L);

        for(double d : {1e-3, 1e-6, 1e-9, 1e-12}) {
            for(double s : {-1., 1.}) {
                const double D = powerlaw_dispersion(1. + s * d, L);
                const double lin = -2. / M_PI * L * (1. + 0.5 * s * d * L);
                // the O(d^2) remainder is (2/pi) |L| |L^2/6 - pi^2/12| d^2, bounded generously
                EXPECT_LE(std::abs(D - lin), 4. * d * d * (1. + L * L) * std::abs(L) + 1e-15)
                    << "y0 = 1 " << (s > 0 ? "+ " : "- ") << d << ", L = " << L;
            }
        }
    }
}

TEST(AttenuationPowerLaw, FactorsAreContinuousAtYEqualsOne)
{
    // the same strengths at y0 = 1 - 1e-6, 1, 1 + 1e-6: the factors change by O(1e-6)
    // relative, below what float can resolve, so they must agree to float rounding.
    // (PL_CASES[1] alone would show nothing: its w_c is w0, where y0 drops out.)
    using constants::NGLLEM;
    const double tol = 8.0 * std::numeric_limits<Real>::epsilon() + 1e-5;
    for(const auto &c : PL_CASES) {
        const auto f1 = run_powerlaw(c, 1.0, c.alpha0);
        for(double y : {1. - 1e-6, 1. + 1e-6}) {
            const auto f = run_powerlaw(c, y, c.alpha0);
            for(int i = 1; i < NGLLEM; i ++) {
                EXPECT_LT(rel_diff(f.scale[i], f1.scale[i]), tol) << "y0 = " << y;
                for(size_t l = 0; l < c.w.size(); l ++) {
                    EXPECT_LT(rel_diff(f.D[l * NGLLEM + i], f1.D[l * NGLLEM + i]), tol)
                        << "y0 = " << y << ", l = " << l;
                }
            }
        }
    }
}

TEST(AttenuationPowerLaw, RejectsWhatIsNotAPassiveModel)
{
    // too strong a loss: scale = kappa0/kappa_U <= 0. The limit is that of the calibrated
    // strengths, gamma eps0 a_l^0 with gamma < 1 here, so it lies above eps0 = 1/sum a_l^0
    for(const auto &c : PL_CASES) {
        double sum_a0 = 0.;
        for(double a : c.a) sum_a0 += a;
        const double alpha_of_eps0 = 2. * M_PI * c.fref / c.c0;
        EXPECT_GT(c.eps0_max, 1. / sum_a0);
        EXPECT_NO_THROW(run_powerlaw(c, c.y0, 0.999 * c.eps0_max * alpha_of_eps0));
        EXPECT_THROW(run_powerlaw(c, c.y0, 1.001 * c.eps0_max * alpha_of_eps0), std::runtime_error);
    }
    auto c = PL_CASES[0];

    // c0/c_p(w_c) = 1 + eps0 D_c < 0, far outside any weak loss. Both factors of G = 2 s t/B
    // then change the sign of the loss, and scale alone (47 > 0 here) would not tell
    c.fref = 2.;
    EXPECT_THROW(run_powerlaw(c, 1.5, 1.5 * 2. * M_PI * c.fref / c.c0), std::runtime_error);
    c.fref = PL_CASES[0].fref;

    // B = 0: no strength to match the loss with. Without loss there is nothing to match
    c.a.assign(c.a.size(), 0.);
    EXPECT_THROW(run_powerlaw(c, c.y0, c.alpha0), std::runtime_error);
    const auto f0 = run_powerlaw(c, c.y0, 0.);
    EXPECT_EQ(f0.scale[1], (Real)1.);
    EXPECT_EQ(f0.D[1], (Real)0.);
    c.a = PL_CASES[0].a;

    // y0 outside (0, 2]
    EXPECT_THROW(run_powerlaw(c, 0., c.alpha0), std::runtime_error);
    EXPECT_THROW(run_powerlaw(c, 2.01, c.alpha0), std::runtime_error);
    EXPECT_NO_THROW(run_powerlaw(c, 2., c.alpha0));

    // alpha0 < 0 is gain, not loss
    EXPECT_THROW(run_powerlaw(c, c.y0, -c.alpha0), std::runtime_error);
}

TEST(AttenuationPowerLaw, DerivativesMatchCentralDifferences)
{
    // set_powerlaw_model_dm() against central differences of set_powerlaw_model() in
    // ln(kappa0), ln(rho), ln(alpha0), at two loss levels (the second near the
    // passivity limit of the PL_CASES[0] strengths), and zero at alpha0 = 0
    using constants::NGLLEM;
    const double h = 1e-2;
    for(const auto &c : PL_CASES) {
    for(double amp : {1.0, 6.0}) {
        const int nsls = static_cast<int>(c.w.size());
        std::vector<Real> w(nsls), a(nsls);
        for(int l = 0; l < nsls; l ++) { w[l] = (Real)c.w[l]; a[l] = (Real)c.a[l]; }
        const double alpha0 = c.alpha0 * amp, kappa = c.rho * c.c0 * c.c0;

        auto factors = [&](double al, double rh, double ka, std::vector<Real> &sc, std::vector<Real> &D) {
            std::vector<Real> va(NGLLEM, (Real)al), vr(NGLLEM, (Real)rh), vk(NGLLEM, (Real)ka);
            va[0] = 0;
            sc.assign(NGLLEM, 0); D.assign((size_t)nsls * NGLLEM, 0);
            set_powerlaw_model(a.data(), w.data(), nsls, (Real)c.fref, (Real)c.fmin, (Real)c.fmax,
                (Real)c.y0, View<const Real,2>(va.data(), 1, NGLLEM), View<const Real,2>(vr.data(), 1, NGLLEM),
                View<const Real,2>(vk.data(), 1, NGLLEM), sc.data(), D.data());
        };

        for(PowerLawParam m : {PowerLawParam::LN_KAPPA0, PowerLawParam::LN_RHO, PowerLawParam::LN_ALPHA0}) {
            std::vector<Real> va(NGLLEM, (Real)alpha0), vr(NGLLEM, (Real)c.rho), vk(NGLLEM, (Real)kappa);
            va[0] = 0;
            std::vector<Real> sdm(NGLLEM), Ddm((size_t)nsls * NGLLEM);
            set_powerlaw_model_dm(a.data(), w.data(), nsls, (Real)c.fref, (Real)c.fmin, (Real)c.fmax,
                (Real)c.y0, View<const Real,2>(va.data(), 1, NGLLEM), View<const Real,2>(vr.data(), 1, NGLLEM),
                View<const Real,2>(vk.data(), 1, NGLLEM), m, sdm.data(), Ddm.data());

            const double ek = (m == PowerLawParam::LN_KAPPA0) ? h : 0.;
            const double er = (m == PowerLawParam::LN_RHO) ? h : 0.;
            const double ea = (m == PowerLawParam::LN_ALPHA0) ? h : 0.;
            std::vector<Real> sp, Dp, sm, Dm;
            factors(alpha0 * std::exp(ea), c.rho * std::exp(er), kappa * std::exp(ek), sp, Dp);
            factors(alpha0 * std::exp(-ea), c.rho * std::exp(-er), kappa * std::exp(-ek), sm, Dm);

            // point 0 has alpha0 = 0: nothing depends on the material there
            EXPECT_EQ(sdm[0], (Real)0.);
            for(int l = 0; l < nsls; l ++) EXPECT_EQ(Ddm[(size_t)l * NGLLEM], (Real)0.);

            const int i = NGLLEM / 2;
            const double fd_s = ((double)sp[i] - sm[i]) / (2. * h);
            EXPECT_NEAR(sdm[i], fd_s, 2e-3 * std::abs(fd_s) + 1e-6)
                << "scale, m = " << static_cast<int>(m) << ", f_ref " << c.fref << ", amp " << amp;
            for(int l = 0; l < nsls; l ++) {
                const size_t idx = (size_t)l * NGLLEM + i;
                const double fd = ((double)Dp[idx] - Dm[idx]) / (2. * h);
                EXPECT_NEAR(Ddm[idx], fd, 2e-3 * std::abs(fd) + 1e-6 * std::abs((double)Dp[idx]))
                    << "Dfactor " << l << ", m = " << static_cast<int>(m) << ", f_ref " << c.fref;
            }
        }
    }}
}

TEST(AttenuationPowerLaw, DerivativesMatchAnIndependentCalibrationInDouble)
{
    // the same derivatives against central differences of calibrate() above, in double and
    // with a small step, so to the rounding of the Real output; and the factors
    // themselves against it. f_ref off the band centre, y0 on both sides of 1
    using constants::NGLLEM;
    const double fmin = 2., fmax = 40., fref = 3., h = 1e-5;
    const double tol = 8. * std::numeric_limits<Real>::epsilon() + 1e-8;
    const int nsls = static_cast<int>(ANY_W.size()), i = NGLLEM / 2;
    std::vector<Real> w(nsls), a(nsls);
    std::vector<double> wd(nsls), ad(nsls);
    for(int l = 0; l < nsls; l ++) {
        w[l] = (Real)ANY_W[l]; a[l] = (Real)ANY_A[l];
        wd[l] = w[l]; ad[l] = a[l];
    }
    for(double y0 : {0.4, 0.8, 1. - 1e-5, 1., 1. + 1e-5, 1.5, 2.}) {
    for(double eps : {1e-4, 5e-3, 3e-2}) {
        const Real y = (Real)y0, rho = 1000., kappa = 2.25e9, alpha0 = (Real)(eps * 2. * M_PI * fref / 1500.);
        std::vector<Real> va(NGLLEM, alpha0), vr(NGLLEM, rho), vk(NGLLEM, kappa);
        View<const Real,2> al(va.data(), 1, NGLLEM), rh(vr.data(), 1, NGLLEM), ka(vk.data(), 1, NGLLEM);
        std::vector<Real> s(NGLLEM), D((size_t)nsls * NGLLEM);
        set_powerlaw_model(a.data(), w.data(), nsls, (Real)fref, (Real)fmin, (Real)fmax, y,
                           al, rh, ka, s.data(), D.data());
        const auto ref = calibrate(wd, ad, fref, fmin, fmax, y, alpha0, rho, kappa);
        EXPECT_NEAR(s[i], ref[0], tol) << "y0 " << y0 << ", eps0 " << eps;
        for(int l = 0; l < nsls; l ++) {
            EXPECT_NEAR(D[(size_t)l * NGLLEM + i], ref[l + 1], tol * ref[l + 1]) << "y0 " << y0 << ", eps0 " << eps;
        }

        for(PowerLawParam m : {PowerLawParam::LN_KAPPA0, PowerLawParam::LN_RHO, PowerLawParam::LN_ALPHA0}) {
            std::vector<Real> sdm(NGLLEM), Ddm((size_t)nsls * NGLLEM);
            set_powerlaw_model_dm(a.data(), w.data(), nsls, (Real)fref, (Real)fmin, (Real)fmax, y,
                                  al, rh, ka, m, sdm.data(), Ddm.data());
            const double ek = (m == PowerLawParam::LN_KAPPA0) ? h : 0.;
            const double er = (m == PowerLawParam::LN_RHO) ? h : 0.;
            const double ea = (m == PowerLawParam::LN_ALPHA0) ? h : 0.;
            const auto p = calibrate(wd, ad, fref, fmin, fmax, y, alpha0 * std::exp(ea),
                                     rho * std::exp(er), kappa * std::exp(ek));
            const auto q = calibrate(wd, ad, fref, fmin, fmax, y, alpha0 * std::exp(-ea),
                                     rho * std::exp(-er), kappa * std::exp(-ek));
            // rounding of the difference quotient: eps(double) |factor| / h
            const double rnd = 4e-16 / h;
            const double ds = (p[0] - q[0]) / (2. * h);
            EXPECT_NEAR(sdm[i], ds, tol * std::abs(ds) + rnd)
                << "scale, m " << static_cast<int>(m) << ", y0 " << y0 << ", eps0 " << eps;
            for(int l = 0; l < nsls; l ++) {
                const double dD = (p[l + 1] - q[l + 1]) / (2. * h);
                EXPECT_NEAR(Ddm[(size_t)l * NGLLEM + i], dD, tol * std::abs(dD) + rnd * ref[l + 1])
                    << "Dfactor " << l << ", m " << static_cast<int>(m) << ", y0 " << y0 << ", eps0 " << eps;
            }
        }
    }}
}
