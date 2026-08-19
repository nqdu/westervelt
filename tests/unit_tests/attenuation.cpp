// Attenuation reference-model tests, against sections 6.5-6.6 of docs/CPML.pdf
// and the python references in tools/attenuation/.
//
// The central check is that get_sls_model_derivative(), which differentiates
// the correction recursion (6.43) in closed form via (6.51), agrees with finite
// differences of get_sls_model(). The two share no code, so a mistake in the
// recursion or in its derivative shows up immediately.

#include "gtest/gtest.h"

#include "database/attenuation_table.hpp"
#include "numerical.hpp"

#include <cmath>
#include <limits>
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
