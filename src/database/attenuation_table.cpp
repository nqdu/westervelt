#include "database/attenuation_table.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace WaveSem3D {

namespace {

/**
 * @brief Q(omega) of a generalized standard linear solid, eq. (6.35) of docs/CPML.pdf
 *
 *                1 + sum_p tau_p x_p^2 / (1 + x_p^2)
 *     Q(omega) = -----------------------------------,     x_p = omega / omega_p
 *                  sum_p tau_p x_p   / (1 + x_p^2)
 *
 * @param exact if false the denominator of Q^-1 is replaced by unity, i.e. the
 *              linearized 'tau-method' of eq. (6.39). The reference fit is
 *              performed on the linearized relation, which is what makes tau_p
 *              strictly proportional to Q^-1 and hence Q-independent up to the
 *              rescaling (6.40).
 */
double
compute_q_sls_model(
    int nsls,
    const double *y_sls,
    const double *w_sls,
    double om,
    bool exact = false)
{
    double num = 0., den = 1.;
    for(int p = 0; p < nsls; p ++) {
        const double x = om / w_sls[p];
        const double f = 1. / (1. + x * x);
        num += y_sls[p] * x * f;
        if(exact) {
            den += y_sls[p] * x * x * f;
        }
    }

    // a non-positive numerator means the coefficients are unphysical
    if(!(num > 0.)) {
        return std::numeric_limits<double>::infinity();
    }

    return den / num;
}

/**
 * @brief target quality factor, Q(omega) = Q0 * (omega / omega_ref)^alpha
 */
void
compute_q_ref_model(
    double Q0,
    const double *om,
    size_t nf,
    double *q,
    double alpha = 0.,
    double om_ref = 1.)
{
    for(size_t i = 0; i < nf; i ++) {
        q[i] = Q0 * std::pow(om[i] / om_ref, alpha);
    }
}

/**
 * @brief the linearized fit (6.39) posed as a bound-constrained optimization
 *
 * The unknowns are packed as x = [z_0 .. z_{N-1}, u_0 .. u_{N-1}] with
 *
 *   - z_p in [0, 1]: the relaxation frequencies are recovered by *sorting* the
 *     z_p and adding p * min_sep decades. Sorting removes the N! permutation
 *     degeneracy (and guarantees the increasing-omega_p ordering that the
 *     correction recursion assumes), while min_sep keeps the mechanisms from
 *     collapsing onto one frequency -- (6.38) only holds for well separated
 *     omega_p.
 *   - u_p in [0, TAU_MAX]: the anelastic coefficients at Q = 1. Because the
 *     linearized misfit is invariant under tau_p -> tau_p / Q, these are the
 *     Q-independent tau'_p of (6.40) and are fitted once for the whole model.
 */
struct AttenOpt {
    int nsls = 0;
    double log_f_lo = 0.;   // lower edge of the omega_p search range, log10(f/Hz)
    double free = 0.;       // decades left to the free part of the spacing
    double min_sep = 0.;    // minimum separation of the omega_p, decades

    std::vector<double> omega;   // frequencies sampled by the misfit
    std::vector<double> weights; // normalized w(omega) = omega, eq. (6.35) fit
    std::vector<double> q_ref;   // target Q at those frequencies

    static constexpr int MAX_NSLS = 16;
    static constexpr double TAU_MAX = 10.;
    static constexpr double PAD_DECADES = 0.3;
    static constexpr double BAD_MISFIT = 1.0e6;

    /**
     * @brief map the reduced parameters onto (tau_p, omega_p), sorted by omega_p
     */
    void unpack(const double *x, double *y_sls, double *w_sls) const {
        std::copy(x, x + nsls, w_sls);
        std::sort(w_sls, w_sls + nsls);
        for(int p = 0; p < nsls; p ++) {
            const double lf = log_f_lo + w_sls[p] * free + p * min_sep;
            w_sls[p] = std::pow(10., lf) * 2. * M_PI;
            y_sls[p] = x[nsls + p];
        }
    }

    /**
     * @brief frequency weighted log-l2 misfit of the linearized model
     */
    double operator()(const std::vector<double> &x) const {
        double y_sls[MAX_NSLS], w_sls[MAX_NSLS];
        unpack(x.data(), y_sls, w_sls);

        double s = 0.;
        for(size_t i = 0; i < omega.size(); i ++) {
            const double q = compute_q_sls_model(
                nsls, y_sls, w_sls, omega[i], false
            );
            if(!std::isfinite(q) || q <= 0.) {
                return BAD_MISFIT;
            }
            const double r = std::log(q / q_ref[i]);
            s += r * r * weights[i];
        }

        return s;
    }

    AttenOpt(const std::vector<double> &w, double Q0_in, double alpha = 0.) {
        omega = w;
        weights = w;

        double sumw = 0.0;
        for(double wi : weights) {
            sumw += wi;
        }
        if(sumw > 0.0) {
            for(double &wi : weights) {
                wi /= sumw;
            }
        }

        q_ref.resize(w.size());
        compute_q_ref_model(Q0_in, w.data(), w.size(), q_ref.data(), alpha);
    }
};

/**
 * @brief simulated annealing inside the box [lower_bound, upper_bound]
 *
 * Perturbations are scaled to the width of each box side: the two groups of
 * unknowns differ by orders of magnitude, so a single absolute step size would
 * freeze one of them and randomize the other.
 */
void
simulated_annealing(
    const AttenOpt &opt,
    std::vector<double> &x,
    const std::vector<double> &lower_bound,
    const std::vector<double> &upper_bound,
    unsigned seed,
    int max_steps)
{
    std::mt19937 gen(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> prob(0.0, 1.0);

    const int n = static_cast<int>(x.size());

    std::vector<double> scale(n);
    for(int i = 0; i < n; i ++) {
        scale[i] = 0.15 * (upper_bound[i] - lower_bound[i]);
    }

    double fx = opt(x);
    std::vector<double> best_x = x;
    double best_fx = fx;

    // the acceptance ratio is only meaningful relative to the misfit itself,
    // so the initial temperature is tied to it rather than being an absolute
    const double T0 = std::max(fx, 1.0e-8);
    const double T1 = 1.0e-6 * T0;
    const double cool = std::pow(T1 / T0, 1.0 / max_steps);

    std::vector<double> new_x(n);
    double T = T0;

    for(int step = 0; step < max_steps; ++step, T *= cool) {
        new_x = x;

        // shrink the proposal along with the temperature
        const double amp = std::sqrt(T / T0);
        for(int i = 0; i < n; ++i) {
            new_x[i] += amp * scale[i] * gauss(gen);
            new_x[i] = std::max(lower_bound[i], std::min(new_x[i], upper_bound[i]));
        }

        const double new_fx = opt(new_x);
        const double delta = new_fx - fx;

        if(delta < 0.0 || prob(gen) < std::exp(-delta / T)) {
            x = new_x;
            fx = new_fx;
            if(fx < best_fx) {
                best_x = x;
                best_fx = fx;
            }
        }
    }

    x = best_x;
}

/**
 * @brief deterministic coordinate pattern search, run from the annealed model
 *
 * Annealing locates the basin; this polishes it to the local minimum, so that
 * the coefficients do not depend noticeably on the random seed.
 *
 * @return the misfit at the returned model
 */
double
pattern_search(
    const AttenOpt &opt,
    std::vector<double> &x,
    const std::vector<double> &lower_bound,
    const std::vector<double> &upper_bound)
{
    const int n = static_cast<int>(x.size());
    const int max_sweeps = 500;

    std::vector<double> step(n);
    for(int i = 0; i < n; i ++) {
        step[i] = 0.05 * (upper_bound[i] - lower_bound[i]);
    }

    double fx = opt(x);

    for(int sweep = 0; sweep < max_sweeps; ++sweep) {
        bool improved = false;

        for(int i = 0; i < n; ++i) {
            for(const double s : {1.0, -1.0}) {
                const double xi = x[i];
                const double trial = std::max(
                    lower_bound[i], std::min(xi + s * step[i], upper_bound[i])
                );
                if(trial == xi) continue;

                x[i] = trial;
                const double f = opt(x);
                if(f < fx) {
                    fx = f;
                    improved = true;
                    break;
                }
                x[i] = xi;
            }
        }

        if(improved) continue;

        double smax = 0.;
        for(int i = 0; i < n; ++i) {
            step[i] *= 0.5;
            smax = std::max(smax, step[i] / (upper_bound[i] - lower_bound[i]));
        }
        if(smax < 1.0e-10) break;
    }

    return fx;
}

// floor on 1 - tau_p / 2: the correction (6.43) is derived for tau_p << 1 and
// only degenerates for a physically meaningless Q of order unity
constexpr double DELTA_DEN_FLOOR = 1.0e-3;

} // namespace

/**
 * @brief fit the Q-independent reference SLS model tau'_p, omega_p over a band
 *
 * Solves the linearized problem (6.39) of docs/CPML.pdf at Q = 1, so that the
 * coefficients at any grid point follow from the rescaling (6.40) plus the
 * closed-form correction (6.43) applied by get_sls_model().
 *
 * @param fmin lower edge of the absorption band, in Hz
 * @param fmax upper edge of the absorption band, in Hz
 * @param nsls number of standard linear solids
 * @param tau_ref (out) anelastic coefficients at Q = 1, shape (nsls)
 * @param w_ref (out) relaxation frequencies in rad/s, ascending, shape (nsls)
 */
void
get_sls_ref_model(double fmin, double fmax, int nsls, Real *tau_ref, Real *w_ref)
{
    assert(nsls > 0 && nsls <= AttenOpt::MAX_NSLS);
    assert(fmin > 0. && fmax >= fmin);

    // a single mechanism has an exact solution at the centre of the band:
    // Q^-1(omega_c) = tau_0 / 2
    if(nsls < 2) {
        tau_ref[0] = static_cast<Real>(2.);
        w_ref[0] = static_cast<Real>(2. * M_PI * std::sqrt(fmin * fmax));
        return;
    }

    const double exp0 = std::log10(fmin);
    const double exp1 = std::log10(fmax);

    const int nfsamp = 100;
    std::vector<double> om(nfsamp);
    for(int i = 0; i < nfsamp; i ++) {
        const double w = exp0 + (exp1 - exp0) / (nfsamp - 1) * i;
        om[i] = std::pow(10.0, w) * 2.0 * M_PI;
    }

    AttenOpt opt(om, 1.0, 0.0);
    opt.nsls = nsls;

    // the omega_p may leave the band by PAD_DECADES; requiring half of the even
    // log spacing as a minimum separation leaves exactly half the span free
    opt.log_f_lo = exp0 - AttenOpt::PAD_DECADES;
    const double span = (exp1 - exp0) + 2.0 * AttenOpt::PAD_DECADES;
    opt.min_sep = 0.5 * span / (nsls - 1);
    opt.free = span - (nsls - 1) * opt.min_sep;

    // start from evenly log-spaced relaxation frequencies
    std::vector<double> x0(nsls * 2), lower_bound(nsls * 2), upper_bound(nsls * 2);
    for(int p = 0; p < nsls; p ++) {
        x0[p] = static_cast<double>(p) / (nsls - 1);
        lower_bound[p] = 0.0;
        upper_bound[p] = 1.0;

        x0[nsls + p] = 1.0;
        lower_bound[nsls + p] = 0.0;
        upper_bound[nsls + p] = AttenOpt::TAU_MAX;
    }

    // multi-start: the misfit has several local minima and annealing alone gets
    // stuck in the poorer ones. Restarts are cheap here (2 * nsls unknowns), and
    // the seeds are fixed so that the table is reproducible across runs/ranks.
    const int nrestart = 8;
    const int nanneal = 10000;

    std::vector<double> x = x0;
    double best_fx = pattern_search(opt, x, lower_bound, upper_bound);

    for(int r = 0; r < nrestart; r ++) {
        std::vector<double> xr = x0;
        simulated_annealing(opt, xr, lower_bound, upper_bound, 11 + 977 * r, nanneal);
        const double fr = pattern_search(opt, xr, lower_bound, upper_bound);
        if(fr < best_fx) {
            best_fx = fr;
            x = xr;
        }
    }

    std::vector<double> y_fit(nsls), w_fit(nsls);
    opt.unpack(x.data(), y_fit.data(), w_fit.data());

    for(int p = 0; p < nsls; p ++) {
        tau_ref[p] = static_cast<Real>(y_fit[p]);
        w_ref[p] = static_cast<Real>(w_fit[p]);
    }
}

/**
 * @brief anelastic coefficients at a grid point, eqs. (6.40) and (6.43)
 *
 *     tau_p^(0) = tau'_p / Q,
 *     delta_1   = 1 / (1 - tau_1^(0) / 2),
 *     delta_p+1 = delta_p (1 + tau_p^(0) / 2) / (1 - tau_p+1^(0) / 2),
 *     tau_p     = delta_p tau_p^(0).
 *
 * @param y_sls_ref reference coefficients tau'_p at Q = 1, ascending in omega_p
 * @param y_opt (out) corrected coefficients tau_p, shape (nsls)
 */
void
get_sls_model(const Real *y_sls_ref, Real *y_opt, int nsls, Real Q)
{
    const double qinv = 1. / static_cast<double>(Q);
    double delta = 1.;
    double half_prev = 0.;

    for(int p = 0; p < nsls; p ++) {
        const double tau = static_cast<double>(y_sls_ref[p]) * qinv;
        const double half = 0.5 * tau;
        const double den = std::max(1. - half, DELTA_DEN_FLOOR);

        delta *= (1. + half_prev) / den;
        y_opt[p] = static_cast<Real>(delta * tau);
        half_prev = half;
    }
}

/**
 * @brief derivative of the corrected coefficients with respect to Q^-1
 *
 * Eq. (6.51) of docs/CPML.pdf differentiates the product (6.43) logarithmically,
 * which turns the recursion into a running sum L_p = (d delta_p / dQ^-1) / delta_p,
 *
 *     L_1 = (tau'_1 / 2) / (1 - tau_1^(0) / 2),
 *     L_p = L_p-1 + (tau'_p-1 / 2) / (1 + tau_p-1^(0) / 2)
 *                 + (tau'_p   / 2) / (1 - tau_p^(0)   / 2),
 *
 * and (6.50) then gives d tau_p / dQ^-1 = tau'_p delta_p + tau_p^(0) delta_p L_p.
 *
 * @param dy_dqi (out) d tau_p / d(Q^-1), shape (nsls)
 */
void
get_sls_model_derivative(const Real *y_sls_ref, int nsls, Real Q, Real *dy_dqi)
{
    const double qinv = 1. / static_cast<double>(Q);
    double delta = 1.;
    double lsum = 0.;
    double half_prev = 0., u_prev = 0.;

    for(int p = 0; p < nsls; p ++) {
        const double u = static_cast<double>(y_sls_ref[p]);
        const double tau = u * qinv;
        const double half = 0.5 * tau;
        const double den = std::max(1. - half, DELTA_DEN_FLOOR);

        delta *= (1. + half_prev) / den;

        lsum += 0.5 * u / den;
        if(p > 0) {
            lsum += 0.5 * u_prev / (1. + half_prev);
        }

        dy_dqi[p] = static_cast<Real>(u * delta + tau * delta * lsum);

        half_prev = half;
        u_prev = u;
    }
}

} // namespace WaveSem3D
