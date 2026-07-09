#include "database/attenuation_table.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace WaveSem3D {

static double
compute_q_sls_model(
    int nsls,
    const double *y_sls,
    const double *w_sls,
    double om,
    bool exact=false)
{
    double Q_ls = 1.;
    if (exact) {
        for(int p = 0; p < nsls; p ++) {
            Q_ls += y_sls[p] * om * om / (om * om + w_sls[p] * w_sls[p]);
        }
    }

    double Q_denom = 0.;
    for(int p = 0; p < nsls; p ++) {
        Q_denom += y_sls[p] * om * w_sls[p] / (om * om + w_sls[p] * w_sls[p]);
    }

    return Q_ls / Q_denom;
}

static void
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

static double
misfit_func(
    const std::vector<double> &x,
    int nsls,
    const std::vector<double> &om,
    const std::vector<double> &q_target,
    const std::vector<double> &weights)
{
    double s = 0.;
    for(size_t i = 0; i < om.size(); i ++) {
        double q_sls = compute_q_sls_model(nsls, x.data(), x.data() + nsls, om[i], false);
        s += std::pow(std::log(q_sls / q_target[i]), 2) * weights[i];
    }
    return s * 0.5;
}

struct AttenOpt {
    std::vector<double> omega;
    std::vector<double> weights;
    std::vector<double> q_ref;

    double operator()(const std::vector<double> &x) const {
        int nsls = static_cast<int>(x.size()) / 2;
        return misfit_func(x, nsls, omega, q_ref, weights);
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

static double
temperature(int step, double initial_temp)
{
    return initial_temp * std::exp(-0.01 * step);
}

static void
simulated_annealing(const AttenOpt &opt, std::vector<double> &x)
{
    std::mt19937 gen(11);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::uniform_real_distribution<double> prob(0.0, 1.0);

    const int n = static_cast<int>(x.size());
    std::vector<double> lower_bound(n), upper_bound(n);
    for(int i = 0; i < n; i ++) {
        lower_bound[i] = x[i] * 0.8;
        upper_bound[i] = x[i] * 1.5;
        if(lower_bound[i] == upper_bound[i]) {
            upper_bound[i] = lower_bound[i] + 1.0e-6;
        }
    }

    double fx = opt(x);
    std::vector<double> best_x = x;
    double best_fx = fx;

    const double T0 = 9000.0;
    const int max_steps = 50000;
    const double step_size = 0.5;

    for(int step = 0; step < max_steps; ++step) {
        const double T = temperature(step, T0);
        std::vector<double> new_x = x;

        for(int i = 0; i < n; ++i) {
            new_x[i] += step_size * dist(gen);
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

void
get_sls_ref_model(double min_period, int nsls, Real *tau_ref, Real *w_ref)
{
    const double theta[5] = {0.0, 0.75, 1.75, 2.25, 2.85};
    min_period *= 0.99;
    const double max_period = min_period * std::pow(10.0, theta[nsls - 1]);

    const double min_freq = 1.0 / max_period;
    const double max_freq = 1.0 / min_period;
    const double exp0 = std::log10(min_freq);
    const double exp1 = std::log10(max_freq);

    const int nfsamp = 100;
    std::vector<double> om(nfsamp);
    for(int i = 0; i < nfsamp; i ++) {
        const double w = exp0 + (exp1 - exp0) / (nfsamp - 1) * i;
        om[i] = std::pow(10.0, w) * 2.0 * M_PI;
    }

    std::vector<double> x(nsls * 2, 1.5);
    for(int i = 0; i < nsls; i ++) {
        const double w = exp0 + (exp1 - exp0) / (nsls - 1) * i;
        x[nsls + i] = std::pow(10.0, w) * 2.0 * M_PI;
    }

    const AttenOpt opt(om, 1.0, 0.0);
    simulated_annealing(opt, x);

    for(int i = 0; i < nsls; i ++) {
        tau_ref[i] = static_cast<Real>(x[i]);
        w_ref[i] = static_cast<Real>(x[i + nsls]);
    }
}

void
get_sls_model(const Real *y_sls_ref, Real *y_opt, int nsls, Real Q)
{
    Real *dy = new Real[nsls];
    for(int i = 0; i < nsls; i ++) {
        y_opt[i] = y_sls_ref[i] / Q;
        dy[i] = 0.;
    }

    dy[0] = 1 + 0.5 * y_opt[0];
    for(int i = 1; i < nsls; i ++) {
        dy[i] = dy[i - 1] + (dy[i - 1] - 0.5) * y_opt[i - 1] + 0.5 * y_opt[i];
    }

    for(int i = 0; i < nsls; i ++) {
        y_opt[i] = dy[i] * y_opt[i];
    }

    delete[] dy;
}

void
get_sls_model_derivative(const Real *y_sls_ref, int nsls, Real Q, Real *dy_dqi)
{
    Real *dy = new Real[nsls];
    Real *y_opt = new Real[nsls];
    for(int i = 0; i < nsls; i ++) {
        y_opt[i] = y_sls_ref[i] / Q;
        dy[i] = 0.;
    }

    dy[0] = 1 + 0.5 * y_opt[0];
    for(int i = 1; i < nsls; i ++) {
        dy[i] = dy[i - 1] + (dy[i - 1] - 0.5) * y_opt[i - 1] + 0.5 * y_opt[i];
    }

    dy_dqi[0] = 0.5 * y_sls_ref[0];
    for(int i = 1; i < nsls; i ++) {
        dy_dqi[i] = dy_dqi[i - 1] +
                    (dy[i - 1] - 0.5) * y_sls_ref[i - 1] +
                    dy_dqi[i - 1] * y_opt[i - 1] +
                    0.5 * y_sls_ref[i];
    }

    for(int i = 0; i < nsls; i ++) {
        dy_dqi[i] = dy_dqi[i] * y_opt[i] + dy[i] * y_sls_ref[i];
    }

    delete[] y_opt;
    delete[] dy;
}

} // namespace WaveSem3D
