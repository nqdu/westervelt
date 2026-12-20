#include "database/aniso_model.hpp"
#include "database/attenuation_table.hpp"
#include "database/material.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/base.h>

#include <algorithm>
#include <iostream>
#include <cmath>
#include <string>

namespace WaveSem3D {

/**
 * @brief per-point modulus and memory-variable factors, eqs. (6.37) and (6.44)
 *
 * The moduli stored in the database are M(omega_0), the value at the reference
 * frequency f_ref, while the viscoelastic stress (6.44) is written in terms of
 * the relaxed modulus M_R. Eq. (6.37) relates the two by matching the real part
 * of the complex modulus at the centre of the absorption band,
 *
 *                M(omega_0) [1 + 2 / (pi Q) ln(omega_c / omega_0)]
 *     M_R = ------------------------------------------------------------,
 *            1 + sum_p tau_p (omega_c/omega_p)^2 / (1 + (omega_c/omega_p)^2)
 *
 * with omega_c = sqrt(omega_min omega_max) the centre of the absorption band.
 *
 * The kernels multiply both factors by the stored modulus, so what is tabulated
 * here is scaled by M_R / M(omega_0):
 *
 *     scale     =  (M_R / M0) (1 + sum_p tau_p)      -> unrelaxed modulus M_U
 *     Dfactor_p = -(M_R / M0) tau_p omega_p          -> memory variable term
 *
 * COMPLIANCE (is_modulus = false). The viscoacoustic formulation of sec. 7 fits
 * J = M^-1 rather than M, eq. (7.5),
 *
 *     J(omega)/J_R = 1 - sum_p a_p i y_p/(1 + i y_p),      y_p = omega/omega_p
 *
 * which is the SAME series under tau_p -> -a_p. Negating the reference
 * coefficients therefore turns every expression below into its compliance
 * counterpart exactly, with no separate code path:
 *
 *     get_sls_model's recursion (6.43)  ->  delta_1 = 1/(1 + a_1/2), etc.
 *     band    = 1 + sum tau_p k_p       ->  Re J(omega_c) / J_R
 *     sum_sls = 1 + sum tau_p           ->  J_U / J_R, eq. (7.7)
 *     scale                             ->  J_U / J(omega_0)
 *     Dfactor_p = -(J_R/J0)(-a_p)w_p    -> +(J_R/J0) a_p omega_p, the sign the
 *                                          memory term of (7.10) carries
 *
 * and it is better conditioned as well: the denominator 1 - tau_p/2 becomes
 * 1 + a_p/2 > 1, so DELTA_DEN_FLOOR can never engage.
 *
 * The one expression that does NOT follow from the substitution is the physical
 * dispersion factor of (6.37): it relates the stored M(omega_0) to M_R, and
 * since J = 1/M exactly, the compliance needs its RECIPROCAL. Note that is not
 * the same as flipping the sign of the logarithm -- 1/(1 + x) and 1 - x agree
 * only to first order in x = (2/pi) Q^-1 ln(omega_c/omega_0). The reciprocal is
 * taken explicitly below. Using the modulus factor unchanged would bias
 * scale/Dfactor by |disp^2 - 1|, about 7 % at Q = 20 over a 0.01-10 Hz band
 * with f_ref = 1 Hz.
 *
 * @param tau_ref reference coefficients at Q = 1, POSITIVE in both conventions:
 *                tau'_p for the modulus, a_p of (7.6) for the compliance
 * @param f_ref reference frequency in Hz at which the stored moduli are defined
 * @param fmin lower edge of the absorption band in Hz
 * @param fmax upper edge of the absorption band in Hz
 * @param is_modulus true  -> the series represents the modulus M, sec. 6
 *                   false -> it represents the compliance J = M^-1, sec. 7
 */
void set_sls_model(
    const Real *tau_ref,
    const Real *om_ref,
    int nsls,
    Real f_ref,
    Real fmin,
    Real fmax,
    View<const Real,2> Qinv,
    Real * scale,
    Real *Dfactor,
    bool is_modulus)
{
    int nelmnts = Qinv.extent(0);
    std::vector<Real> tau_eps_sls(nsls);
    using constants::NGLLEM;

    // tau_p -> -a_p maps the modulus series onto the compliance one; everything
    // downstream, including get_sls_model's recursion, then needs no branching.
    const Real sgn = is_modulus ? (Real)1. : (Real)-1.;
    std::vector<Real> tau_ref_signed(nsls);
    for(int s = 0; s < nsls; s ++) {
        tau_ref_signed[s] = sgn * tau_ref[s];
    }

    if(!(fmin > 0) || !(fmax >= fmin)) {
        throw std::runtime_error(
            "set_sls_model error: the absorption band [fmin,fmax] is not set"
        );
    }

    // centre of the absorption band and the reference angular frequency
    const double om_c = 2. * M_PI * std::sqrt(
        static_cast<double>(fmin) * static_cast<double>(fmax)
    );
    const double om_0 = 2. * M_PI * static_cast<double>(f_ref);
    const double log_ratio = std::log(om_c / om_0);

    // (omega_c/omega_p)^2 / (1 + (omega_c/omega_p)^2), the denominator kernel
    std::vector<double> band_kernel(nsls);
    for(int s = 0; s < nsls; s ++) {
        const double x = om_c / static_cast<double>(om_ref[s]);
        band_kernel[s] = x * x / (1. + x * x);
    }

    for(int ielem = 0; ielem < nelmnts; ielem ++){
    for(int i = 0; i < NGLLEM; i ++) {
        const double qinv = Qinv(ielem,i);
        Real Q0 = 1. / qinv;
        get_sls_model(tau_ref_signed.data(),tau_eps_sls.data(),nsls,Q0);

        // eq. (6.37): physical dispersion from omega_0 to the band centre over
        // the SLS model's own real part there.
        double disp = 1. + 2. / M_PI * qinv * log_ratio;

        // J = 1/M exactly, so the compliance takes the RECIPROCAL of the
        // modulus factor -- not 1 - (2/pi) Q^-1 ln(wc/w0), which is only its
        // first-order expansion and throws away an O(Q^-2) term for nothing.
        if(!is_modulus) {
            disp = 1. / disp;
        }
        double band = 1.;
        double sum_sls = 1.;
        for(int s = 0; s < nsls; s ++) {
            band += tau_eps_sls[s] * band_kernel[s];
            sum_sls += tau_eps_sls[s];
        }
        const double relaxed = disp / band;

        // compute scale factor for modulus
        scale[ielem * NGLLEM + i] = relaxed * sum_sls;

        // compute scale factor for memory variable
        for(int s = 0; s < nsls; s ++){
            size_t idx = (ielem * nsls + s) * NGLLEM + i;
            Dfactor[idx] = -relaxed * tau_eps_sls[s] * om_ref[s];
        }
    }}
}


/**
 * @brief derivatives of set_sls_model()'s factors with respect to Q^-1, at fixed M_0
 *
 * The anelastic part of CPML.pdf (6.50), evaluated in the order (6.52) -> (6.51) ->
 * (6.53). With scale = M_R (1 + sum_p tau_p) / M_0 and Dfactor_p = -M_R tau_p w_p / M_0,
 *
 *     d(scale)     = dlnM_R scale + (M_R/M_0) sum_p dtau_p
 *     d(Dfactor_p) = dlnM_R Dfactor_p - (M_R/M_0) dtau_p w_p
 *
 * which is the perturbed stress (6.48) written with the factors the kernels use. The
 * compliance branch is the same series with tau_p -> -a_p and the reciprocal of the
 * dispersion factor, exactly as in set_sls_model().
 *
 * @param scale_dqi (out) d(scale)/dQ^-1, shape(nelmnts*NGLLEM)
 * @param Dfactor_dqi (out) d(Dfactor)/dQ^-1, shape(nelmnts*nsls*NGLLEM)
 *
 * The other parameters are those of set_sls_model().
 */
void set_sls_model_dqi(
    const Real *tau_ref,
    const Real *om_ref,
    int nsls,
    Real f_ref,
    Real fmin,
    Real fmax,
    View<const Real,2> Qinv,
    Real *scale_dqi,
    Real *Dfactor_dqi,
    bool is_modulus)
{
    int nelmnts = Qinv.extent(0);
    using constants::NGLLEM;
    std::vector<Real> tau(nsls), dtau(nsls), tau_ref_signed(nsls);

    const Real sgn = is_modulus ? (Real)1. : (Real)-1.;
    for(int s = 0; s < nsls; s ++) {
        tau_ref_signed[s] = sgn * tau_ref[s];
    }

    if(!(fmin > 0) || !(fmax >= fmin)) {
        throw std::runtime_error(
            "set_sls_model_dqi error: the absorption band [fmin,fmax] is not set"
        );
    }

    const double om_c = 2. * M_PI * std::sqrt(
        static_cast<double>(fmin) * static_cast<double>(fmax)
    );
    const double om_0 = 2. * M_PI * static_cast<double>(f_ref);
    const double log_ratio = std::log(om_c / om_0);

    std::vector<double> band_kernel(nsls);
    for(int s = 0; s < nsls; s ++) {
        const double x = om_c / static_cast<double>(om_ref[s]);
        band_kernel[s] = x * x / (1. + x * x);
    }

    for(int ielem = 0; ielem < nelmnts; ielem ++){
    for(int i = 0; i < NGLLEM; i ++) {
        const double qinv = Qinv(ielem,i);
        Real Q0 = 1. / qinv;
        get_sls_model(tau_ref_signed.data(),tau.data(),nsls,Q0);
        get_sls_model_derivative(tau_ref_signed.data(),nsls,Q0,dtau.data());

        // M_R/M_0 and d ln(M_R)/dQ^-1, eq. (6.53); the reciprocal dispersion factor
        // of the compliance only flips the sign of the logarithmic derivative
        const double mod_disp = 1. + 2. / M_PI * qinv * log_ratio;
        const double dlog_disp = (is_modulus ? 1. : -1.) * (2. / M_PI * log_ratio) / mod_disp;
        double band = 1., dband = 0., sum_sls = 1., dsum_sls = 0.;
        for(int s = 0; s < nsls; s ++) {
            band += tau[s] * band_kernel[s];
            dband += dtau[s] * band_kernel[s];
            sum_sls += tau[s];
            dsum_sls += dtau[s];
        }
        const double relaxed = (is_modulus ? mod_disp : 1. / mod_disp) / band;
        const double dlog_relaxed = dlog_disp - dband / band;

        scale_dqi[ielem * NGLLEM + i] = relaxed * (dlog_relaxed * sum_sls + dsum_sls);
        for(int s = 0; s < nsls; s ++){
            size_t idx = (ielem * nsls + s) * NGLLEM + i;
            Dfactor_dqi[idx] = -relaxed * (dlog_relaxed * tau[s] + dtau[s]) * om_ref[s];
        }
    }}
}

// ---------------------------------------------------------------------------
// power-law attenuation, Westervelt.pdf sections 2-3
// ---------------------------------------------------------------------------

/**
 * @brief expm1(x)/x, = 1 at x = 0, accurate for every x
 *
 * expm1 keeps full relative accuracy for small |x|, so the quotient does too; the
 * x == 0 test only fills the removable singularity, both sides of it are smooth.
 */
static double
expm1_over_x(double x)
{
    return (x == 0.) ? 1. : std::expm1(x) / x;
}

/**
 * @brief sin(pi d/2) / (pi d/2), = 1 at d = 0
 */
static double
sinc_half_pi(double d)
{
    const double t = 0.5 * M_PI * d;
    return (t == 0.) ? 1. : std::sin(t) / t;
}

/**
 * @brief dispersion term D = tan(pi y0/2) [(w/w0)^(y0-1) - 1] of Westervelt.pdf (8)
 *
 * so that c0 / c_p(w) = 1 + eps0 D. As written it is 0 x infinity at y0 = 1 (W2 of
 * the plan). With d = y0 - 1, L = ln(w/w0) and tan(pi(1+d)/2) = -cos(pi d/2)/sin(pi d/2),
 *
 *     D = -(2/pi) L cos(pi d/2) [expm1(d L)/(d L)] / [sin(pi d/2)/(pi d/2)],
 *
 * a product of factors that are each smooth and accurately computable through
 * d = 0, where it takes the logarithmic limit -(2/pi) ln(w/w0) of (8) itself. No
 * neighbourhood of y0 = 1 is treated differently from any other.
 *
 * @param y0 power-law exponent, (0,2]
 * @param log_ratio L = ln(w/w0)
 */
double
powerlaw_dispersion(double y0, double log_ratio)
{
    const double d = y0 - 1.;
    return -(2. / M_PI) * log_ratio * std::cos(0.5 * M_PI * d)
           * expm1_over_x(d * log_ratio) / sinc_half_pi(d);
}

/**
 * @brief per-point factors of a power-law fluid, Westervelt.pdf (19)-(25)
 *
 * The poles w_l of (13) and the normalized strengths a_l^0(y0) of (18) come from
 * outside (tools/wsem/attenuation/fit_powerlaw.py, plan U7): nothing is fitted
 * here. The fit fixes the strengths up to a common factor, a_l = gamma eps0 a_l^0
 * (19), with c0 = sqrt(kappa0/rho) and eps0 = alpha0 c0 / w0 (7). Per GLL point,
 * gamma and kappa_R follow from matching the COMPLEX inverse modulus at the band
 * centre w_c = 2 pi sqrt(fmin fmax), (20), so that alpha(w_c) and c_p(w_c) are
 * those of the power law:
 *
 *     kappa0 kappa_P^-1(w_c) = kappa0 kappa_PL^-1(w_c) = (s - i t)^2,
 *     s = c0/c_p(w_c) = 1 + eps0 D_c,    t = alpha(w_c) c0/w_c = eps0 (w_c/w0)^(y0-1),
 *
 * with the UNTRUNCATED spectrum (9) and D_c the dispersion term of (8) (see
 * powerlaw_dispersion). The imaginary part gives the products kappa_R^-1 a_l (22)
 * without gamma, the real part then kappa_R^-1 (23). With
 *
 *     B = sum_l a_l^0 w_c w_l/(w_l^2 + w_c^2)  (21),   V = sum_l a_l^0 w_l^2/(w_l^2 + w_c^2),
 *
 *     kappa0 kappa_R^-1 a_l = G a_l^0,    G = 2 s t / B                     (22)
 *     scale     = kappa0 kappa_U^-1 = s^2 - t^2 - G V                  (23), (25)
 *     Dfactor_l = kappa0 kappa_R^-1 a_l w_l = G a_l^0 w_l                   (25)
 *
 * (V = sum a_l^0 - sum a_l^0 w_c^2/(w_l^2 + w_c^2): the second sum of (23) is already
 * subtracted from that of (25)). The model is passive when scale > 0, which implies
 * kappa_R > 0 and sum_l a_l < 1; it is checked at every point.
 *
 * scale and Dfactor are EXACTLY what set_sls_model(is_modulus = false) tabulates for
 * the constant-Q compliance (J_U/J_0 and (J_R/J_0) a_p w_p with J = kappa^-1), so the
 * solvers, the source filter and the mass matrix need no change. Equivalently the
 * time-domain operator is
 *
 *     kappa0 kappa_P^-1(w) = scale + sum_l Dfactor_l / (w_l + i w),
 *
 * which is what the unit test re-derives alpha(w) and c_p(w) from via (6).
 *
 * The factors depend on the material through eps0 alone: rho and kappa0 enter
 * through c0. alpha0 = 0 gives scale = 1 and Dfactor = 0 exactly (gamma is then
 * undetermined, and not needed).
 *
 * Units: alpha0, rho and kappa0 are in the solver's units, and so is w0 = 2 pi f_ref
 * in rad/s -- correct only for a time unit of 1 s, the same convention w_sls and
 * Dfactor follow everywhere in the attenuation path (they are paired with the
 * nondimensional dt). MaterialDatabase::build enforces that for the power law.
 *
 * @param a0_ref normalized strengths a_l^0(y0) >= 0, shape(nsls)
 * @param om_ref poles w_l in rad/s, > 0, shape(nsls)
 * @param f_ref frequency [Hz] at which kappa0 = rho c0^2 and alpha0 are defined, w0
 * @param fmin,fmax band [Hz] the strengths were fitted over; its centre is w_c
 * @param y0 power-law exponent, (0,2]
 * @param alpha0,rho,kappa0 per point, shape(nelmnts,NGLLEM)
 * @param scale (out) kappa0 kappa_U^-1, shape(nelmnts*NGLLEM)
 * @param Dfactor (out) kappa0 kappa_R^-1 a_l w_l, shape(nelmnts*nsls*NGLLEM)
 * @param Qkinv (out, may be null) Q^-1 = -Im kappa_P^-1 / Re kappa_P^-1 of the restored
 *              model at w0, shape(nelmnts*NGLLEM); a diagnostic, nothing solves with it
 * @return the largest weak-loss parameter alpha c0 / w = eps0 (w/w0)^(y0-1) over
 *         the band edges and the points; the fit (15)-(18) is first order in it
 */
double set_powerlaw_model(
    const Real *a0_ref,
    const Real *om_ref,
    int nsls,
    Real f_ref,
    Real fmin,
    Real fmax,
    Real y0,
    View<const Real,2> alpha0,
    View<const Real,2> rho,
    View<const Real,2> kappa0,
    Real *scale,
    Real *Dfactor,
    Real *Qkinv)
{
    using constants::NGLLEM;
    const int nelmnts = alpha0.extent(0);

    if(!(fmin > 0) || !(fmax >= fmin)) {
        throw std::runtime_error(
            "set_powerlaw_model error: the band [fmin,fmax] is not set"
        );
    }
    if(!(f_ref > 0)) {
        throw std::runtime_error("set_powerlaw_model error: f_ref must be > 0");
    }
    if(!(y0 > 0) || !(y0 <= 2)) {
        throw std::runtime_error(
            "set_powerlaw_model error: y0 = " + std::to_string(y0) + " is outside (0, 2]"
        );
    }
    for(int l = 0; l < nsls; l ++) {
        if(!(om_ref[l] > 0) || !(a0_ref[l] >= 0)) {
            throw std::runtime_error(
                "set_powerlaw_model error: mechanism " + std::to_string(l) +
                " has w_l = " + std::to_string(om_ref[l]) + ", a_l^0 = " +
                std::to_string(a0_ref[l]) + "; need w_l > 0 and a_l^0 >= 0 (passivity)"
            );
        }
    }

    const double om_0 = 2. * M_PI * static_cast<double>(f_ref);
    const double om_c = 2. * M_PI * std::sqrt(
        static_cast<double>(fmin) * static_cast<double>(fmax)
    );
    const double d = static_cast<double>(y0) - 1.;
    const double log_c = std::log(om_c / om_0);

    // eps0-free parts of (20): D_c, (w_c/w0)^(y0-1), and the sums B (21) and V
    const double disp_c = powerlaw_dispersion(y0, log_c);
    const double loss_c = std::exp(d * log_c);
    double B = 0., V = 0.;
    for(int l = 0; l < nsls; l ++) {
        const double x = om_c / static_cast<double>(om_ref[l]);
        B += a0_ref[l] * x / (1. + x * x);
        V += a0_ref[l] / (1. + x * x);
    }

    // alpha c0 / w at the band edges, per unit eps0, for the weak-loss report
    const double loss_edge = std::max(
        std::exp(d * std::log(2. * M_PI * fmin / om_0)),
        std::exp(d * std::log(2. * M_PI * fmax / om_0))
    );
    double loss_max = 0.;

    for(int ielem = 0; ielem < nelmnts; ielem ++){
    for(int i = 0; i < NGLLEM; i ++) {
        const double c0 = std::sqrt(static_cast<double>(kappa0(ielem,i)) /
                                    static_cast<double>(rho(ielem,i)));
        const double eps0 = static_cast<double>(alpha0(ielem,i)) * c0 / om_0;
        if(!(eps0 >= 0.) || !std::isfinite(eps0)) {
            throw std::runtime_error(
                "set_powerlaw_model error: alpha0 = " + std::to_string(alpha0(ielem,i)) +
                " at element " + std::to_string(ielem) + ", point " + std::to_string(i) +
                " gives eps0 = alpha0 c0 / w0 = " + std::to_string(eps0) + "; need alpha0 >= 0"
            );
        }

        if(eps0 > 0. && !(B > 0.)) {
            throw std::runtime_error(
                "set_powerlaw_model error: alpha0 > 0 at element " + std::to_string(ielem) +
                ", point " + std::to_string(i) + ", but every fitted strength a_l^0 (tau_sls) "
                "is zero: the loss cannot be matched, Westervelt.pdf (21)-(22). Re-run "
                "fit_powerlaw.py with other poles"
            );
        }

        const double slow_c = 1. + eps0 * disp_c;      // s = c0 / c_p(w_c)
        const double att_c = eps0 * loss_c;            // t = alpha(w_c) c0 / w_c
        if(!(slow_c > 0.)) {
            throw std::runtime_error(
                "set_powerlaw_model error: the power law has c0/c_p(w_c) = " +
                std::to_string(slow_c) + " <= 0 at element " + std::to_string(ielem) +
                ", point " + std::to_string(i) + " (eps0 = " + std::to_string(eps0) +
                "): it is not a weak loss at the band centre"
            );
        }

        // (22), then (23) and (25). Without loss G = 0: B may be zero then
        const double G = (att_c > 0.) ? 2. * slow_c * att_c / B : 0.;
        const double unrelaxed = slow_c * slow_c - att_c * att_c - G * V;
        if(!(unrelaxed > 0.)) {
            throw std::runtime_error(
                "set_powerlaw_model error: kappa0/kappa_U = " + std::to_string(unrelaxed) +
                " <= 0 at element " + std::to_string(ielem) + ", point " + std::to_string(i) +
                " (eps0 = " + std::to_string(eps0) + "): the Prony model calibrated with "
                "Westervelt.pdf (22)-(25) is not passive. The loss is too strong for these "
                "poles: lower alpha0, or fit again with other poles or another band. "
                "fit_powerlaw.py prints the largest eps0 = alpha0 c0 / w0 they allow"
            );
        }

        scale[ielem * NGLLEM + i] = static_cast<Real>(unrelaxed);
        for(int l = 0; l < nsls; l ++) {
            const size_t idx = ((size_t)ielem * nsls + l) * NGLLEM + i;
            Dfactor[idx] = static_cast<Real>(G * a0_ref[l] * om_ref[l]);
        }

        // Q^-1(w0) of what is actually simulated: kappa0 kappa_P^-1(w0) =
        // scale + sum_l Dfactor_l/(w_l + i w0)
        if(Qkinv != nullptr) {
            double re = unrelaxed, im = 0.;
            for(int l = 0; l < nsls; l ++) {
                const double wl = om_ref[l];
                const double Dl = G * a0_ref[l] * wl;
                re += Dl * wl / (wl * wl + om_0 * om_0);
                im -= Dl * om_0 / (wl * wl + om_0 * om_0);
            }
            Qkinv[ielem * NGLLEM + i] = static_cast<Real>(-im / re);
        }

        loss_max = std::max(loss_max, eps0 * loss_edge);
    }}

    return loss_max;
}

/**
 * @brief derivatives of set_powerlaw_model()'s factors, for the kernels
 *
 * set_powerlaw_model() depends on the material through eps0 = alpha0 c0 / w0 ALONE
 * (c0 = sqrt(kappa0/rho)): with B, V, D_c and L_c = (w_c/w0)^(y0-1) the eps0-free
 * constants there, s = 1 + eps0 D_c and t = eps0 L_c,
 *
 *     scale = s^2 - t^2 - G V,    Dfactor_l = G a_l^0 w_l,    G = 2 s t / B,
 *
 * Westervelt.pdf (22), (23), (25). So for m in {ln kappa0, ln rho, ln alpha0}
 *
 *     d/dm = (d eps0/dm) d/d eps0,   d ln eps0 / dm = +1/2, -1/2, +1,
 *
 * and
 *
 *     dG/d eps0     = 2 L_c (1 + 2 eps0 D_c) / B,
 *     dscale/d eps0 = 2 s D_c - 2 t L_c - dG/d eps0 V,
 *     dD_l/d eps0   = dG/d eps0 a_l^0 w_l.
 *
 * This is the content of (73), (75)-(78) restricted to these three parameters (y0 is
 * not one, plan U5/D7), the variation of gamma included: (73) and (75) differentiate
 * the same products, (78) is d eps0/dm in another guise, and d alpha/d ln alpha0 =
 * alpha (77) is d(eps0 L_c)/d ln eps0. They are written per GLL point as
 * derivatives of the factors themselves, the form the kernels pair with the forward
 * and adjoint fields (kernels::compute_att_kl_ac). The modulus kappa0 that divides
 * both factors in the PDE is NOT included here: the caller adds its -1 for ln kappa0.
 * (The explicit 1/rho of (76) needs no term: kappa0/rho = c0^2 is inside s and t.)
 * At alpha0 = 0 every derivative vanishes, those with respect to ln(alpha0) because
 * they carry eps0 itself.
 *
 * @param m which parameter: PowerLawParam::LN_KAPPA0, LN_RHO or LN_ALPHA0
 * @param scale_dm (out) d scale / dm, shape(nelmnts*NGLLEM)
 * @param Dfactor_dm (out) d Dfactor_l / dm, shape(nelmnts*nsls*NGLLEM)
 *
 * The other parameters are those of set_powerlaw_model().
 */
void set_powerlaw_model_dm(
    const Real *a0_ref,
    const Real *om_ref,
    int nsls,
    Real f_ref,
    Real fmin,
    Real fmax,
    Real y0,
    View<const Real,2> alpha0,
    View<const Real,2> rho,
    View<const Real,2> kappa0,
    PowerLawParam m,
    Real *scale_dm,
    Real *Dfactor_dm)
{
    using constants::NGLLEM;
    const int nelmnts = alpha0.extent(0);
    if(!(fmin > 0) || !(fmax >= fmin) || !(f_ref > 0)) {
        throw std::runtime_error("set_powerlaw_model_dm error: the band or f_ref is not set");
    }

    const double om_0 = 2. * M_PI * static_cast<double>(f_ref);
    const double om_c = 2. * M_PI * std::sqrt(static_cast<double>(fmin) * static_cast<double>(fmax));
    const double d = static_cast<double>(y0) - 1.;
    const double log_c = std::log(om_c / om_0);
    const double disp_c = powerlaw_dispersion(y0, log_c);
    const double loss_c = std::exp(d * log_c);
    double B = 0., V = 0.;
    for(int l = 0; l < nsls; l ++) {
        const double x = om_c / static_cast<double>(om_ref[l]);
        B += a0_ref[l] * x / (1. + x * x);
        V += a0_ref[l] / (1. + x * x);
    }

    // d ln(eps0) / dm
    const double dlneps = (m == PowerLawParam::LN_KAPPA0) ? 0.5
                        : (m == PowerLawParam::LN_RHO)    ? -0.5 : 1.;

    for(int ielem = 0; ielem < nelmnts; ielem ++){
    for(int i = 0; i < NGLLEM; i ++) {
        const double c0 = std::sqrt(static_cast<double>(kappa0(ielem,i)) /
                                    static_cast<double>(rho(ielem,i)));
        const double eps0 = static_cast<double>(alpha0(ielem,i)) * c0 / om_0;

        // d/dm = f d/d eps0, f = eps0 dlneps. No loss: f = 0, and B may be zero
        const double f = eps0 * dlneps;
        if(eps0 > 0. && !(B > 0.)) {
            throw std::runtime_error(
                "set_powerlaw_model_dm error: alpha0 > 0, but every a_l^0 is zero"
            );
        }
        const double dG = (eps0 > 0.) ? 2. * loss_c * (1. + 2. * eps0 * disp_c) / B : 0.;
        const double dscale = 2. * (1. + eps0 * disp_c) * disp_c - 2. * eps0 * loss_c * loss_c - dG * V;
        scale_dm[ielem * NGLLEM + i] = static_cast<Real>(f * dscale);
        for(int l = 0; l < nsls; l ++) {
            const size_t idx = ((size_t)ielem * nsls + l) * NGLLEM + i;
            Dfactor_dm[idx] = static_cast<Real>(f * dG * a0_ref[l] * om_ref[l]);
        }
    }}
}

/**
 * @brief compute attenuation model parameters from this material's reference
 *        SLS model (tau_ref_sls, w_sls, nsls_att)
 */
void MaterialSolid ::
compute_att_model()
{
    set_sls_model(
        tau_ref_sls.data(),
        w_sls.data(),
        nsls_att,
        f_ref_att,
        fmin_att,
        fmax_att,
        xQkinv,
        scale_kappa.data_handle(),
        Dfactor_k.data_handle(),
        true            // the solid fits the modulus, sec. 6
    );

    set_sls_model(
        tau_ref_sls.data(),
        w_sls.data(),
        nsls_att,
        f_ref_att,
        fmin_att,
        fmax_att,
        xQminv,
        scale_mu.data_handle(),
        Dfactor_m.data_handle(),
        true
    );

}

/**
 * @brief compute attenuation model parameters from this material's reference
 *        SLS model (tau_ref_sls, w_sls, nsls_att)
 *
 * Both laws fill scale_kappa / Dfactor_k in the compliance convention of
 * set_sls_model(is_modulus = false), so this is the only place that branches.
 * The power law is collective: the weak-loss check is reported once.
 */
void MaterialFluid ::
compute_att_model()
{
    if(att_model == FluidAttModel::POWER_LAW) {
        const double loss = set_powerlaw_model(
            tau_ref_sls.data(),
            w_sls.data(),
            nsls_att,
            f_ref_att,
            fmin_att,
            fmax_att,
            y0_att,
            xalpha0,
            xrho,
            xkappa,
            scale_kappa.data_handle(),
            Dfactor_k.data_handle(),
            xQkinv.data_handle()
        );

        double loss_max = 0.;
        mpi::allreduce(&loss, &loss_max, 1, MPI_MAX);

        // the fit (15)-(18) is first order in the dimensionless loss, Westervelt.pdf
        // (10), and the calibration is exact at the band centre only: elsewhere in the
        // band alpha errs by about half of this loss (0.1: ~5 %), c_p by about its square
        const double WEAK_LOSS_TOL = 0.1;
        if(mpi::rank() == 0) {
            fmt::print("\nMaterialFluid::compute_att_model info: power law, y0 = {:g}, "
                       "{} mechanisms, max alpha c0 / omega over the band = {:.3e}\n",
                       y0_att, nsls_att, loss_max);
            if(loss_max > WEAK_LOSS_TOL) {
                fmt::print(
                    "\nWARNING: the power-law loss is not weak: alpha c0 / omega reaches {:.3g} "
                    "at a band edge (> {:g}).\n  The Prony strengths were fitted to first order in "
                    "it, Westervelt.pdf (15)-(18), and\n  are calibrated at the band centre "
                    "only, (19)-(25): towards the band edges alpha(w)\n  errs by a relative "
                    "amount of its order, c_p(w) by about its square.\n  Check the model with "
                    "fit_powerlaw.py --alpha0 ... --c0 ... before using it.\n\n",
                    loss_max, WEAK_LOSS_TOL);
            }
        }
        return;
    }

    set_sls_model(
        tau_ref_sls.data(),
        w_sls.data(),
        nsls_att,
        f_ref_att,
        fmin_att,
        fmax_att,
        xQkinv,
        scale_kappa.data_handle(),
        Dfactor_k.data_handle(),
        false           // the fluid fits the compliance J = M^-1, sec. 7
    );
}

} // namespace WaveSem3D
