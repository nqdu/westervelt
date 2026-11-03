#include "database/aniso_model.hpp"
#include "database/attenuation_table.hpp"
#include "database/material.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/mpi/mpi.hpp"

#include <iostream>
#include <cmath>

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
 */
void MaterialFluid ::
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
        false           // the fluid fits the compliance J = M^-1, sec. 7
    );
}

} // namespace WaveSem3D
