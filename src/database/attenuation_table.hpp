#ifndef _WSEM_ATTEN_MODEL_H
#define _WSEM_ATTEN_MODEL_H

#include "numerical.hpp"
#include "tensor.hpp"

namespace WaveSem3D {

void
get_sls_ref_model(double fmin,double fmax,int nsls,
                  Real *tau_ref,
                  Real *w_ref);

void
get_sls_model(
    const Real *y_sls_ref,
    Real *y_opt,int nsls,Real Q);

void 
get_sls_model_derivative(const Real *y_sls_ref,int nsls,
                        Real Q,Real *dy_dqi);
// the factors of the stress law at each GLL point; see attenuation_model.cpp
void set_sls_model(
    const Real *tau_ref,
    const Real *om_ref,
    int nsls,
    Real f_ref,
    Real fmin,
    Real fmax,
    View<const Real,2> Qinv,
    Real *scale,
    Real *Dfactor,
    bool is_modulus);

// their derivatives with respect to Q^-1, the *_dqi arguments of the Frechet kernels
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
    bool is_modulus);

// power-law fluid (Westervelt.pdf sec. 2-3): the dispersion term
// tan(pi y0/2)[(w/w0)^(y0-1) - 1] of (8), evaluated stably through y0 = 1
double powerlaw_dispersion(double y0, double log_ratio);

// the power-law factors per GLL point, same convention as set_sls_model(is_modulus
// = false); returns the largest weak-loss parameter. See attenuation_model.cpp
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
    Real *Qkinv = nullptr);

// the parameters set_powerlaw_model_dm() differentiates with respect to (plan U8:
// relative changes)
enum class PowerLawParam : int { LN_KAPPA0 = 0, LN_RHO = 1, LN_ALPHA0 = 2 };

// d(scale)/dm and d(Dfactor)/dm of set_powerlaw_model(), for the kernels; see
// attenuation_model.cpp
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
    Real *Dfactor_dm);

} // namespace WaveSem3D

#endif