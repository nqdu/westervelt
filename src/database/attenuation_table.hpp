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

} // namespace WaveSem3D

#endif