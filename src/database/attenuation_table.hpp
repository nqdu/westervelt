#ifndef _WAVESEM_ATTEN_MODEL_H
#define _WAVESEM_ATTEN_MODEL_H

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
} // namespace WaveSem3D

#endif