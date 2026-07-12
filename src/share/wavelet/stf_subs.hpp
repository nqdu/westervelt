#ifndef _WAVESEM_SEISSOURCE_H
#define _WAVESEM_SEISSOURCE_H

#include <vector>
#include <string>

namespace WaveSem3D {

namespace detail {

// wavelet function 
double heaviside(double t,double f0);
double ricker(double t,double f0);
double gauss_deriv(double t,double f0);
double gaussian(double t,double f0);

} // namespace detail

} // namespace WaveSem3D

#endif