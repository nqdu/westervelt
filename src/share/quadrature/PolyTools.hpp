#ifndef _WAVESEM_POLYTOOLS_H
#define _WAVESEM_POLYTOOLS_H

#include "numerical.hpp"

namespace WaveSem3D {

// polynomial tools for lagrange interpolation
void lagrange_poly(double xi,int nctrl,const double *xctrl,
                double * __restrict h,double* __restrict hprime);

void lagrange_term(double xi,int nctrl,const double *xctrl,
                double * __restrict h);

}

#endif