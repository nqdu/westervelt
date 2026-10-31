#ifndef _WSEM_INTERPOLATION_H
#define _WSEM_INTERPOLATION_H

#include "numerical.hpp"

namespace WaveSem3D {

double 
bilinear(const double *x, const double *y,
        const double *z,int nx,int ny,double x0,double y0);

void diff(const Real *data,Real * __restrict out, int n, Real d);
void trapz(const Real *data,Real* __restrict out,int n, Real d);
}

#endif