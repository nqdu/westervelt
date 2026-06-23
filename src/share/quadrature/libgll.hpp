#ifndef _WAVESEM_LIBGLL_H
#define _WAVESEM_LIBGLL_H

#include "tensor.hpp"

#include "constants.hpp"
#include "numerical.hpp"


// constants namespace
namespace WaveSem3D {

/**
 * @brief GLL library
 *
 */
namespace libgll {

// location of GLL nodes/weights on x/y/z
using namespace constants;

// backing storage for GLL weights, viewed through ViewFixed below
extern ViewFixed<Real, NGLL> wgll;

// derivative, hprime(i,j) = l_j'(xi_i) ,hprime_wgllT(j,i) = hprime(i,j) * wgll(i)
// hprimeT(j,i) = hprime(i,j) , for transposed access in interpolation
extern ViewFixed<Real, NGLL, NGLL> hprime, hprimeT, hprime_wgllT;

// wgll times in an element: wgll_elem(i,j,k) = wgll[i] * wgll[j] * wgll[k]
extern ViewFixed<Real, NGLLEM> wgll_elem;

// higher-precision (double) buffers used while computing GLL nodes/weights
extern ViewFixed<double, NGLL> h_knots, h_wgll;

// functions defined

// GLL nodes and weights
void gauss_legendre_lobatto(double* knots, double* weights, int length);

// initialize gll library: compute nodes/weights and derivative matrices
void initialize();

} // namespace libgll


void compute_jacobian_one_element(
    const double *skelcoord,
    const double *gll_loc,
    double *loc, double *deriv,
    double &jaco_loc
);

void compute_jacobian_one_element_2or3(
    const double *skelcoord,
    const double *gll_loc,
    double *loc, double *deriv,
    double &jaco_loc
);

} // namespace WaveSem3D

#endif
