/**
 * WaveSEM
 *
 * Created by Nanqiao Du and Bin He on 11/26/2021
 * Copyright @ 2021 Nanqiao Du and Bin He. All rights reserved.
 */

/*
 *  Adapted from Fortran Standard Library :
 *  https://github.com/fortran-lang/stdlib/blob/master/src/stdlib_quadrature_gauss.f90
 */
#include <iostream>
#include <limits>
#include <cmath>
#include <array>
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/PolyTools.hpp"

namespace WaveSem3D {

/**
 * @brief compute the derivative of Legendre Polynomial of order n
 *
 * @param n order
 * @param x current location
 */
static double dlegendre(int n,double x){
    double dleg{};
    if(n == 0){
        dleg = 0.;
    }
    else if (n==1){
        dleg = 1.;
    }
    else{
        double leg_down1 = x, leg_down2 = 1., leg;
        double dleg_down1 = 1., dleg_down2 = 0.;
        for(int i=2;i<=n;i++){
            leg = (2*i-1)*x*leg_down1/i - (i-1)*leg_down2/i;
            dleg = dleg_down2 + (2*i-1)*leg_down1;
            leg_down2 = leg_down1;
            leg_down1 = leg;
            dleg_down2 = dleg_down1;
            dleg_down1 = dleg;
        }
    }

    return dleg;
}

/**
 * @brief compute the value of Legendre Polynomial of order n
 *
 * @param n order
 * @param x current location
 */
static double legendre(int n,double x){
    double leg{};
    if(n == 0){
        leg = 1;
    }
    else if(n==1){
        leg = x;
    }
    else{
        double leg_down1 = x, leg_down2 = 1.;
        for(int i=2;i<=n;i++){
            leg = (2*i-1)*x*leg_down1/i - (i-1)*leg_down2/i;
            leg_down2 = leg_down1;
            leg_down1 = leg;
        }
    }

    return leg;
}



namespace libgll {

// storage arrays
std::array<Real, NGLL> wgll_storage_{};
std::array<Real, NGLL * NGLL> hprime_storage_{}, hprimeT_storage_{}, hprime_wgllT_storage_{};
std::array<Real, NGLLEM> wgll_elem_storage_{};
std::array<double, NGLL> knots_storage_{}, weights_storage_{};

// backing storage, viewed through the ViewFixed wrappers declared in the header

ViewFixed<Real, NGLL> wgll(wgll_storage_.data());
ViewFixed<Real, NGLL, NGLL> hprime(hprime_storage_.data());
ViewFixed<Real, NGLL, NGLL> hprimeT(hprimeT_storage_.data());
ViewFixed<Real, NGLL, NGLL> hprime_wgllT(hprime_wgllT_storage_.data());
ViewFixed<Real, NGLLEM> wgll_elem(wgll_elem_storage_.data());
ViewFixed<double, NGLL> h_knots(knots_storage_.data());
ViewFixed<double, NGLL> h_wgll(weights_storage_.data());


/**
 * @brief compute Gauss-Legendre-Lobatto Nodes and Weights, Newton's iteration is used
 *
 * @param knots nodes, shape (length)
 * @param weights weights shape (length)
 * @param length length of the array or the order+1 of the polynomial
 */
void gauss_legendre_lobatto(double* knots, double* weights, int length)
{
    // define some constants
    const double tolerance = 4.0 * std::numeric_limits<double>::epsilon();
    const int nnewton_iter = 100;
    const double pi = std::atan(1.0) * 4.0;

    // local arrays
    double *x = new double[length], *w = new double[length];

    int n = length - 1; // order of polynomial
    if(n == 1){
        x[0] = -1.; x[1] = 1.;
       w[0] = 1.; w[1] = 1.;
    }
    else{
        double leg = 0.,dleg = 0.,delta = 0.;
        //set end points
        x[0]   = -1.0; x[n] = 1.;
        w[0]   =  2./(n*(n+1.)); w[n] =  2./(n*(n+1.));
        for(int i=1;i<=(n+1)/2-1;i++){
            // initial guess from an approximate form given by SV Parter (1999)
            x[i] = -std::cos( (i+0.25)*pi/n  - 3/(8*n*pi*(i+0.25)));

            // newton iteration
            for(int j=0;j<nnewton_iter;j++){
                leg = legendre(n+1,x[i]) - legendre(n-1,x[i]);
                dleg = dlegendre(n+1,x[i]) - dlegendre(n-1,x[i]);
                delta = -leg/dleg;
                x[i] += delta;
                if ( std::abs(delta) <= tolerance * std::abs(x[i]) ) break;
            }
            x[n-i] = - x[i];
            leg = legendre(n, x[i]);
            w[i] = 2./(n*(n+1.)*leg*leg);
            w[n-i] = w[i];
        }

        if (n %2 == 0) {
            x[n/2] = 0.;
            leg = legendre(n, 0.0);
            w[n/2]  = 2./(n*(n+1.)*leg*leg);
        }
    }

    // copy to knots/weights
    for(int i = 0; i < length; i ++) {
        knots[i] = (Real) x[i];
        weights[i] = (Real) w[i];
    }

    // free space
    delete[] w; delete[] x;
}

/**
 * @brief initialize gll library
 *
 */
void initialize()
{
    // GLL nodes/weights computed in double precision, even if Real == float
    gauss_legendre_lobatto(h_knots.data_handle(), h_wgll.data_handle(), NGLL);

    // hprime[i][j] = lj'(xi_i)
    double poly[NGLL],hprime_db[NGLL];
    for(int i = 0; i < NGLL; i ++) {
        lagrange_poly(h_knots(i),NGLL,h_knots.data_handle(),poly,hprime_db);
        for(int j = 0; j < NGLL; j ++) {
            hprime(i,j) = (Real) hprime_db[j];
            hprimeT(j,i) = (Real) hprime_db[j];
        }
    }

    // wgll in Real precision
    for(int i = 0; i < NGLL; i ++) {
        wgll(i) = (Real) h_wgll(i);
    }

    // cache hprimex[i,j] * wgllx[i] for computing acceleration terms
    for(int i = 0; i < NGLL; i ++) {
    for(int j = 0; j < NGLL; j ++) {
        hprime_wgllT(j,i) = hprime(i,j) * wgll(i);
    }}

    // ND factor
    for(int igll = 0; igll < NGLLEM; igll ++) {
        int k = igll / NGLLSF, ij = igll % NGLLSF;
        int j = ij / NGLL, i = ij % NGLL;

#if WAVESEM_DIM == 3
        wgll_elem(igll) = wgll(i) * wgll(j) * wgll(k);
#else
        j = k;
        wgll_elem(igll) = wgll(i) * wgll(j);
#endif
    }
}



} // namespace libgll

} // namespace WaveSem3D
