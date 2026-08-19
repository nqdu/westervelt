#include "share/quadrature/libgrl.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/PolyTools.hpp"

#include <iostream>
#include <cmath>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

#include <vector>

// check if lapacke is available
#ifdef USE_LAPACKE
#include <lapacke.h>
#endif

namespace WaveSem3D {


/**
 * @brief compute all eigenvalues/eigenvectors of a real symmetric matrix A, shape(n,n)
 *
 * @param A on entry the symmetric matrix, on exit its columns hold the orthonormal
 *          eigenvectors, i.e. A(i,j) is the i-th component of the j-th eigenvector
 * @param eigenvalues output eigenvalues in ascending order, shape(n)
 *
 * @note without LAPACKE the fallback below is the implicit-shift QL algorithm, which
 *       only handles a symmetric *tridiagonal* A (all we need for Golub-Welsch);
 *       a non-tridiagonal input is rejected instead of being silently truncated.
 */
static void EigenvalueSolver(
    View<double,2> A,
    View<double,1> eigenvalues
)
{
#ifdef USE_LAPACKE
    // use lapacke to compute eigenvalues
    int n = A.extent(0);
    int lda = A.extent(1);
    int info = LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', n, A.data_handle(), lda, eigenvalues.data_handle());
    if(info != 0) {
        throw std::runtime_error("EigenvalueSolver: LAPACKE_dsyev failed with info = " + std::to_string(info));
    }
#else
    const size_t n = A.extent(0);
    const double eps = std::numeric_limits<double>::epsilon();

    // d = diagonal, e = sub/super-diagonal with e[i] = A(i,i+1), e[n-1] = 0
    std::vector<double> d(n,0.), e(n,0.);
    for(size_t i = 0; i < n; i ++) {
        d[i] = A(i,i);
        if(i + 1 < n) e[i] = A(i,i+1);
    }

    // reject anything the QL sweep below cannot handle
    for(size_t i = 0; i < n; i ++) {
        for(size_t j = 0; j < n; j ++) {
            if(j + 1 < i || i + 1 < j) {
                if(A(i,j) != 0.) {
                    throw std::runtime_error("EigenvalueSolver: without LAPACKE only symmetric tridiagonal matrices are supported!");
                }
            }
        }
    }

    // accumulate the rotations in A, starting from the identity
    for(size_t i = 0; i < n; i ++) {
        for(size_t j = 0; j < n; j ++) {
            A(i,j) = (i == j) ? 1. : 0.;
        }
    }

    // implicit-shift QL (EISPACK imtql2 / Numerical Recipes tqli): chase the
    // off-diagonal element e[l] to zero with Givens rotations, deflating one
    // eigenvalue per converged l
    for(size_t l = 0; l < n; l ++) {
        int iter = 0;
        size_t m = l;
        do {
            // look for a negligible off-diagonal element to split at
            for(m = l; m + 1 < n; m ++) {
                double dd = std::abs(d[m]) + std::abs(d[m+1]);
                if(std::abs(e[m]) <= eps * dd) break;
            }

            if(m == l) break; // e[l] already negligible, d[l] is an eigenvalue

            if(iter++ == 50) {
                throw std::runtime_error("EigenvalueSolver: QL iteration did not converge for eigenvalue "
                                         + std::to_string(l));
            }

            // Wilkinson shift, formed from the leading 2x2 block
            double g = (d[l+1] - d[l]) / (2. * e[l]);
            double r = std::hypot(g,1.);
            g = d[m] - d[l] + e[l] / (g + std::copysign(r,g));

            double s = 1., c = 1., p = 0.;
            size_t i = m; // plane rotations, applied from the bottom up
            bool underflow = false;
            for(i = m; i > l; i --) {
                size_t k = i - 1; // rotate rows/cols (k,k+1)
                double f = s * e[k];
                double b = c * e[k];
                r = std::hypot(f,g);
                e[k+1] = r;

                if(r == 0.) { // recover from underflow
                    d[k+1] -= p;
                    e[m] = 0.;
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[k+1] - p;
                r = (d[k] - g) * s + 2. * c * b;
                p = s * r;
                d[k+1] = g + p;
                g = c * r - b;

                // rotate the two eigenvector columns
                for(size_t q = 0; q < n; q ++) {
                    f = A(q,k+1);
                    A(q,k+1) = s * A(q,k) + c * f;
                    A(q,k)   = c * A(q,k) - s * f;
                }
            }

            if(underflow) continue;

            d[l] -= p;
            e[l] = g;
            e[m] = 0.;
        } while(m != l);
    }

    // sort ascending, carrying the eigenvector columns along
    for(size_t i = 0; i + 1 < n; i ++) {
        size_t imin = i;
        for(size_t j = i + 1; j < n; j ++) {
            if(d[j] < d[imin]) imin = j;
        }
        if(imin != i) {
            std::swap(d[i],d[imin]);
            for(size_t q = 0; q < n; q ++) {
                std::swap(A(q,i),A(q,imin));
            }
        }
    }

    for(size_t i = 0; i < n; i ++) {
        eigenvalues(i) = d[i];
    }
#endif
}

/**
 * @brief compute gauss integration knots and weights for orthogonal polynomials using the Golub-Welsch algorithm: 
 *           x L_n(x) = beta_n L_{n+1}(x) + alpha_n L_n(x) + beta_{n-1} L_{n-1}(x)
 * @param n number of knots and weights
 * @param xgl output array for knots, shape(n)
 * @param wgl output array for weights, shape(n)
 * @param alpha alpha coefs for orthogonal polynomials, shape(n+1)
 * @param beta beta coefs for orthogonal polynomials, shape(n-1)
 * @param mu0 the zero-th moment of the weight function, i.e., \int w(x) dx
 * 
 */
static void 
golub_welsch(const double *alpha, const double *beta, double *xgl, double *wgl, double mu0, size_t n) {
    
    std::vector<double> J_vec(n*n,0.0);
    auto J = View(J_vec.data(), n, n);

    for(size_t i = 0; i < n; i ++) {
        J(i,i) = alpha[i];
        if (i > 0) {
            J(i,i-1) = beta[i-1];
            J(i-1,i) = beta[i-1];
        }
    }
    // the knots are the eigenvalues of J, the weights come from the first
    // component of each (orthonormal) eigenvector, which J holds on exit
    std::vector<double> x_vec(n,0.0);
    auto x = View(x_vec.data(), n);
    EigenvalueSolver(J,x);

    for(size_t i = 0; i < n; i ++) {
        xgl[i] = x(i);
        wgl[i] = mu0 * std::pow(J(0,i),2);
    }
}


/**
 * @brief Laguerre function L_{n}(x) = e^{-x/2} * l_n(x)
 * 
 * @param n degree of laguerre polynomail
 * @param x 
 */
static double
laguerre_func(size_t n, double x) {
    return std::laguerre(n,x) * std::exp(-x/2.);
}

namespace libgrl {

// derivative, hprime(i,j) = l_j'(xi_i) ,hprime_wgllT(j,i) = hprime(i,j) * wgll(i)
// hprimeT(j,i) = hprime(i,j) , for transposed access in interpolation
std::array<Real,NGLLSF> hprime, hprimeT;

// wgll times in an element: wgrl_elem(i,j,k) = wgll[i] * wgll[j] * wgrl[k]
std::array<Real, NGLLEM> wgrl_elem;

// higher-precision (double) buffers used while computing GLL nodes/weights
std::array<double, NGLL> knots, wgrl;
std::array<Real,NGLL> wgrl_real;

/**
 * @brief compute gauss radau laguerre knots and weights
 * 
 * @param xgrl output array for knots, shape(length)
 * @param wgrl output array for weights, shape(length)
 * @param length size of xgrl
 */
void gauss_radau_laguerre(double *xgrl,double *wgrl,size_t length)
{
    if(length <  2) {
        printf("length should be >= 2\n");
        exit(1);
    }

    // compute golub-welsch for n = length - 1, and then add the end point 0
    size_t n = length - 1;
    xgrl[0] = 0.;
    wgrl[0] = 1. / (n + 1.); // the end point has weight 1/n
    double *alpha = new double[n];
    double *beta = new double[n-1];
    for(size_t i = 0; i < n; i ++) {
        alpha[i] = 2. * i + 2; 

        if(i < n - 1) {
            double fac = (i + 1.) * (i + 2.);
            beta[i] = std::sqrt(fac);
        }
    }

    // the weight function is w(x) = x * exp(-x), so the zero-th moment is mu0 = \int_0^\infty x * exp(-x) dx = 1
    double mu0 = 1.;
    golub_welsch(alpha, beta, xgrl + 1, wgrl + 1, mu0, n);

    // we don't believe the weights from golub-welsch are accurate enough, so we recompute the weights using the formula w_i = mu0 / (L'_{n+1}(x_i) * L_n(x_i)) = 1 / ((n + 1) * L_n(x_i)^2)
    for(size_t i = 1; i < n + 1; i ++) {
        wgrl[i] = 1. /((n +1.) * std::pow(laguerre_func(n,xgrl[i]),2));
    }
    delete[] alpha;
    delete[] beta;
}

void initialize()
{
    // compute GRL nodes and weights
    gauss_radau_laguerre(knots.data(), wgrl.data(), NGLL);

    // wgll in Real precision
    for(int i = 0; i < NGLL; i ++) {
        wgrl_real[i] = (Real) wgrl[i];
    }

    // hprime[i][j] = lj'(xi_i)
    double poly[NGLL],hprime_db[NGLL];
    for(int i = 0; i < NGLL; i ++) {
        lagrange_poly(knots[i],NGLL,knots.data(),poly,hprime_db);
        for(int j = 0; j < NGLL; j ++) {
            hprime[i*NGLL + j] = (Real) hprime_db[j];
            hprimeT[j*NGLL + i] = (Real) hprime_db[j];
        }
    }

    using libgll::wgll_real;

    // ND factor
    for(int igll = 0; igll < NGLLEM; igll ++) {
        int k = igll / NGLLSF, ij = igll % NGLLSF;
        int j = ij / NGLL, i = ij % NGLL;
        wgrl_elem[igll] = wgll_real[i] * wgll_real[j] * wgrl_real[k];
    }

    // copy to device if needed
    to_device();
}

} // namespace libgrl

} // namespace WaveSem3D
