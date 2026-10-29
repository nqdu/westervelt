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
#ifdef WSEM_USE_LAPACKE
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
#ifdef WSEM_USE_LAPACKE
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
 * @brief Legendre polynomial P_n(x) and its derivative, by the standard
 *        three-term recurrence
 *
 * @param n degree
 * @param x evaluation point
 * @param p output P_n(x)
 * @param dp output P_n'(x)
 */
static void
legendre_and_deriv(size_t n, double x, double &p, double &dp) {
    if(n == 0) { p = 1.; dp = 0.; return; }

    double p0 = 1., p1 = x;      // P_{k-1}, P_k
    double dp0 = 0., dp1 = 1.;   // P'_{k-1}, P'_k
    for(size_t k = 1; k < n; k ++) {
        double p2  = ((2. * k + 1.) * x * p1 - k * p0) / (k + 1.);
        double dp2 = dp0 + (2. * k + 1.) * p1;
        p0 = p1; p1 = p2;
        dp0 = dp1; dp1 = dp2;
    }
    p = p1; dp = dp1;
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
 * @brief compute gauss radau legendre knots and weights on [-1,1]
 *
 * The rule has `length` points, the first of which is pinned to the left end
 * x = -1, and is exact for polynomials up to degree 2*length-2.
 *
 * @param xgrl output array for knots, shape(length), ascending with xgrl[0] = -1
 * @param wgrl output array for weights, shape(length)
 * @param length size of xgrl
 */
void gauss_radau_legendre(double *xgrl,double *wgrl,size_t length)
{
    if(length <  2) {
        printf("length should be >= 2\n");
        exit(1);
    }

    // Legendre recurrence coefficients: alpha_i = 0 and, in the orthonormal
    // normalisation, beta_i = (i+1) / sqrt((2i+1)(2i+3)); the corresponding
    // monic coefficient is beta_i^2.
    const size_t n = length;
    std::vector<double> alpha(n,0.), beta(n-1,0.);
    for(size_t i = 0; i + 1 < n; i ++) {
        beta[i] = (i + 1.) / std::sqrt((2. * i + 1.) * (2. * i + 3.));
    }

    // Golub's Radau modification: replacing the last diagonal entry by
    //   alpha_{n-1} = r - beta_{n-2}^2 * p_{n-2}(r) / p_{n-1}(r)
    // forces the eigenvalue r = -1 into the spectrum of J, where p_k are the
    // monic Legendre polynomials, obtained from p_{k+1} = x p_k - beta_{k-1}^2 p_{k-1}.
    const double r = -1.;
    {
        double pm1 = 0., pk = 1.; // p_{-1}, p_0
        for(size_t k = 0; k + 1 < n; k ++) {
            const double bsq = (k == 0) ? 0. : beta[k-1] * beta[k-1];
            const double pnext = r * pk - bsq * pm1;
            pm1 = pk; pk = pnext;
        }
        // pk = p_{n-1}(r), pm1 = p_{n-2}(r)
        alpha[n-1] = r - beta[n-2] * beta[n-2] * pm1 / pk;
    }

    // the weight function is w(x) = 1 on [-1,1], so mu0 = \int_{-1}^{1} dx = 2
    const double mu0 = 2.;
    golub_welsch(alpha.data(), beta.data(), xgrl, wgrl, mu0, n);

    // the pinned node is exact by construction, and the weights from
    // golub-welsch are not accurate enough, so we recompute them from
    //   w_0 = 2 / n^2 ,  w_i = 1 / [(1 - x_i) P'_{n-1}(x_i)^2]
    xgrl[0] = r;
    wgrl[0] = 2. / (double)(n * n);
    for(size_t i = 1; i < n; i ++) {
        double p,dp;
        legendre_and_deriv(n - 1, xgrl[i], p, dp);
        wgrl[i] = 1. / ((1. - xgrl[i]) * dp * dp);
    }
}

void initialize()
{
    // compute GRL nodes and weights
    gauss_radau_legendre(knots.data(), wgrl.data(), NGLL);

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

    using libgll::wgll;

    // ND factor
    for(int igll = 0; igll < NGLLEM; igll ++) {
        int k = igll / NGLLSF, ij = igll % NGLLSF;
        int j = ij / NGLL, i = ij % NGLL;
        wgrl_elem[igll] = (Real)(wgll[i] * wgll[j] * wgrl[k]);
    }

    // copy to device if needed
    to_device();
}

} // namespace libgrl

} // namespace WaveSem3D
