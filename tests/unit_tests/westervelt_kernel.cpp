// kernels::westervelt_solve_accel(), the nodal step of docs/theory/Westervelt.pdf
// (47)-(50): explicit Newmark (beta_N = 0, gamma_N = 1/2) and RK.

#include "gtest/gtest.h"

#include "kernels/westervelt.hpp"
#include "kernels/utils.hpp"
#include "numerical.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace WaveSem3D;

namespace {

struct Nodes {
    std::vector<Real> r, minv, d, P, v;
    explicit Nodes(int n) : r(n), minv(n), d(n), P(n), v(n) {}
    int size() const { return (int)r.size(); }
};

// m = 1/rmassinv in [0.5, 2], |d P| and |d h v| up to 20 % of m, r of both signs
Nodes random_nodes(int n, double dscale, unsigned seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(-1., 1.);
    Nodes x(n);
    for(int i = 0; i < n; i ++) {
        const double m = 1.25 + 0.75 * u(gen);
        x.minv[i] = (Real)(1. / m);
        x.P[i] = (Real)u(gen);
        x.v[i] = (Real)(3. * u(gen));
        x.r[i] = (Real)(2. * u(gen));
        x.d[i] = (Real)(dscale * m * u(gen));
    }
    return x;
}

int solve(Nodes &x, std::vector<Real> &A, Real h, bool rk)
{
    const int n = x.size();
    A = x.r;
    std::vector<int> scratch(1, 0);
    return kernels::westervelt_solve_accel(
        View<Real,1>(A.data(), n), View<const Real,1>(x.minv.data(), n),
        View<const Real,1>(x.d.data(), n), View<const Real,1>(x.P.data(), n),
        View<const Real,1>(x.v.data(), n), h, rk, View<int,1>(scratch.data(), 1), false);
}

// the residual of one node, in double: d^2(P^2)/dt^2 as the second difference
// [P^2_{n+2} - 2 P^2_{n+1} + P^2_n]/h^2 with P_{n+2} = P + h (v + h A), P_n = P - h v
// (v = (P_{n+1} - P_n)/h, the Newmark predictor), written out rather than through
// the kernel's closed form; and its Jacobian by a central difference
double residual(double A, double m, double d, double P, double v, double r, double h)
{
    const double pp = P + h * (v + h * A), pm = P - h * v;
    return m * A - r - d * (pp * pp - 2. * P * P + pm * pm) / (h * h);
}
double jacobian(double A, double m, double d, double P, double v, double h)
{
    const double eps = 1e-7 * (1. + std::abs(A));
    return (residual(A + eps, m, d, P, v, 0., h) -
            residual(A - eps, m, d, P, v, 0., h)) / (2. * eps);
}

}  // namespace

TEST(WesterveltKernel, LinearLimitIsTheMassInverseBitForBit)
{
    // d = 0 must be apply_massinv() itself, so that beta = 0 reproduces the linear
    // acoustic solver exactly
    for(int k = 0; k < 2; k ++) {
        const bool rk = (k == 1);
        Nodes x = random_nodes(1000, 0., 7);
        std::vector<Real> A, ref = x.r;
        ASSERT_EQ(solve(x, A, (Real)0.01, rk), 0);
        kernels::apply_massinv(View<Real,1>(ref.data(), ref.size()),
                               View<const Real,1>(x.minv.data(), x.minv.size()), false);
        EXPECT_EQ(std::memcmp(A.data(), ref.data(), A.size() * sizeof(Real)), 0) << "rk = " << rk;
    }
}

TEST(WesterveltKernel, NewmarkRootSolvesTheResidualAndMatchesNewton)
{
    // against Newton in double, started from the linear r/m, on the residual written
    // with the second difference of P^2 itself; both signs of r and of d (beta of
    // either sign), and a range of nonlinearity
    const double h = 0.05;
    const double tol = 50. * std::numeric_limits<Real>::epsilon();
    for(double dscale : {1e-4, 1e-2, 0.1}) {
        Nodes x = random_nodes(2000, dscale, 11);
        std::vector<Real> A;
        ASSERT_EQ(solve(x, A, (Real)h, false), 0) << "dscale = " << dscale;

        int npos = 0, nneg = 0;
        for(int i = 0; i < x.size(); i ++) {
            const double m = 1. / (double)x.minv[i], d = x.d[i], P = x.P[i], v = x.v[i], r = x.r[i];
            double An = r / m;
            for(int k = 0; k < 50; k ++) {
                const double dA = -residual(An, m, d, P, v, r, h) / jacobian(An, m, d, P, v, h);
                An += dA;
                if(std::abs(dA) <= 1e-14 * (1. + std::abs(An))) break;
            }
            ASSERT_LT(std::abs(residual(An, m, d, P, v, r, h)), 1e-10 * (1. + std::abs(r)));
            EXPECT_NEAR((double)A[i], An, tol * (1. + std::abs(An))) << "node " << i;

            // the kernel's root is the one with a positive Jacobian
            EXPECT_GT(jacobian(A[i], m, d, P, v, h), 0.);
            (r > 0 ? npos : nneg) ++;
        }
        EXPECT_GT(npos, 100);
        EXPECT_GT(nneg, 100);
    }
}

TEST(WesterveltKernel, RootTendsToTheLinearStepAsDVanishes)
{
    // no special case near d = 0: the root is continuous, A - r/m = O(d)
    Nodes x = random_nodes(200, 0., 3);
    std::vector<Real> A0;
    solve(x, A0, (Real)0.05, false);
    double prev = std::numeric_limits<double>::max();
    for(double eps : {1e-1, 1e-2, 1e-3}) {
        Nodes y = x;
        for(int i = 0; i < y.size(); i ++) y.d[i] = (Real)(eps / (double)y.minv[i]);
        std::vector<Real> A;
        ASSERT_EQ(solve(y, A, (Real)0.05, false), 0);
        double dev = 0.;
        for(int i = 0; i < y.size(); i ++) dev = std::max(dev, std::abs((double)A[i] - A0[i]) / (1. + std::abs((double)A0[i])));
        EXPECT_LT(dev, prev);
        EXPECT_LT(dev, 50. * eps);
        prev = dev;
    }
}

TEST(WesterveltKernel, RungeKuttaIsTheAlgebraicAcceleration)
{
    // m A - r - 2 d (v^2 + P A) = 0, the RK stage has no Newmark coupling
    Nodes x = random_nodes(1000, 0.1, 5);
    std::vector<Real> A;
    ASSERT_EQ(solve(x, A, (Real)0.05, true), 0);
    for(int i = 0; i < x.size(); i ++) {
        const double m = 1. / (double)x.minv[i], d = x.d[i], P = x.P[i], v = x.v[i], r = x.r[i];
        const double res = m * A[i] - r - 2. * d * (v * v + P * A[i]);
        EXPECT_LT(std::abs(res), 50. * std::numeric_limits<Real>::epsilon() * (1. + std::abs(r) + 2. * std::abs(d) * v * v));
    }
}

TEST(WesterveltKernel, LostMarginIsReported)
{
    // m - 2 d P <= 0 (Westervelt.pdf (26)) at two nodes, of both schemes
    Nodes x = random_nodes(10, 1e-3, 9);
    x.d[3] = (Real)1.;  x.P[3] = (Real)(1. / (double)x.minv[3]);       // m - 2dP = -m
    x.d[7] = (Real)-1.; x.P[7] = (Real)(-1. / (double)x.minv[7]);
    std::vector<Real> A;
    EXPECT_EQ(solve(x, A, (Real)0.05, false), 2);
    EXPECT_EQ(solve(x, A, (Real)0.05, true), 2);

    // a negative radicand with a positive tangent mass: Newmark only
    Nodes y = random_nodes(1, 0., 1);
    y.minv[0] = 1.; y.P[0] = 0.; y.v[0] = 0.; y.d[0] = (Real)1.; y.r[0] = (Real)-10.;
    // b = 1, disc = 1 - 2 d h^2 (r + 2 d v^2) = 1 + 20 h^2 > 0: fine ...
    EXPECT_EQ(solve(y, A, (Real)0.5, false), 0);
    y.r[0] = (Real)10.;   // ... 1 - 20 h^2 = -4 < 0: no root
    EXPECT_EQ(solve(y, A, (Real)0.5, false), 1);
}

TEST(WesterveltKernel, AdjointStepAgainstTheTangentOfTheForwardStep)
{
    // Dot-product test of one nodal step. The forward step maps the force r to
    // A(r); its tangent is dA/dr = 1/J, J = b + 2aA = sqrt(Delta_i) of (50) at the
    // IMPLEMENTED root (checked here by differencing the kernel itself). The 'A' run
    // solves lambda.. = r_lambda / (m - 2 d P), the transpose of the continuous
    // tangent mass (60) (the kernel with is_rk and v = 0). The two agree up to
    //     J - (m - 2 d P) = -2 d (h v + h^2 A),
    // the O(h) floor the continuous adjoint leaves in the nonlinear part, which
    // <y, (dA/dr) x> - <(adjoint) y, x> must reproduce, vanishing
    // linearly in h.
    {
        double prev = -1.;
        for(double h : {0.04, 0.02, 0.01}) {
            Nodes x = random_nodes(500, 0.05, 21);
            std::vector<Real> A;
            ASSERT_EQ(solve(x, A, (Real)h, false), 0);

            // the adjoint step on a random load y
            std::mt19937 gen(5);
            std::uniform_real_distribution<double> u(-1., 1.);
            Nodes y = x;
            for(int i = 0; i < y.size(); i ++) { y.r[i] = (Real)u(gen); y.v[i] = 0; }
            std::vector<Real> L;
            ASSERT_EQ(solve(y, L, (Real)h, true), 0);

            double fwd = 0., adj = 0., floor = 0., scale = 0.;
            for(int i = 0; i < x.size(); i ++) {
                const double m = 1. / (double)x.minv[i], d = x.d[i], P = x.P[i], v = x.v[i];
                const double J = m - 2. * d * (P + h * v) - 2. * d * h * h * A[i];

                // dA/dr of the kernel, by a central difference in r
                Nodes xp = x, xm = x;
                const double dr = 1e-2 * (1. + std::abs((double)x.r[i]));
                xp.r[i] += (Real)dr; xm.r[i] -= (Real)dr;
                std::vector<Real> Ap, Am;
                solve(xp, Ap, (Real)h, false);
                solve(xm, Am, (Real)h, false);
                const double dAdr = ((double)Ap[i] - Am[i]) / (2. * dr);
                EXPECT_NEAR(dAdr, 1. / J, 2e-3 / J) << "node " << i;

                // <y, T x> with x = unit load at node i vs <T^* y, x>
                const double xi = 1.;
                fwd += (double)y.r[i] * (xi / J);
                adj += (double)L[i] * xi;
                EXPECT_NEAR((double)L[i], (double)y.r[i] / (m - 2. * d * P),
                            1e-5 * std::abs((double)L[i]) + 1e-12);
                floor += (double)y.r[i] * xi * (1. / J - 1. / (m - 2. * d * P));
                scale += std::abs((double)y.r[i] * xi / J);
            }
            const double mismatch = fwd - adj;
            // the mismatch is exactly the O(h) floor, to float rounding
            EXPECT_NEAR(mismatch, floor, 1e-4 * scale) << "h = " << h;
            const double rel = std::abs(mismatch) / scale;
            if(prev > 0.) {
                // halving h halves it (first order), within the noise of the random signs
                EXPECT_LT(rel, 0.75 * prev) << "h = " << h;
            }
            prev = rel;
            std::printf("dot-product test h %.3f: |<y,Tx> - <T*y,x>| / sum|.| = %.3e\n", h, rel);
        }
    }
}
