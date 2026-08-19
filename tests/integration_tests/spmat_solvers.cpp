// Integration tests for the Krylov solvers (CG / GMRES) built on
// WaveSem3D::SpMatOpBase. A small dense operator provides Adotx; the base
// class supplies parallel_dot and the solvers. These exercise the host path;
// the device path shares the same control flow through the BLAS-1 dispatch.

#include "solver/spmat/spmat.hpp"
#include "share/mpi/mpi.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

using namespace WaveSem3D;

namespace {

// Dense n x n operator, matrix stored row-major in host memory.
struct DenseOp : SpMatOpBase {
    std::vector<Real> A;
    DenseOp(int n, std::vector<Real> a, bool sym) : A(std::move(a)) {
        nrows = n;
        ncols = n;
        is_symmetric_ = sym;
        // inv_count_ left empty -> parallel_dot uses unit weights (single rank).
    }
    virtual void Adotx(View<const Real,1> x, View<Real,1> y) const override {
        const int64_t n = nrows;
        for(int64_t i = 0; i < n; ++i) {
            double s = 0.0;
            for(int64_t j = 0; j < n; ++j) s += (double)A[i*n+j] * x(j);
            y(i) = (Real)s;
        }
    }
};

// relative residual ||b - A x|| / ||b||
Real rel_residual(const DenseOp& op, const std::vector<Real>& b, std::vector<Real>& x) {
    const int n = op.nrows;
    std::vector<Real> Ax(n);
    op.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(Ax.data(), n));
    double rn = 0.0, bn = 0.0;
    for(int i = 0; i < n; ++i) {
        const double r = (double)b[i] - Ax[i];
        rn += r*r;
        bn += (double)b[i]*b[i];
    }
    return (Real)std::sqrt(rn / bn);
}

// DenseOp holds a DataManager and so is non-copyable/non-movable; build the
// matrix data with these helpers and construct the operator in place.

// SPD: symmetric tridiagonal (2.1, -1) — diagonally dominant, well conditioned.
std::vector<Real> spd_matrix(int n) {
    std::vector<Real> A(n*n, 0);
    for(int i = 0; i < n; ++i) {
        A[i*n+i] = 2.1;
        if(i > 0)     A[i*n+i-1] = -1.0;
        if(i < n-1)   A[i*n+i+1] = -1.0;
    }
    return A;
}

// Non-symmetric: SPD tridiagonal + an extra upper off-diagonal (advection-like).
std::vector<Real> nonsym_matrix(int n) {
    std::vector<Real> A = spd_matrix(n);
    for(int i = 0; i < n-1; ++i) A[i*n+i+1] += 0.7;
    return A;
}

std::vector<Real> make_rhs(int n) {
    std::vector<Real> b(n);
    for(int i = 0; i < n; ++i) b[i] = (Real)(std::sin(0.3*i) + 1.0);
    return b;
}

// float has a ~1e-6 relative-residual floor for these problems; double reaches rtol.
#ifdef USE_DOUBLE
constexpr Real kResTol = 1e-8;
#else
constexpr Real kResTol = 1e-4;
#endif

} // namespace

TEST(SpMatSolvers, CGSolvesSPD) {
    const int n = 60;
    DenseOp op(n, spd_matrix(n), true);
    const std::vector<Real> b = make_rhs(n);
    std::vector<Real> x(n, 0);

    const int iters = op.cg(View<const Real,1>(b.data(), n),
                            View<Real,1>(x.data(), n), 1e-10, 500);

    EXPECT_LT(rel_residual(op, b, x), kResTol);
    EXPECT_LE(iters, n + 1);   // CG converges in <= n steps in exact arithmetic
}

TEST(SpMatSolvers, CGHonorsZeroRHS) {
    // b = 0 with x0 = 0 must return immediately with x = 0.
    const int n = 20;
    DenseOp op(n, spd_matrix(n), true);
    const std::vector<Real> b(n, 0);
    std::vector<Real> x(n, 0);

    const int iters = op.cg(View<const Real,1>(b.data(), n),
                            View<Real,1>(x.data(), n), 1e-10, 100);
    EXPECT_EQ(iters, 0);
    for(int i = 0; i < n; ++i) EXPECT_EQ(x[i], (Real)0);
}

TEST(SpMatSolvers, GMRESSolvesNonSymmetric) {
    const int n = 60;
    DenseOp op(n, nonsym_matrix(n), false);
    const std::vector<Real> b = make_rhs(n);
    std::vector<Real> x(n, 0);

    const int iters = op.gmres(View<const Real,1>(b.data(), n),
                               View<Real,1>(x.data(), n), 1e-10, 500, 30);

    EXPECT_LT(rel_residual(op, b, x), kResTol);
    EXPECT_GT(iters, 0);
}

TEST(SpMatSolvers, GMRESSolvesSPDToo) {
    // GMRES must work on symmetric systems as well as CG does.
    const int n = 60;
    DenseOp op(n, spd_matrix(n), true);
    const std::vector<Real> b = make_rhs(n);
    std::vector<Real> x(n, 0);

    op.gmres(View<const Real,1>(b.data(), n),
             View<Real,1>(x.data(), n), 1e-10, 500, 30);

    EXPECT_LT(rel_residual(op, b, x), kResTol);
}

TEST(SpMatSolvers, ParallelDotMatchesReference) {
    const int n = 32;
    DenseOp op(n, spd_matrix(n), true);   // inv_count_ empty -> plain sum(x*y)
    std::vector<Real> x(n), y(n);
    double ref = 0.0;
    for(int i = 0; i < n; ++i) {
        x[i] = (Real)(0.5*i - 3.0);
        y[i] = (Real)std::cos(0.2*i);
        ref += (double)x[i]*y[i];
    }
    const Real got = op.parallel_dot(View<const Real,1>(x.data(), n),
                                     View<const Real,1>(y.data(), n));
    EXPECT_NEAR(got, (Real)ref, 1e-4 * (std::abs((Real)ref) + 1));
}

int main(int argc, char** argv) {
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
