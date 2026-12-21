// Integration tests for the block-Jacobi preconditioned GMRES of heat.pdf
// section 6.4. The monolithic TASI matrix is emulated with a small dense 3-block
// system that reproduces what makes the real one hard: non-symmetric coupling
// blocks, and diagonal blocks whose scales differ by orders of magnitude.

#include "solver/spmat/preconditioner.hpp"
#include "share/mpi/mpi.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

using namespace WaveSem3D;

namespace {

// Dense n x n operator, row-major. Mirrors the helper in spmat_solvers.cpp.
struct DenseOp : SpMatOpBase {
    std::vector<Real> A;
    DenseOp(int n, std::vector<Real> a, bool sym) : A(std::move(a)) {
        nrows = n; ncols = n; is_symmetric_ = sym;
    }
    void Adotx(View<const Real,1> x, View<Real,1> y) const override {
        const int64_t n = nrows;
        for(int64_t i = 0; i < n; ++i) {
            double s = 0.0;
            for(int64_t j = 0; j < n; ++j) s += (double)A[i*n+j] * x(j);
            y(i) = (Real)s;
        }
    }
};

// SPD tridiagonal, scaled: stands in for one diagonal block a0*M + K. `scale`
// makes the three blocks differ in magnitude the way U, X and Theta do.
std::vector<Real> spd_block(int n, Real scale) {
    std::vector<Real> A(n*n, 0);
    for(int i = 0; i < n; ++i) {
        A[i*n+i] = 2.5 * scale;
        if(i > 0)   A[i*n+i-1] = -1.0 * scale;
        if(i < n-1) A[i*n+i+1] = -1.0 * scale;
    }
    return A;
}

// The monolithic operator: three SPD diagonal blocks plus non-symmetric
// off-diagonal coupling, i.e. the shape of heat.pdf (43).
struct MonolithicOp : SpMatOpBase {
    std::vector<Real> A;
    int nb;                       // size of each block
    MonolithicOp(int nb_in, const std::vector<Real> &b0,
                 const std::vector<Real> &b1, const std::vector<Real> &b2,
                 Real coupling)
        : A((size_t)(3*nb_in)*(3*nb_in), 0), nb(nb_in)
    {
        const int n = 3 * nb;
        nrows = n; ncols = n; is_symmetric_ = false;
        auto put = [&](int r0, int c0, const std::vector<Real> &blk) {
            for(int i = 0; i < nb; ++i)
                for(int j = 0; j < nb; ++j)
                    A[(size_t)(r0+i)*n + (c0+j)] = blk[(size_t)i*nb + j];
        };
        put(0,      0,      b0);
        put(nb,     nb,     b1);
        put(2*nb,   2*nb,   b2);

        // deliberately unsymmetric coupling: block (0,1) and (1,0) differ in
        // sign, as Q_uchi and -Q_uchi^T do in heat.pdf (43)
        for(int i = 0; i < nb; ++i) {
            A[(size_t)(i)*n + (nb + i)]        =  coupling;
            A[(size_t)(nb + i)*n + i]          = -coupling;
            A[(size_t)(i)*n + (2*nb + i)]      = -coupling * 0.5;
            A[(size_t)(2*nb + i)*n + i]        =  coupling * 0.3;
            A[(size_t)(nb + i)*n + (2*nb + i)] =  coupling * 0.4;
            A[(size_t)(2*nb + i)*n + (nb + i)] = -coupling * 0.2;
        }
    }
    void Adotx(View<const Real,1> x, View<Real,1> y) const override {
        const int64_t n = nrows;
        for(int64_t i = 0; i < n; ++i) {
            double s = 0.0;
            for(int64_t j = 0; j < n; ++j) s += (double)A[i*n+j] * x(j);
            y(i) = (Real)s;
        }
    }
};

Real rel_residual(const SpMatOpBase &op, const std::vector<Real> &b,
                  const std::vector<Real> &x) {
    const int64_t n = op.nrows;
    std::vector<Real> Ax(n);
    op.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(Ax.data(), n));
    double rn = 0.0, bn = 0.0;
    for(int64_t i = 0; i < n; ++i) {
        const double r = (double)b[i] - Ax[i];
        rn += r*r; bn += (double)b[i]*b[i];
    }
    return (Real)std::sqrt(rn / bn);
}

constexpr Real kTol = sizeof(Real) == 4 ? 2e-4 : 1e-9;

struct Fixture {
    static constexpr int nb = 24;
    DenseOp b0{nb, spd_block(nb, 1.0),    true};
    DenseOp b1{nb, spd_block(nb, 1.0e3),  true};   // scales spread over 6 decades,
    DenseOp b2{nb, spd_block(nb, 1.0e-3), true};   // as U / X / Theta do
    MonolithicOp A{nb, spd_block(nb, 1.0), spd_block(nb, 1.0e3),
                   spd_block(nb, 1.0e-3), 0.9};
    std::vector<Real> b = make_rhs();
    static std::vector<Real> make_rhs() {
        std::vector<Real> v(3*nb);
        for(size_t i = 0; i < v.size(); ++i) v[i] = std::sin(0.3 * (Real)i) + 0.5;
        return v;
    }
};

} // namespace


// The preconditioned solve must reach the requested tolerance on the ORIGINAL
// system -- that is the whole point of right preconditioning.
TEST(BlockJacobi, PreconditionedGmresSolvesTheSystem)
{
    Fixture f;
    BlockJacobiPrec M({&f.b0, &f.b1, &f.b2}, 1e-8, 500);
    ASSERT_EQ(M.size(), f.A.ncols);

    std::vector<Real> x(f.A.ncols, 0);
    gmres_preconditioned(f.A, M, View<const Real,1>(f.b.data(), f.b.size()),
                         View<Real,1>(x.data(), x.size()), 1e-8, 2000, 40);

    EXPECT_LT(rel_residual(f.A, f.b, x), kTol);
}

// ... and must agree with the unpreconditioned solve, which is the independent
// check that the preconditioner is not quietly solving a different problem.
TEST(BlockJacobi, AgreesWithUnpreconditionedSolve)
{
    Fixture f;
    std::vector<Real> x_plain(f.A.ncols, 0);
    f.A.gmres(View<const Real,1>(f.b.data(), f.b.size()),
              View<Real,1>(x_plain.data(), x_plain.size()), 1e-9, 5000, 60);

    BlockJacobiPrec M({&f.b0, &f.b1, &f.b2}, 1e-10, 500);
    std::vector<Real> x_prec(f.A.ncols, 0);
    gmres_preconditioned(f.A, M, View<const Real,1>(f.b.data(), f.b.size()),
                         View<Real,1>(x_prec.data(), x_prec.size()), 1e-9, 2000, 40);

    for(size_t i = 0; i < x_prec.size(); ++i) {
        const Real s = std::max<Real>(1.0, std::abs(x_plain[i]));
        EXPECT_NEAR(x_prec[i], x_plain[i], 1e-3 * s) << "component " << i;
    }
}

// The reason the preconditioner exists: on a badly scaled coupled system it must
// cut the outer iteration count substantially, not merely reproduce the answer.
TEST(BlockJacobi, CutsOuterIterationCount)
{
    Fixture f;
    std::vector<Real> x_plain(f.A.ncols, 0);
    const int it_plain = f.A.gmres(View<const Real,1>(f.b.data(), f.b.size()),
                                   View<Real,1>(x_plain.data(), x_plain.size()),
                                   1e-6, 5000, 40);

    BlockJacobiPrec M({&f.b0, &f.b1, &f.b2}, 1e-8, 500);
    std::vector<Real> x_prec(f.A.ncols, 0);
    const int it_prec = gmres_preconditioned(f.A, M,
                                             View<const Real,1>(f.b.data(), f.b.size()),
                                             View<Real,1>(x_prec.data(), x_prec.size()),
                                             1e-6, 2000, 40);

    EXPECT_LT(it_prec, it_plain)
        << "preconditioned " << it_prec << " vs plain " << it_plain;
}

// A warm start must be honoured: re-solving from a converged x has to cost
// (next to) nothing. Time stepping relies on this. gmres_preconditioned() is
// flexible GMRES, so the x it returns meets the tolerance on the TRUE residual,
// and the re-solve finds nothing left to do.
TEST(BlockJacobi, WarmStartIsHonoured)
{
    constexpr Real kLoose = 1e-4;

    Fixture f;
    BlockJacobiPrec M({&f.b0, &f.b1, &f.b2}, 1e-8, 500);

    std::vector<Real> x(f.A.ncols, 0);
    const int it_cold = gmres_preconditioned(f.A, M,
                                             View<const Real,1>(f.b.data(), f.b.size()),
                                             View<Real,1>(x.data(), x.size()),
                                             kLoose, 2000, 40);
    ASSERT_GT(it_cold, 4) << "cold solve was already trivial; the test proves nothing";
    const Real res_cold = rel_residual(f.A, f.b, x);
    ASSERT_LT(res_cold, kLoose * 1.5);

    const int it_warm = gmres_preconditioned(f.A, M,
                                             View<const Real,1>(f.b.data(), f.b.size()),
                                             View<Real,1>(x.data(), x.size()),
                                             kLoose, 2000, 40);

    EXPECT_LE(it_warm, 1) << "warm start took " << it_warm
                          << " iterations, cold start took " << it_cold;
    // and it must not undo the convergence it started from
    EXPECT_LE(rel_residual(f.A, f.b, x), res_cold * 2 + kLoose);
}

// An inexact preconditioner -- inner solves far looser than the outer tolerance,
// so that M^-1 is not even close to a fixed linear operator -- must still give a
// TRUE residual within the outer tolerance. Plain GMRES on A*M^-1 fails this: it
// rebuilds x with one more inner solve, and is left near the inner tolerance.
TEST(BlockJacobi, LooseInnerSolvesStillMeetTheOuterTolerance)
{
    constexpr Real kOuter = sizeof(Real) == 4 ? 1e-5 : 1e-10;

    Fixture f;
    BlockJacobiPrec M({&f.b0, &f.b1, &f.b2}, 1e-2, 500);

    std::vector<Real> x(f.A.ncols, 0);
    gmres_preconditioned(f.A, M, View<const Real,1>(f.b.data(), f.b.size()),
                         View<Real,1>(x.data(), x.size()), kOuter, 2000, 40);
    ASSERT_GT(M.last_iters()[0], 1) << "inner solves were exact; the test proves nothing";

    EXPECT_LT(rel_residual(f.A, f.b, x), kOuter * 2);
}

int main(int argc, char** argv) {
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
