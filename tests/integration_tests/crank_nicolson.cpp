// Integration test for CrankNicolsonScheme::update — the trapezoidal step that
// solves (M + dt/2 K) y_{n+1} = rhs via the spmat Krylov solvers.
//
// System: the model heat equation  du/dt = -K u  (M = I), with K a SPD
// spring-chain stiffness (tridiag(-1,2,-1), fixed-fixed). Crank-Nicolson is
// (I + dt/2 K) y_{n+1} = (I - dt/2 K) y_n, so each mode of K with eigenvalue
// lambda is amplified per step by g = (1 - dt*lambda/2)/(1 + dt*lambda/2),
// |g| < 1 for lambda > 0 and any dt > 0 (unconditional stability). We check the
// exact eigen-decay of a single mode and the unconditional energy decay of a
// mixed state under a very large dt.

#include "solver/timescheme/TimeScheme.hpp"
#include "solver/spmat/spmat.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"
#include "MemoryPool.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

using namespace WaveSem3D;

namespace {

// K = tridiag(-1, 2, -1): SPD stiffness of a fixed-fixed spring chain.
void apply_K(const std::vector<Real>& u, std::vector<Real>& out) {
    const int n = (int)u.size();
    for(int i = 0; i < n; ++i) {
        double s = 2.0 * u[i];
        if(i > 0)     s -= u[i-1];
        if(i < n-1)   s -= u[i+1];
        out[i] = (Real)s;
    }
}

// Effective Crank-Nicolson operator A = M + (dt/2) K = I + c*K (SPD), c = dt/2.
struct EffectiveOp : SpMatOpBase {
    Real c;
    EffectiveOp(int n, Real c_) : c(c_) {
        nrows = n; ncols = n; is_symmetric_ = true;
    }
    void Adotx(View<const Real,1> x, View<Real,1> y) const override {
        const int n = (int)nrows;
        for(int i = 0; i < n; ++i) {
            double kx = 2.0 * x(i);
            if(i > 0)   kx -= x(i-1);
            if(i < n-1) kx -= x(i+1);
            y(i) = x(i) + c * (Real)kx;   // (I + c K) x
        }
    }
};

// j-th eigenvector of the fixed-fixed chain: v_i = sin((i+1) j pi / (n+1)).
std::vector<Real> mode(int n, int j) {
    std::vector<Real> v(n);
    for(int i = 0; i < n; ++i) v[i] = (Real)std::sin(M_PI * (i + 1) * j / (n + 1));
    return v;
}

// its eigenvalue: lambda_j = 4 sin^2(j pi / (2(n+1))).
Real mode_eig(int n, int j) {
    const double s = std::sin(M_PI * j / (2.0 * (n + 1)));
    return (Real)(4.0 * s * s);
}

double norm2(const std::vector<Real>& v) {
    double s = 0.0;
    for(Real x : v) s += (double)x * (double)x;
    return std::sqrt(s);
}

// one CN step for du/dt = -K u (f = 0): assemble rhs = (I - c K) y_n, then solve.
int cn_step(CrankNicolsonScheme& cn, EffectiveOp& A, Real c, int n) {
    std::vector<Real> yn(n), Kyn(n), rhs(n);
    for(int i = 0; i < n; ++i) yn[i] = cn.y(i);
    apply_K(yn, Kyn);
    for(int i = 0; i < n; ++i) rhs[i] = yn[i] - c * Kyn[i];   // (I - c K) y_n
    return cn.update(A, View<const Real,1>(rhs.data(), n), (Real)1e-11, 2 * n + 5);
}

} // namespace

// A single eigenmode must decay by exactly the CN amplification factor g per
// step, i.e. ||y_N|| / ||y_0|| = |g|^N. This is exact in real arithmetic because
// the mode stays an eigenvector of A throughout, so it isolates the scheme's
// per-step amplification from any spatial error.
TEST(CrankNicolson, ModeDecayMatchesAmplification) {
    const int n = 16;
    const Real dt = 0.1;
    const int nsteps = 100;
    const int j = 2;
    const Real c = dt / 2;

    EffectiveOp A(n, c);
    CrankNicolsonScheme cn(n);

    const std::vector<Real> v = mode(n, j);
    for(int i = 0; i < n; ++i) cn.y(i) = v[i];

    const Real lambda = mode_eig(n, j);
    const double g = (1.0 - (double)c * lambda) / (1.0 + (double)c * lambda);

    for(int step = 0; step < nsteps; ++step) {
        const int iters = cn_step(cn, A, c, n);
        EXPECT_GT(iters, 0);
        EXPECT_LE(iters, 2 * n + 5);
    }

    std::vector<Real> yN(n);
    for(int i = 0; i < n; ++i) yN[i] = cn.y(i);

    const double actual   = norm2(yN) / norm2(v);
    const double expected = std::pow(std::abs(g), nsteps);
    ASSERT_GT(expected, 0.0);
    EXPECT_NEAR(actual, expected, 1e-3 * expected);
}

// Crank-Nicolson is unconditionally stable: even with a huge dt (where explicit
// Euler would blow up) the discrete energy E = 1/2 ||y||^2 must never grow and
// must decay toward zero for a source-free heat problem.
TEST(CrankNicolson, UnconditionallyStableDecay) {
    const int n = 24;
    const Real dt = 5.0;          // far beyond any explicit stability limit
    const int nsteps = 60;
    const Real c = dt / 2;

    EffectiveOp A(n, c);
    CrankNicolsonScheme cn(n);

    // mixed initial state (several modes superposed)
    for(int i = 0; i < n; ++i) {
        double x = (double)(i + 1) / (n + 1);
        cn.y(i) = (Real)(std::sin(M_PI * x) + 0.5 * std::sin(3 * M_PI * x)
                         - 0.3 * std::sin(5 * M_PI * x));
    }

    std::vector<Real> tmp(n);
    for(int i = 0; i < n; ++i) tmp[i] = cn.y(i);
    double E_prev = 0.5 * norm2(tmp) * norm2(tmp);
    const double E0 = E_prev;
    ASSERT_GT(E0, 0.0);

    for(int step = 0; step < nsteps; ++step) {
        cn_step(cn, A, c, n);

        for(int i = 0; i < n; ++i) {
            tmp[i] = cn.y(i);
            ASSERT_TRUE(std::isfinite((double)tmp[i]));
        }
        const double E = 0.5 * norm2(tmp) * norm2(tmp);
        // energy never grows (tiny slack for float round-off in the CG solve)
        EXPECT_LE(E, E_prev * (1.0 + 1e-6));
        E_prev = E;
    }

    // and it has decayed substantially toward the (zero) steady state
    EXPECT_LT(E_prev, 0.5 * E0);
}

// CrankNicolsonScheme::advance, the update a coupled solver applies to a state it owns
// (TASISolver's adjoint E, E.): E.' = b0 (E' - E) - E., then E <- E'.
namespace {
std::vector<Real> cn_vec(int n, int seed) {
    std::vector<Real> v(n);
    for(int i = 0; i < n; ++i) v[i] = Real(std::sin(0.37 * (i + 1) * (seed + 1)));
    return v;
}
} // namespace

TEST(CrankNicolson, AdvanceUpdatesRateAndState) {
    const int n = 37;
    const Real dt = 0.05;
    CrankNicolsonScheme cn;
    cn.set_params(dt);
    auto yn = cn_vec(n, 1), y = cn_vec(n, 2), yd = cn_vec(n, 3);
    const auto y0 = y, yd0 = yd;
    cn.advance(View<const Real,1>(yn.data(), n), View<Real,1>(y.data(), n),
               View<Real,1>(yd.data(), n));
    for(int i = 0; i < n; ++i) {
        EXPECT_EQ(y[i], yn[i]);
        EXPECT_NEAR(yd[i], Real(2) / dt * (yn[i] - y0[i]) - yd0[i], 1e-4);
    }
}

#ifdef WSEM_USE_GPU
// the same update by the device kernel, which only the TASI adjoint runs
TEST(CrankNicolsonDevice, AdvanceMatchesHost) {
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "TASI is not on the Metal backend";
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    const int n = 1000;
    const Real dt = 0.05;
    CrankNicolsonScheme cn;
    cn.set_params(dt);
    auto yn = cn_vec(n, 4), y = cn_vec(n, 5), yd = cn_vec(n, 6);

    gpu::initialize(true);
    MemoryPool pool;
    auto d_yn = pool.addDevice<Real>("cn/yn", n), d_y = pool.addDevice<Real>("cn/y", n);
    auto d_yd = pool.addDevice<Real>("cn/yd", n);
    detail::deep_copy(d_yn, View<const Real,1>(yn.data(), n));
    detail::deep_copy(d_y, View<const Real,1>(y.data(), n));
    detail::deep_copy(d_yd, View<const Real,1>(yd.data(), n));
    cn.advance(d_yn, d_y, d_yd);
    gpu::sync_compute_stream();
    std::vector<Real> g_y(n), g_yd(n);
    detail::deep_copy(View<Real,1>(g_y.data(), n), d_y);
    detail::deep_copy(View<Real,1>(g_yd.data(), n), d_yd);
    gpu::GPU_MODE = false;

    cn.advance(View<const Real,1>(yn.data(), n), View<Real,1>(y.data(), n),
               View<Real,1>(yd.data(), n));
    for(int i = 0; i < n; ++i) {
        EXPECT_EQ(g_y[i], y[i]) << "state at " << i;
        EXPECT_NEAR(g_yd[i], yd[i], 1e-5 * std::max<Real>(1, std::abs(yd[i]))) << "rate at " << i;
    }
}
#endif

int main(int argc, char** argv) {
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
