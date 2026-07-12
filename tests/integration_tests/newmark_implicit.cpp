// Integration test for NewmarkTimeImplicit::update — the implicit Newmark-beta
// step that solves (M + beta*dt^2*K) a_{n+1} = rhs via the spmat Krylov solvers.
//
// System: M u'' + K u = 0, with M = I and K a SPD spring-chain stiffness.
// The average-acceleration scheme (beta=1/4, gamma=1/2) is exactly energy
// conserving for a linear undamped system, so we drive many steps and check the
// total energy E = 1/2 v^T v + 1/2 u^T K u stays constant. This exercises the
// predictor/corrector and the SPD CG solve end to end.

#include "solver/timescheme/TimeScheme.hpp"
#include "solver/spmat/spmat.hpp"
#include "share/mpi/mpi.hpp"

#include <gtest/gtest.h>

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

// Effective operator A = M + beta*dt^2*K = I + c*K (SPD), c = beta*dt^2.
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

Real energy(const std::vector<Real>& u, const std::vector<Real>& v) {
    const int n = (int)u.size();
    std::vector<Real> Ku(n);
    apply_K(u, Ku);
    double e = 0.0;
    for(int i = 0; i < n; ++i) e += 0.5*(double)v[i]*v[i] + 0.5*(double)u[i]*Ku[i];
    return (Real)e;
}

} // namespace

TEST(NewmarkImplicit, ConservesEnergyUndamped) {
    const int n = 12;
    const Real beta = 0.25, gamma = 0.5;   // average acceleration -> energy conserving
    const Real dt = 0.05;
    const int nsteps = 400;
    const Real c = beta * dt * dt;

    EffectiveOp A(n, c);
    NewmarkTimeImplicit nk(n, beta, gamma);

    // initial state: a displacement bump, zero velocity, consistent a0 = -K u0.
    std::vector<Real> u0(n, 0), Ku0(n);
    for(int i = 0; i < n; ++i) u0[i] = (Real)std::sin(M_PI * (i+1) / (n+1));
    apply_K(u0, Ku0);
    for(int i = 0; i < n; ++i) {
        nk.u(i) = u0[i];
        nk.v(i) = 0;
        nk.a(i) = -Ku0[i];   // M a0 = f0 - K u0, f0 = 0
    }

    const Real E0 = energy(u0, std::vector<Real>(n, 0));
    ASSERT_GT(E0, 0);

    std::vector<Real> u_pred(n), rhs(n), Kup(n);
    Real max_rel_dev = 0;

    for(int step = 0; step < nsteps; ++step) {
        // Assemble rhs = f_{n+1} - K u_pred  (f = 0). u_pred uses the current
        // (pre-update) state, matching the predictor applied inside update().
        for(int i = 0; i < n; ++i)
            u_pred[i] = nk.u(i) + dt*nk.v(i) + dt*dt*(Real(0.5)-beta)*nk.a(i);
        apply_K(u_pred, Kup);
        for(int i = 0; i < n; ++i) rhs[i] = -Kup[i];

        const int iters = nk.update(A, View<const Real,1>(rhs.data(), n), dt);
        EXPECT_GT(iters, 0);
        EXPECT_LE(iters, n + 1);

        std::vector<Real> u(n), v(n);
        for(int i = 0; i < n; ++i) { u[i] = nk.u(i); v[i] = nk.v(i); }
        const Real E = energy(u, v);
        max_rel_dev = std::max(max_rel_dev, (Real)std::abs((E - E0) / E0));
    }

    // Trapezoidal Newmark conserves energy exactly in real arithmetic; allow
    // for float round-off accumulated over the CG solves and the time loop.
    EXPECT_LT(max_rel_dev, 1e-3);
}

TEST(NewmarkImplicit, MovesStateForward) {
    // Sanity: with a nonzero initial displacement the state must actually evolve.
    const int n = 8;
    const Real beta = 0.25, gamma = 0.5, dt = 0.1;
    EffectiveOp A(n, beta*dt*dt);
    NewmarkTimeImplicit nk(n, beta, gamma);

    std::vector<Real> u0(n), Ku0(n);
    for(int i = 0; i < n; ++i) u0[i] = (Real)(i + 1);
    apply_K(u0, Ku0);
    for(int i = 0; i < n; ++i) { nk.u(i) = u0[i]; nk.v(i) = 0; nk.a(i) = -Ku0[i]; }

    std::vector<Real> u_pred(n), rhs(n), Kup(n);
    for(int i = 0; i < n; ++i)
        u_pred[i] = nk.u(i) + dt*nk.v(i) + dt*dt*(Real(0.5)-beta)*nk.a(i);
    apply_K(u_pred, Kup);
    for(int i = 0; i < n; ++i) rhs[i] = -Kup[i];
    nk.update(A, View<const Real,1>(rhs.data(), n), dt);

    Real moved = 0;
    for(int i = 0; i < n; ++i) moved += std::abs(nk.u(i) - u0[i]);
    EXPECT_GT(moved, 0);
}

int main(int argc, char** argv) {
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
