// Integration tests for the monolithic TASI operator of heat.pdf (47), and its
// transpose (the SIMU_TYPE 'A' step matrix).
//
// The diagonal blocks are synthetic (their own correctness is not the subject
// here -- see integration_block_jacobi), while the coupling blocks are the real
// kernels on a real one-element geometry. What is under test is the ASSEMBLY:
// that each coupling term lands in the right block row, with the sign and the
// step factors heat.pdf (47) gives it.
//
// The checks are structural transpose identities rather than comparisons against
// numbers this same code produced, so they cannot pass by construction:
// heat.pdf's matrix relates block (3,1) to block (1,3), and block (2,1) to block
// (1,2), by a known factor. Rebuilding either side with the kernels would be
// circular; deriving one block from the other through the operator is not.

#include "solver/TASI/TASI.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"
#include "MemoryPool.hpp"
#include "kernels/utils.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

using namespace WaveSem3D;
using namespace constants;

namespace {

// Diagonal operator: stands in for a0*M + K without pretending to be one.
struct DiagOp : SpMatOpBase {
    std::vector<Real> d;
    explicit DiagOp(std::vector<Real> dd) : d(std::move(dd)) {
        nrows = ncols = (int64_t)d.size();
        is_symmetric_ = true;
    }
    void Adotx(View<const Real,1> x, View<Real,1> y) const override {
        for(int64_t i = 0; i < nrows; ++i) y(i) = d[i] * x(i);
    }
};

std::vector<Real> ramp(int64_t n, Real base) {
    std::vector<Real> v(n);
    for(int64_t i = 0; i < n; ++i) v[i] = base * (1.0 + 0.01 * (Real)i);
    return v;
}

std::vector<Real> random_vec(int64_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    std::vector<Real> v(n);
    for(auto &x : v) x = dist(rng);
    return v;
}

// One sheared element plus one of its faces. Sheared for the same reason the
// kernel tests are: a diagonal jacobian hides a transposed index.
struct Geometry {
    Mesh mesh;
    std::vector<int> conn_v;
    std::vector<Real> jacodet_v, jacomat_v;

    // The interface terms are active exactly when the mesh carries the
    // acoustic-elastic surface, so a solid-only problem is a mesh without it
    // rather than a flag on the operator.
    explicit Geometry(bool with_interface)
        : conn_v(NGLLEM), jacodet_v(NGLLEM), jacomat_v(NDIM*NDIM*NGLLEM, 0)
    {
        const Real A[NDIM][NDIM] = {{1.0, 0.3, 0.1}, {0.0, 0.8, 0.25}, {0.15, 0.0, 1.2}};
        const Real det = A[0][0]*(A[1][1]*A[2][2] - A[1][2]*A[2][1])
                       - A[0][1]*(A[1][0]*A[2][2] - A[1][2]*A[2][0])
                       + A[0][2]*(A[1][0]*A[2][1] - A[1][1]*A[2][0]);
        Real Ai[NDIM][NDIM];
        Ai[0][0] =  (A[1][1]*A[2][2] - A[1][2]*A[2][1]) / det;
        Ai[0][1] = -(A[0][1]*A[2][2] - A[0][2]*A[2][1]) / det;
        Ai[0][2] =  (A[0][1]*A[1][2] - A[0][2]*A[1][1]) / det;
        Ai[1][0] = -(A[1][0]*A[2][2] - A[1][2]*A[2][0]) / det;
        Ai[1][1] =  (A[0][0]*A[2][2] - A[0][2]*A[2][0]) / det;
        Ai[1][2] = -(A[0][0]*A[1][2] - A[0][2]*A[1][0]) / det;
        Ai[2][0] =  (A[1][0]*A[2][1] - A[1][1]*A[2][0]) / det;
        Ai[2][1] = -(A[0][0]*A[2][1] - A[0][1]*A[2][0]) / det;
        Ai[2][2] =  (A[0][0]*A[1][1] - A[0][1]*A[1][0]) / det;

        auto jm = View<Real,4>(jacomat_v.data(), 1, NDIM, NDIM, NGLLEM);
        for(int q = 0; q < NGLLEM; ++q) {
            conn_v[q] = q;
            jacodet_v[q] = det;
            for(int a = 0; a < NDIM; ++a)
                for(int i = 0; i < NDIM; ++i) jm(0, a, i, q) = Ai[a][i];
        }

        mesh.ndof    = NGLLEM;
        mesh.nelmnts = 1;
        mesh.conn    = View<int,2>(conn_v.data(), 1, NGLLEM);
        mesh.jacodet = View<Real,2>(jacodet_v.data(), 1, NGLLEM);
        mesh.jacomat = View<Real,4>(jacomat_v.data(), 1, NDIM, NDIM, NGLLEM);
        // GPU_MODE is false here, so the device mirrors alias the host arrays
        mesh.d_conn    = mesh.conn;
        mesh.d_jacodet = mesh.jacodet;
        mesh.d_jacomat = mesh.jacomat;

        // A real coupling surface on the mesh: the operator resolves the face
        // geometry through mesh.coupling_surfaces rather than holding a copy, so
        // the test has to provide it the same way the mesher does.
        if(!with_interface) return;

        mesh.coupling_surfaces.insert(
            {TASICouplingData::coupling_surface(), CouplingFaces()});
        auto &cf = mesh.coupling_surfaces.at(TASICouplingData::coupling_surface());
        cf.initialize(1);

        // the xi = 0 face. Both sides get the same (element, GLL) pairs: with one
        // element they are the same nodes. TwoElementGeometry below is the
        // fixture where the two sides differ.
        int c = 0;
        for(int k = 0; k < NGLL; ++k)
        for(int j = 0; j < NGLL; ++j) {
            const int igll = 0 + NGLL * (j + NGLL * k);
            cf.gll_nodes1(0, c) = igll;
            cf.gll_nodes2(0, c) = igll;
            ++c;
        }
        cf.face_ielem1(0) = 0;
        cf.face_ielem2(0) = 0;

        const Real n[NDIM] = {0.6, -0.48, 0.64};
        for(int q = 0; q < NGLLSF; ++q) {
            cf.jacoSFw(0, q) = 0.5 + 0.02 * q;
            for(int i = 0; i < NDIM; ++i) cf.norm(0, q, i) = n[i];
        }
        cf.to_device();   // aliases the host arrays while GPU_MODE is false
    }
};

constexpr Real kTol = sizeof(Real) == 4 ? 5e-4 : 1e-10;

constexpr Real kA0 = 3.7, kB0 = 1.9, kT0 = 290.0;   // a0, b0 = 2/dt, T0

struct Problem {
    Geometry g;
    // the material arrays the operator reads; the element is region-local
    // ispec 0 and mesh ielem 0 at once, so every array has one row
    std::vector<Real> alpha   = std::vector<Real>(NGLLEM, 0.0);
    std::vector<Real> kappa_s = std::vector<Real>(NGLLEM, 0.0);
    std::vector<Real> kappa_f = std::vector<Real>(NGLLEM, 0.0);
    std::vector<Real> rho_f   = std::vector<Real>(NGLLEM, 0.0);

    DiagOp Auu{ramp(NGLLEM * NDIM, 5.0)};
    DiagOp Axx{ramp(NGLLEM, 3.0)};
    DiagOp Att{ramp(NGLLEM, 7.0)};

    explicit Problem(bool with_interface) : g(with_interface) {
        for(int q = 0; q < NGLLEM; ++q) {
            alpha[q]   = 0.3 + 0.02 * (q % 7);
            kappa_s[q] = 1.0 + 0.3 * (q % 7);
            kappa_f[q] = 2.0 + 0.1 * (q % 5);
            rho_f[q]   = 0.8 + 0.05 * (q % 3);
        }
    }

    TASICouplingData data(bool /*with_interface*/) {
        TASICouplingData d;
        d.mesh = &g.mesh;
        d.alpha_T     = View<const Real,2>(alpha.data(), 1, NGLLEM);
        d.kappa_solid = View<const Real,2>(kappa_s.data(), 1, NGLLEM);
        d.solid_start = 0; d.solid_count = 1; d.solid_offset = 0;
        d.fluid_start = 0; d.fluid_count = 1; d.fluid_offset = 0;
        // one element: every field is numbered like the mesh
        d.conn_el = d.conn_ac = d.conn_theta = g.mesh.conn;
        return d;
    }
};

// dot product of two spans of the monolithic vector
Real dot(const Real *a, const Real *b, int64_t n) {
    double s = 0;
    for(int64_t i = 0; i < n; ++i) s += (double)a[i] * b[i];
    return (Real)s;
}

} // namespace


// With every coupling view empty, the operator must reduce to its three
// independent blocks. If it does not, some term is firing when it should not.
TEST(TASIOperator, ReducesToBlockDiagonalWithoutCoupling)
{
    libgll::initialize();
    Problem p(false);

    TASICouplingData d;
    d.mesh = &p.g.mesh;          // no alpha_T, no faces
    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, d, kA0, kB0, kT0);

    ASSERT_EQ(A.ncols, p.Auu.ncols + p.Axx.ncols + p.Att.ncols);

    const auto x = random_vec(A.ncols, 5);
    std::vector<Real> y(A.ncols, 0);
    A.Adotx(View<const Real,1>(x.data(), A.ncols), View<Real,1>(y.data(), A.ncols));

    std::vector<Real> ref(A.ncols, 0);
    p.Auu.Adotx(View<const Real,1>(x.data(), p.Auu.ncols),
                View<Real,1>(ref.data(), p.Auu.ncols));
    p.Axx.Adotx(View<const Real,1>(x.data() + A.offset_x(), p.Axx.ncols),
                View<Real,1>(ref.data() + A.offset_x(), p.Axx.ncols));
    p.Att.Adotx(View<const Real,1>(x.data() + A.offset_t(), p.Att.ncols),
                View<Real,1>(ref.data() + A.offset_t(), p.Att.ncols));

    for(int64_t i = 0; i < A.ncols; ++i) EXPECT_NEAR(y[i], ref[i], kTol) << "entry " << i;
}

// heat.pdf (47) puts -Cs at block (1,3) and +b0*Hs = b0*T0*Cs^T at block (3,1).
// Since Cs^T is the transpose of Cs, the two blocks must satisfy, for any U and
// Theta,
//     Theta . (block(3,1) U)  ==  -b0*T0 * (U . (block(1,3) Theta))
// which pins both signs and the b0*T0 factor without rebuilding either block.
TEST(TASIOperator, SolidThermalBlocksAreTransposesWithNewmarkFactor)
{
    libgll::initialize();
    Problem p(false);
    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, p.data(false), kA0, kB0, kT0);

    const int64_t nu = A.size_u(), nt = A.size_t();
    const auto u  = random_vec(nu, 11);
    const auto th = random_vec(nt, 22);

    // y1 = A [u; 0; 0], read the thermal row -> block(3,1) u
    std::vector<Real> x1(A.ncols, 0), y1(A.ncols, 0);
    for(int64_t i = 0; i < nu; ++i) x1[i] = u[i];
    A.Adotx(View<const Real,1>(x1.data(), A.ncols), View<Real,1>(y1.data(), A.ncols));

    // y2 = A [0; 0; th], read the solid row -> block(1,3) th
    std::vector<Real> x2(A.ncols, 0), y2(A.ncols, 0);
    for(int64_t i = 0; i < nt; ++i) x2[A.offset_t() + i] = th[i];
    A.Adotx(View<const Real,1>(x2.data(), A.ncols), View<Real,1>(y2.data(), A.ncols));

    const Real lhs = dot(th.data(), y1.data() + A.offset_t(), nt);
    const Real rhs = -kB0 * kT0 * dot(u.data(), y2.data(), nu);

    EXPECT_GT(std::abs(lhs), 1e-2) << "coupling blocks are not being exercised";
    EXPECT_NEAR(lhs, rhs, kTol * std::max<Real>(1.0, std::abs(lhs)));
}

// heat.pdf (47) puts +Bf at block (2,3) and a0*b0*D = a0*b0*T0*Bf^T at block
// (3,2), the acceleration coupling of the selected fluid heat equation, so
//     Theta . (block(3,2) X)  ==  a0*b0*T0 * (X . (block(2,3) Theta)).
TEST(TASIOperator, FluidThermalBlocksAreTransposesWithStepFactor)
{
    libgll::initialize();
    Problem p(true);
    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0);

    const int64_t nx = A.size_x(), nt = A.size_t();
    const auto chi = random_vec(nx, 12);
    const auto th  = random_vec(nt, 23);

    std::vector<Real> x1(A.ncols, 0), y1(A.ncols, 0);
    for(int64_t i = 0; i < nx; ++i) x1[A.offset_x() + i] = chi[i];
    A.Adotx(View<const Real,1>(x1.data(), A.ncols), View<Real,1>(y1.data(), A.ncols));

    std::vector<Real> x2(A.ncols, 0), y2(A.ncols, 0);
    for(int64_t i = 0; i < nt; ++i) x2[A.offset_t() + i] = th[i];
    A.Adotx(View<const Real,1>(x2.data(), A.ncols), View<Real,1>(y2.data(), A.ncols));

    const Real lhs = dot(th.data(), y1.data() + A.offset_t(), nt);
    const Real rhs = kA0 * kB0 * kT0 * dot(chi.data(), y2.data() + A.offset_x(), nx);

    EXPECT_GT(std::abs(lhs), 1e-2) << "coupling blocks are not being exercised";
    EXPECT_NEAR(lhs, rhs, kTol * std::max<Real>(1.0, std::abs(lhs)));
}

// The adjoint step matrix: with `transpose` the operator must be the exact
// transpose of the forward one, <y, A x> == <x, A^T y> for any x and y, with every
// coupling block live (solid, fluid and interface). The diagonal blocks are
// symmetric, so this pins all six off-diagonal blocks and their factors at once.
TEST(TASIOperator, TransposeFlagAppliesTheTranspose)
{
    libgll::initialize();
    Problem p(true);
    SpMatOpTASI A (&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0, false);
    SpMatOpTASI AT(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0, true);

    const int64_t n = A.ncols;
    const auto x = random_vec(n, 71);
    const auto y = random_vec(n, 72);
    std::vector<Real> Ax(n, 0), ATy(n, 0);
    A.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(Ax.data(), n));
    AT.Adotx(View<const Real,1>(y.data(), n), View<Real,1>(ATy.data(), n));

    const Real lhs = dot(y.data(), Ax.data(), n);
    const Real rhs = dot(x.data(), ATy.data(), n);
    EXPECT_NEAR(lhs, rhs, kTol * std::max<Real>(1.0, std::abs(lhs)));

    // and the transpose is not the operator itself: the coupling is non-symmetric
    std::vector<Real> Ay(n, 0);
    A.Adotx(View<const Real,1>(y.data(), n), View<Real,1>(Ay.data(), n));
    Real diff = 0;
    for(int64_t i = 0; i < n; ++i) diff = std::max<Real>(diff, std::abs(Ay[i] - ATy[i]));
    EXPECT_GT(diff, 1e-3);
}

// set_block_scale(su, sx, st) applies S A S^-1: the same as scaling the input
// blocks by 1/s, applying A, and scaling the output blocks by s -- and (1,1,1)
// restores A itself.
TEST(TASIOperator, BlockScaleIsASimilarity)
{
    libgll::initialize();
    Problem p(true);
    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0, false);

    const int64_t n = A.ncols;
    const int64_t off[4] = {0, A.offset_x(), A.offset_t(), n};
    const Real s[3] = {2.0, 0.25, 8.0};
    const auto x = random_vec(n, 81);

    std::vector<Real> xs(x), ref(n, 0), y(n, 0);
    for(int b = 0; b < 3; ++b)
        for(int64_t i = off[b]; i < off[b + 1]; ++i) xs[i] /= s[b];
    A.Adotx(View<const Real,1>(xs.data(), n), View<Real,1>(ref.data(), n));
    for(int b = 0; b < 3; ++b)
        for(int64_t i = off[b]; i < off[b + 1]; ++i) ref[i] *= s[b];

    A.set_block_scale(s[0], s[1], s[2]);
    A.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(y.data(), n));
    Real scale = 1;
    for(int64_t i = 0; i < n; ++i) scale = std::max<Real>(scale, std::abs(ref[i]));
    for(int64_t i = 0; i < n; ++i) EXPECT_NEAR(y[i], ref[i], kTol * scale) << "entry " << i;

    std::vector<Real> y1(n, 0), y0(n, 0);
    A.set_block_scale(1, 1, 1);
    A.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(y1.data(), n));
    SpMatOpTASI B(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0, false);
    B.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(y0.data(), n));
    for(int64_t i = 0; i < n; ++i) EXPECT_EQ(y1[i], y0[i]) << "entry " << i;
}

// The interface pair: block (1,2) is +a0*Q_uchi and block (2,1) is -Q_uchi^T, so
//     Chi . (block(2,1) U)  ==  -(1/a0) * (U . (block(1,2) Chi)).
TEST(TASIOperator, InterfaceBlocksAreTransposesWithNewmarkFactor)
{
    libgll::initialize();
    Problem p(true);
    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0);

    const int64_t nu = A.size_u(), nx = A.size_x();
    const auto u   = random_vec(nu, 33);
    const auto chi = random_vec(nx, 44);

    std::vector<Real> x1(A.ncols, 0), y1(A.ncols, 0);
    for(int64_t i = 0; i < nu; ++i) x1[i] = u[i];
    A.Adotx(View<const Real,1>(x1.data(), A.ncols), View<Real,1>(y1.data(), A.ncols));

    std::vector<Real> x2(A.ncols, 0), y2(A.ncols, 0);
    for(int64_t i = 0; i < nx; ++i) x2[A.offset_x() + i] = chi[i];
    A.Adotx(View<const Real,1>(x2.data(), A.ncols), View<Real,1>(y2.data(), A.ncols));

    const Real lhs = dot(chi.data(), y1.data() + A.offset_x(), nx);
    const Real rhs = -dot(u.data(), y2.data(), nu) / kA0;

    EXPECT_GT(std::abs(lhs), 1e-2) << "interface blocks are not being exercised";
    EXPECT_NEAR(lhs, rhs, kTol * std::max<Real>(1.0, std::abs(lhs)));
}

// The interface must use the mesh normal as it comes. On the acoustic-elastic
// surface side 1 is the fluid and the normal is built from side 1, so it already
// points fluid -> solid, which is heat.pdf's n. This checks the consequence
// directly: Q_uchi maps a positive potential into a force ALONG +n, so
// n . (block(1,2) chi) must carry the sign of chi rather than the opposite.
// A hidden orientation flip anywhere in the chain reverses it.
TEST(TASIOperator, InterfaceUsesTheMeshNormalOrientation)
{
    libgll::initialize();
    Problem p(true);
    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0);

    const auto &cf = p.g.mesh.coupling_surfaces.at(TASICouplingData::coupling_surface());

    // uniform positive potential
    std::vector<Real> x(A.ncols, 0), y(A.ncols, 0);
    for(int64_t i = 0; i < A.size_x(); ++i) x[A.offset_x() + i] = 1.0;
    A.Adotx(View<const Real,1>(x.data(), A.ncols), View<Real,1>(y.data(), A.ncols));

    // project the resulting solid force onto the face normal at each face node
    Real along_n = 0;
    for(int q = 0; q < NGLLSF; ++q) {
        const int ig = p.g.conn_v[cf.gll_nodes2(0, q)];
        for(int i = 0; i < NDIM; ++i) along_n += cf.norm(0, q, i) * y[ig * NDIM + i];
    }
    EXPECT_GT(along_n, 0.0)
        << "Q_uchi pushed the solid against the mesh normal; the orientation is flipped";
}

// The whole point of the assembly: GMRES with the block-Jacobi preconditioner
// built from the operator's own diagonal blocks must solve the coupled system.
TEST(TASIOperator, PreconditionedGmresSolvesTheCoupledSystem)
{
    libgll::initialize();
    Problem p(true);
    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0);

    BlockJacobiPrec M(A.diagonal_blocks(), 1e-8, 500);
    ASSERT_EQ(M.size(), A.ncols);

    const auto b = random_vec(A.ncols, 88);
    std::vector<Real> x(A.ncols, 0);
    gmres_preconditioned(A, M, View<const Real,1>(b.data(), A.ncols),
                         View<Real,1>(x.data(), A.ncols), 1e-5, 3000, 50);

    std::vector<Real> Ax(A.ncols, 0);
    A.Adotx(View<const Real,1>(x.data(), A.ncols), View<Real,1>(Ax.data(), A.ncols));
    double rn = 0, bn = 0;
    for(int64_t i = 0; i < A.ncols; ++i) {
        const double r = (double)b[i] - Ax[i];
        rn += r * r; bn += (double)b[i] * b[i];
    }
    EXPECT_LT(std::sqrt(rn / bn), 1e-3);
}

// Guards on the ways the interface and the material arrays can be misconfigured.
TEST(TASIOperator, InterfaceMisconfigurationIsRejected)
{
    libgll::initialize();
    Problem p(true);

    // an interface with no fluid connectivity to read X through
    auto d_conn = p.data(true);
    d_conn.conn_ac = {};
    EXPECT_THROW({ SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, d_conn, kA0, kB0, kT0); },
                 std::runtime_error);

    // a mesh with a fluid-solid interface but no fluid block to couple to
    EXPECT_THROW({ SpMatOpTASI A(&p.Auu, nullptr, &p.Att, p.data(true), kA0, kB0, kT0); },
                 std::runtime_error);

    // alpha_T sized for a different number of mesh elements: it is indexed by
    // ielem, so a region-sized array would read past its end
    std::vector<Real> wrong(2 * NGLLEM, 1.0);
    auto d_bad = p.data(true);
    d_bad.alpha_T = View<const Real,2>(wrong.data(), 2, NGLLEM);
    EXPECT_THROW({ SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, d_bad, kA0, kB0, kT0); },
                 std::runtime_error);

}

// A mesh with no acoustic-elastic surface is a solid-only run, not an error:
// the interface terms simply do not appear.
TEST(TASIOperator, NoCouplingSurfaceMeansNoInterfaceTerms)
{
    libgll::initialize();
    Problem p(false);
    EXPECT_TRUE(p.g.mesh.coupling_surfaces.empty());

    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, p.data(false), kA0, kB0, kT0);

    // with a pure-X input the solid row can only be fed by Q_uchi, so it must
    // stay exactly zero
    std::vector<Real> x(A.ncols, 0), y(A.ncols, 0);
    for(int64_t i = 0; i < A.size_x(); ++i) x[A.offset_x() + i] = 1.0;
    A.Adotx(View<const Real,1>(x.data(), A.ncols), View<Real,1>(y.data(), A.ncols));
    for(int64_t i = 0; i < A.size_u(); ++i) EXPECT_EQ(y[i], 0.0) << "entry " << i;
}

namespace {

// A fluid element (mesh element 0) and a solid element (mesh element 1) sharing
// one face, with THREE different numberings: the fluid's reverses its element,
// the solid's is rotated, and the temperature's is the mesh's. With a single
// element every numbering is the mesh's and both sides of a face pair are the
// same element, so a field read through the wrong side or the wrong
// connectivity is indistinguishable from the right one; here it lands on a
// different dof. Only jacodet/jacomat are copied between the two elements --
// the interface terms never read them, and the volume terms are switched off.
struct TwoElementGeometry {
    Mesh mesh;
    std::vector<int> conn_mesh, conn_fluid, conn_solid;
    std::vector<Real> jacodet_v, jacomat_v;
    int ndof = 0;

    TwoElementGeometry()
        : conn_mesh(2 * NGLLEM), conn_fluid(NGLLEM), conn_solid(NGLLEM),
          jacodet_v(2 * NGLLEM, 1.0), jacomat_v(2 * NDIM * NDIM * NGLLEM, 0.0)
    {
        auto gll = [](int i, int j, int k) { return i + NGLL * (j + NGLL * k); };

        // element 0 owns nodes 0..NGLLEM-1; element 1's xi = NGLL-1 face is
        // element 0's xi = 0 face, and its other nodes are new
        int next = NGLLEM;
        for(int k = 0; k < NGLL; ++k)
        for(int j = 0; j < NGLL; ++j)
        for(int i = 0; i < NGLL; ++i) {
            conn_mesh[gll(i, j, k)] = gll(i, j, k);
            conn_mesh[NGLLEM + gll(i, j, k)] = (i == NGLL - 1) ? gll(0, j, k) : next++;
        }
        ndof = next;

        for(int q = 0; q < NGLLEM; ++q) {
            conn_fluid[q] = NGLLEM - 1 - q;          // fluid dofs, reversed
            conn_solid[q] = (q + 17) % NGLLEM;       // solid dofs, rotated
        }

        mesh.ndof    = ndof;
        mesh.nelmnts = 2;
        mesh.conn    = View<int,2>(conn_mesh.data(), 2, NGLLEM);
        mesh.jacodet = View<Real,2>(jacodet_v.data(), 2, NGLLEM);
        mesh.jacomat = View<Real,4>(jacomat_v.data(), 2, NDIM, NDIM, NGLLEM);
        // GPU_MODE is false here, so the device mirrors alias the host arrays
        mesh.d_conn    = mesh.conn;
        mesh.d_jacodet = mesh.jacodet;
        mesh.d_jacomat = mesh.jacomat;

        mesh.coupling_surfaces.insert({TASICouplingData::coupling_surface(), CouplingFaces()});
        auto &cf = mesh.coupling_surfaces.at(TASICouplingData::coupling_surface());
        cf.initialize(1);
        cf.face_ielem1(0) = 0;   // side 1, the fluid
        cf.face_ielem2(0) = 1;   // side 2, the solid
        int c = 0;
        for(int k = 0; k < NGLL; ++k)
        for(int j = 0; j < NGLL; ++j) {
            cf.gll_nodes1(0, c) = gll(0, j, k);
            cf.gll_nodes2(0, c) = gll(NGLL - 1, j, k);   // the same point, from element 1
            ++c;
        }
        const Real n[NDIM] = {0.6, -0.48, 0.64};
        for(int q = 0; q < NGLLSF; ++q) {
            cf.jacoSFw(0, q) = 0.5 + 0.02 * q;
            for(int i = 0; i < NDIM; ++i) cf.norm(0, q, i) = n[i];
        }
        cf.to_device();
    }
};

} // namespace

// Every interface entry must land on the dof the owning field numbers that node
// with: X at the fluid's number, U at the solid's, Theta at the mesh's.
TEST(TASIOperator, InterfaceReadsEachFieldThroughItsOwnSide)
{
    libgll::initialize();
    TwoElementGeometry g;
    const auto &cf = g.mesh.coupling_surfaces.at(TASICouplingData::coupling_surface());

    DiagOp Auu{ramp(NGLLEM * NDIM, 5.0)};
    DiagOp Axx{ramp(NGLLEM, 3.0)};
    DiagOp Att{ramp(g.ndof, 7.0)};

    // kappa_solid = 0 switches Cs off, so with alpha_T set nothing an input U
    // puts in the Theta row may come from the interface: heat.pdf (47) has no
    // thermal interface term
    std::vector<Real> alpha(2 * NGLLEM), kappa_s(NGLLEM, 0.0);
    for(int q = 0; q < 2 * NGLLEM; ++q) alpha[q] = 0.1 + 0.01 * (q % 9);

    TASICouplingData d;
    d.mesh = &g.mesh;
    d.alpha_T     = View<const Real,2>(alpha.data(), 2, NGLLEM);
    d.kappa_solid = View<const Real,2>(kappa_s.data(), 1, NGLLEM);
    d.solid_count = 1; d.solid_offset = 1;
    d.fluid_count = 0; d.fluid_offset = 0;   // the volume terms are off, see above
    d.conn_el    = View<const int,2>(g.conn_solid.data(), 1, NGLLEM);
    d.conn_ac    = View<const int,2>(g.conn_fluid.data(), 1, NGLLEM);
    d.conn_theta = g.mesh.conn;

    SpMatOpTASI A(&Auu, &Axx, &Att, d, kA0, kB0, kT0);
    const int64_t n = A.ncols;

    for(int igll2 = 0; igll2 < NGLLSF; igll2 += 7) {
        const int q1 = cf.gll_nodes1(0, igll2), q2 = cf.gll_nodes2(0, igll2);
        const int ix = g.conn_fluid[q1];          // fluid dof of this node
        const int iu = g.conn_solid[q2];          // solid dof of the same node
        const int it = g.conn_mesh[q1];           // temperature dof of the same node
        const Real jw = cf.jacoSFw(0, igll2);

        // X = e_ix -> row 1 is +a0 * jw * n at solid dof iu only
        {
            std::vector<Real> x(n, 0), y(n, 0);
            x[A.offset_x() + ix] = 1;
            A.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(y.data(), n));
            for(int64_t k = 0; k < A.size_u() / NDIM; ++k) {
                for(int i = 0; i < NDIM; ++i) {
                    const Real want = (k == iu) ? kA0 * jw * cf.norm(0, igll2, i) : Real(0);
                    EXPECT_NEAR(y[k * NDIM + i], want, kTol) << "Q_uchi, face point " << igll2
                        << ", solid dof " << k << " comp " << i;
                }
            }
        }

        // U = e_iu (component 0) -> row 2 is -jw*n_0 at fluid dof ix, and row 3
        // stays zero
        {
            std::vector<Real> x(n, 0), y(n, 0);
            x[iu * NDIM + 0] = 1;
            A.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(y.data(), n));
            const Real n0 = cf.norm(0, igll2, 0);
            for(int64_t k = 0; k < A.size_x(); ++k) {
                const Real want = (k == ix) ? -jw * n0 : Real(0);
                EXPECT_NEAR(y[A.offset_x() + k], want, kTol) << "Q_uchi^T, fluid dof " << k;
            }
            (void)it;
            for(int64_t k = 0; k < A.size_t(); ++k) {
                EXPECT_EQ(y[A.offset_t() + k], 0.0) << "thermal interface term, dof " << k;
            }
        }
    }
}

namespace {

// A BCManager whose constrained dofs are set by hand. apply_identity and
// apply_constrained_zero only read constrained_bc_nodes, so no mesh boundary is
// needed to exercise them.
struct HandBC {
    std::vector<int> nodes;
    BCManager bc;
    explicit HandBC(std::vector<int> n) : nodes(std::move(n)) {
        bc.constrained_bc_nodes = View<int,1>(nodes.data(), (int64_t)nodes.size());
    }
    bool has(int64_t i) const {
        return std::find(nodes.begin(), nodes.end(), (int)i) != nodes.end();
    }
};

// monolithic index -> constrained?
struct Constraints {
    HandBC el{{0, 5, 17}}, ac{{3, 9}}, th{{1, 17, 40}};
    bool is_constrained(const SpMatOpTASI &A, int64_t k) const {
        if(k < A.offset_x()) return el.has(k / NDIM);
        if(k < A.offset_t()) return ac.has(k - A.offset_x());
        return th.has(k - A.offset_t());
    }
    void attach(TASICouplingData &d) {
        d.bc_el = &el.bc; d.bc_ac = &ac.bc; d.bc_theta = &th.bc;
    }
};

// symmetric positive definite dense block, for the preconditioner-block checks
struct DenseSPD : SpMatOpBase {
    int64_t n;
    std::vector<Real> a;
    explicit DenseSPD(int64_t n_) : n(n_), a(n_ * n_, 0) {
        nrows = ncols = n; is_symmetric_ = true;
        for(int64_t i = 0; i < n; ++i) {
            for(int64_t j = 0; j < n; ++j) {
                a[i*n + j] = 1.0 / (1.0 + std::abs((Real)(i - j)));
            }
            a[i*n + i] += 2.0;
        }
    }
    void Adotx(View<const Real,1> x, View<Real,1> y) const override {
        for(int64_t i = 0; i < n; ++i) {
            double s = 0;
            for(int64_t j = 0; j < n; ++j) s += a[i*n + j] * x(j);
            y(i) = (Real)s;
        }
    }
};

} // namespace

// A constrained dof must be an identity row of the monolithic operator -- over
// the diagonal block AND the coupling terms -- while every free row stays exactly
// the unconstrained operator's row, columns included.
TEST(TASIOperator, ConstrainedDofsAreIdentityRowsWithColumnsKept)
{
    libgll::initialize();
    Problem p(true);
    Constraints c;

    auto d = p.data(true);
    c.attach(d);
    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, d, kA0, kB0, kT0);
    SpMatOpTASI A0(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0);

    const int64_t n = A.ncols;
    const auto x = random_vec(n, 321);
    std::vector<Real> y(n, 0), y0(n, 0);
    A.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(y.data(), n));
    A0.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(y0.data(), n));

    int ncon = 0;
    for(int64_t k = 0; k < n; ++k) {
        if(c.is_constrained(A, k)) {
            EXPECT_EQ(y[k], x[k]) << "constrained row " << k << " is not an identity row";
            ++ncon;
        }
        else {
            EXPECT_EQ(y[k], y0[k]) << "free row " << k << " changed";
        }
    }
    EXPECT_EQ(ncon, 3 * NDIM + 2 + 3);
}

// The point of the identity rows: with rhs_c = g the solve returns x_c = g, and
// the free rows satisfy the ORIGINAL equations with that g in place -- which the
// old approach (constraining rhs and sol around an unconstrained operator)
// does not.
TEST(TASIOperator, ConstrainedSolveMeetsPrescribedValuesAndFreeEquations)
{
    libgll::initialize();
    Problem p(true);
    Constraints c;

    auto d = p.data(true);
    c.attach(d);
    SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, d, kA0, kB0, kT0);
    SpMatOpTASI A0(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0);
    BlockJacobiPrec M(A.diagonal_blocks(), 1e-8, 500);

    const int64_t n = A.ncols;
    auto b = random_vec(n, 654);
    const auto g = random_vec(n, 987);
    for(int64_t k = 0; k < n; ++k) if(c.is_constrained(A, k)) b[k] = g[k];

    std::vector<Real> x(n, 0);
    gmres_preconditioned(A, M, View<const Real,1>(b.data(), n),
                         View<Real,1>(x.data(), n), 1e-7, 3000, 50);

    std::vector<Real> r0(n, 0);
    A0.Adotx(View<const Real,1>(x.data(), n), View<Real,1>(r0.data(), n));
    double rn = 0, bn = 0;
    for(int64_t k = 0; k < n; ++k) {
        if(c.is_constrained(A, k)) {
            EXPECT_NEAR(x[k], g[k], 1e-3 * std::max<Real>(1, std::abs(g[k])))
                << "constrained dof " << k << " missed its prescribed value";
        }
        else {
            rn += std::pow((double)b[k] - r0[k], 2);
            bn += std::pow((double)b[k], 2);
        }
    }
    EXPECT_LT(std::sqrt(rn / bn), 1e-3) << "free rows do not satisfy the original equations";
}

// The preconditioner's block is P A P + (I - P): identity on the constrained
// dofs, symmetric, and inverted exactly by the inner CG for ANY right-hand side
// -- including the nonzero constrained entries a Krylov residual carries.
TEST(TASIOperator, ConstrainedPreconditionerBlockIsSymmetricAndExact)
{
    DenseSPD K(20);
    HandBC bc({2, 7, 19});
    SpMatOpConstrainedBlock P(&K, &bc.bc, 1);
    ASSERT_TRUE(P.is_symmetric());

    const int64_t n = P.ncols;
    const auto u = random_vec(n, 11), v = random_vec(n, 12);
    std::vector<Real> Pu(n), Pv(n);
    P.Adotx(View<const Real,1>(u.data(), n), View<Real,1>(Pu.data(), n));
    P.Adotx(View<const Real,1>(v.data(), n), View<Real,1>(Pv.data(), n));

    for(int i : bc.nodes) EXPECT_EQ(Pu[i], u[i]) << "row " << i << " is not identity";
    EXPECT_NEAR(dot(v.data(), Pu.data(), n), dot(u.data(), Pv.data(), n), kTol);

    std::vector<Real> z(n, 0), Pz(n);
    BlockJacobiPrec M({&P}, 1e-10, 500);
    M.apply(View<const Real,1>(v.data(), n), View<Real,1>(z.data(), n));
    P.Adotx(View<const Real,1>(z.data(), n), View<Real,1>(Pz.data(), n));
    for(int64_t i = 0; i < n; ++i) EXPECT_NEAR(Pz[i], v[i], 1e-4) << "entry " << i;
}

int main(int argc, char** argv) {
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}


#ifdef WSEM_USE_GPU
// ---------------------------------------------------------------------------
//  the monolithic operator, on the device
// ---------------------------------------------------------------------------
// Everything above runs with GPU_MODE false. This runs the SAME coupled problem
// -- the real coupling kernels, the real SpMatOpTASI assembly, BlockJacobiPrec
// and gmres_preconditioned -- with every array in device memory, and compares
// the solution.
//
// That combination is nearly the whole of what xtasi --gpu_mode does per step,
// and it is the part that was never executed on a device: the only pieces left
// out are TASISolver's own RHS assembly and the real diagonal blocks (those are
// covered by integration_tasi_blocks' TASIBlocksDevice case).
namespace {

struct GpuModeGuard {
    bool saved;
    GpuModeGuard() : saved(gpu::GPU_MODE) {}
    ~GpuModeGuard() { gpu::GPU_MODE = saved; }
};

// gpu::initialize() is not idempotent -- it creates a fresh copy stream per call
// and leaks the handle -- so do the real setup once and then only flip the flag.
void ensure_gpu_initialized()
{
    static bool done = false;
    if(!done) { gpu::initialize(true); libgll::to_device(); done = true; }
    else      { gpu::GPU_MODE = true; }
}

// DiagOp's host loop cannot run on device memory; this is the same operator with
// the multiply done by a kernel. apply_massinv is an elementwise product, which
// is what blocks.cpp uses it for too.
struct DiagOpGpu : SpMatOpBase {
    View<Real,1> d;
    DiagOpGpu(View<Real,1> dd, int64_t n) : d(dd) {
        nrows = ncols = n;
        is_symmetric_ = true;
    }
    void Adotx(View<const Real,1> x, View<Real,1> y) const override {
        detail::deep_copy(y, x);
        kernels::apply_massinv(y, View<const Real,1>(d.data_handle(), nrows),
                               gpu::GPU_MODE);
    }
};

} // namespace

namespace {

// the step solve on the device against the host one; `transpose` is the transposed
// operator of the SIMU_TYPE 'A' step (TASISolver::advance_adjoint_step_)
void gmres_device_matches_host(bool transpose)
{
    libgll::initialize();

    const int64_t n = (int64_t)NGLLEM * NDIM + NGLLEM + NGLLEM;
    const auto b = random_vec(n, 88);

    // ---- host reference, GPU_MODE still false -------------------------------
    std::vector<Real> x_host(n, 0);
    {
        Problem p(true);
        SpMatOpTASI A(&p.Auu, &p.Axx, &p.Att, p.data(true), kA0, kB0, kT0, transpose);
        ASSERT_EQ(A.ncols, n);
        BlockJacobiPrec M(A.diagonal_blocks(), 1e-8, 500);
        gmres_preconditioned(A, M, View<const Real,1>(b.data(), n),
                             View<Real,1>(x_host.data(), n), 1e-5, 3000, 50);
    }

    // ---- device ------------------------------------------------------------
    GpuModeGuard guard;
    ensure_gpu_initialized();

    Problem p(true);          // its CouplingFaces::to_device() now really copies
    MemoryPool pool;
    using gpu::NGLL3PAD;

    // element-shaped arrays are PADDED on the device and copied with deep_copy2D;
    // see the note in tests/unit_tests/thermoelastic.cpp
    auto d_conn    = pool.addDevice<int>("op/conn", 1, NGLL3PAD);
    auto d_jacodet = pool.addDevice<Real>("op/jacodet", 1, NGLL3PAD);
    auto d_jacomat = pool.addDevice<Real>("op/jacomat", 1, NDIM, NDIM, NGLL3PAD);
    auto d_alpha   = pool.addDevice<Real>("op/alpha", 1, NGLL3PAD);
    auto d_kappa_s = pool.addDevice<Real>("op/kappa_s", 1, NGLL3PAD);
    auto d_kappa_f = pool.addDevice<Real>("op/kappa_f", 1, NGLL3PAD);
    auto d_rho_f   = pool.addDevice<Real>("op/rho_f", 1, NGLL3PAD);
    detail::deep_copy2D(d_conn,    View<const int,2>(p.g.conn_v.data(), 1, NGLLEM));
    detail::deep_copy2D(d_jacodet, View<const Real,2>(p.g.jacodet_v.data(), 1, NGLLEM));
    detail::deep_copy2D(d_jacomat, View<const Real,4>(p.g.jacomat_v.data(), 1, NDIM, NDIM, NGLLEM));
    detail::deep_copy2D(d_alpha,   View<const Real,2>(p.alpha.data(), 1, NGLLEM));
    detail::deep_copy2D(d_kappa_s, View<const Real,2>(p.kappa_s.data(), 1, NGLLEM));
    detail::deep_copy2D(d_kappa_f, View<const Real,2>(p.kappa_f.data(), 1, NGLLEM));
    detail::deep_copy2D(d_rho_f,   View<const Real,2>(p.rho_f.data(), 1, NGLLEM));

    // the operator reads the mesh's device mirrors
    p.g.mesh.d_conn    = d_conn;
    p.g.mesh.d_jacodet = d_jacodet;
    p.g.mesh.d_jacomat = d_jacomat;

    TASICouplingData d;
    d.mesh        = &p.g.mesh;
    d.alpha_T     = View<const Real,2>(d_alpha.data_handle(), 1, NGLL3PAD);
    d.kappa_solid = View<const Real,2>(d_kappa_s.data_handle(), 1, NGLL3PAD);
    d.solid_start = 0; d.solid_count = 1; d.solid_offset = 0;
    d.fluid_start = 0; d.fluid_count = 1; d.fluid_offset = 0;
    d.conn_el = d.conn_ac = d.conn_theta = d_conn;

    // diagonal blocks, with their diagonals on the device
    const int64_t nu = (int64_t)NGLLEM * NDIM;
    auto d_duu = pool.addDevice<Real>("op/duu", nu);
    auto d_dxx = pool.addDevice<Real>("op/dxx", NGLLEM);
    auto d_dtt = pool.addDevice<Real>("op/dtt", NGLLEM);
    detail::deep_copy(d_duu, View<const Real,1>(p.Auu.d.data(), nu));
    detail::deep_copy(d_dxx, View<const Real,1>(p.Axx.d.data(), NGLLEM));
    detail::deep_copy(d_dtt, View<const Real,1>(p.Att.d.data(), NGLLEM));
    DiagOpGpu Auu(d_duu, nu), Axx(d_dxx, NGLLEM), Att(d_dtt, NGLLEM);

    SpMatOpTASI A(&Auu, &Axx, &Att, d, kA0, kB0, kT0, transpose);
    ASSERT_EQ(A.ncols, n);
    BlockJacobiPrec M(A.diagonal_blocks(), 1e-8, 500);

    auto d_b = pool.addDevice<Real>("op/b", n);
    auto d_x = pool.addDevice<Real>("op/x", n);
    detail::deep_copy(d_b, View<const Real,1>(b.data(), n));
    detail::fill(d_x, Real(0));

    gmres_preconditioned(A, M, View<const Real,1>(d_b.data_handle(), n), d_x,
                         1e-5, 3000, 50);
    gpu::sync_compute_stream();

    std::vector<Real> x_gpu(n);
    detail::deep_copy(View<Real,1>(x_gpu.data(), n),
                      View<const Real,1>(d_x.data_handle(), n));

    Real peak = 0;
    for(Real v : x_host) peak = std::max(peak, std::abs(v));
    EXPECT_GT(peak, 1e-6) << "the host solve returned nothing to compare against";
    for(int64_t i = 0; i < n; ++i) {
        EXPECT_NEAR(x_gpu[i], x_host[i], 1e-3 * peak) << "solution at " << i;
    }
}

} // namespace

TEST(TASIOperatorDevice, PreconditionedGmresMatchesHost)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "TASI is not on the Metal backend (plan 4.1)";
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    gmres_device_matches_host(false);
}

// the adjoint step's operator: the same six coupling kernels with the transposed
// scales and roles (SpMatOpTASI::couple_), which no forward run reaches
TEST(TASIOperatorDevice, TransposedPreconditionedGmresMatchesHost)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "TASI is not on the Metal backend (plan 4.1)";
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    gmres_device_matches_host(true);
}
#endif // WSEM_USE_GPU
