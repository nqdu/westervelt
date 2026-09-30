#include "gtest/gtest.h"

#include "constants.hpp"
#include "kernels/thermoelastic.hpp"
#include "share/quadrature/libgll.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using namespace WaveSem3D;
using namespace constants;

namespace {

// One element under a general affine map x = A xi. A is deliberately NOT
// symmetric and NOT diagonal: with a diagonal jacobian, jm(a,i,q) and jm(i,a,q)
// are the same number, so a transposed index -- the easiest mistake to make in
// these kernels -- would go undetected. jacomat holds d(xi_a)/d(x_i) = (A^-1),
// and jacodet = det(A).
struct OneElement {
    std::vector<int> conn_v;
    std::vector<Real> jacodet_v, jacomat_v;

    View<const int,2> conn;
    View<const Real,2> jacodet;
    View<const Real,4> jacomat;

    explicit OneElement(Real s = 1.0)
        : conn_v(NGLLEM), jacodet_v(NGLLEM), jacomat_v(NDIM*NDIM*NGLLEM, 0.0)
    {
        const Real A[NDIM][NDIM] = {{ Real(1.00) * s, Real(0.30) * s, Real(0.10) * s},
                                    { Real(0.00) * s, Real(0.80) * s, Real(0.25) * s},
                                    { Real(0.15) * s, Real(0.00) * s, Real(1.20) * s}};

        const Real det = A[0][0]*(A[1][1]*A[2][2] - A[1][2]*A[2][1])
                       - A[0][1]*(A[1][0]*A[2][2] - A[1][2]*A[2][0])
                       + A[0][2]*(A[1][0]*A[2][1] - A[1][1]*A[2][0]);

        // Ainv = adj(A)/det, so Ainv(a,i) = d(xi_a)/d(x_i)
        Real Ainv[NDIM][NDIM];
        Ainv[0][0] =  (A[1][1]*A[2][2] - A[1][2]*A[2][1]) / det;
        Ainv[0][1] = -(A[0][1]*A[2][2] - A[0][2]*A[2][1]) / det;
        Ainv[0][2] =  (A[0][1]*A[1][2] - A[0][2]*A[1][1]) / det;
        Ainv[1][0] = -(A[1][0]*A[2][2] - A[1][2]*A[2][0]) / det;
        Ainv[1][1] =  (A[0][0]*A[2][2] - A[0][2]*A[2][0]) / det;
        Ainv[1][2] = -(A[0][0]*A[1][2] - A[0][2]*A[1][0]) / det;
        Ainv[2][0] =  (A[1][0]*A[2][1] - A[1][1]*A[2][0]) / det;
        Ainv[2][1] = -(A[0][0]*A[2][1] - A[0][1]*A[2][0]) / det;
        Ainv[2][2] =  (A[0][0]*A[1][1] - A[0][1]*A[1][0]) / det;

        auto jm = View<Real,4>(jacomat_v.data(), 1, NDIM, NDIM, NGLLEM);
        for(int q = 0; q < NGLLEM; ++q) {
            conn_v[q] = q;                       // one element, nodes 0..NGLLEM-1
            jacodet_v[q] = det;
            for(int a = 0; a < NDIM; ++a) {
                for(int i = 0; i < NDIM; ++i) jm(0, a, i, q) = Ainv[a][i];
            }
        }
        conn    = View<const int,2>(conn_v.data(), 1, NGLLEM);
        jacodet = View<const Real,2>(jacodet_v.data(), 1, NGLLEM);
        jacomat = View<const Real,4>(jacomat_v.data(), 1, NDIM, NDIM, NGLLEM);
    }
};

std::vector<Real> random_vec(int n, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    std::vector<Real> v(n);
    for(auto &x : v) x = dist(rng);
    return v;
}

// tolerance for an identity that should hold to roundoff over NGLLEM terms
constexpr Real kAdjointTol = sizeof(Real) == 4 ? 2e-4 : 1e-11;

} // namespace


// C_utheta and its transpose must be exact discrete adjoints:
//     v . (C_utheta theta)  ==  theta . (C_utheta^T v)
// This is the test that matters. It fails on a sign slip, on a jacomat index
// transposed, on the wrong differentiation matrix (hp vs hpT), and on a
// mismatched quadrature weight -- every way these two routines can disagree
// while each looks individually plausible.
TEST(ThermoelasticKernel, SolidCouplingIsSelfAdjoint)
{
    libgll::initialize();
    OneElement el(0.7);

    // gamma = 3*kappa*alpha, both heterogeneous
    std::vector<Real> kappa(NGLLEM), alpha(NGLLEM);
    for(int q = 0; q < NGLLEM; ++q) { kappa[q] = 1.0 + 0.3 * q; alpha[q] = 0.2 + 0.05 * (q % 5); }
    auto kappa_v = View<const Real,2>(kappa.data(), 1, NGLLEM);
    auto alpha_v = View<const Real,2>(alpha.data(), 1, NGLLEM);

    const auto theta = random_vec(NGLLEM, 11);
    const auto veloc = random_vec(NGLLEM * NDIM, 22);

    std::vector<Real> force(NGLLEM * NDIM, 0.0);
    kernels::add_thermal_stress_force(
        View<const Real,1>(theta.data(), NGLLEM),
        el.conn, el.conn, el.jacodet, el.jacomat, kappa_v, alpha_v,
        1.0, 0, 1, 0,
        View<Real,2>(force.data(), NGLLEM, NDIM));

    std::vector<Real> load(NGLLEM, 0.0);
    kernels::add_strain_rate_heat_solid(
        View<const Real,2>(veloc.data(), NGLLEM, NDIM),
        el.conn, el.conn, el.jacodet, el.jacomat, kappa_v, alpha_v,
        1.0, 0, 1, 0,
        View<Real,1>(load.data(), NGLLEM));

    Real lhs = 0, rhs = 0;
    for(int i = 0; i < NGLLEM * NDIM; ++i) lhs += veloc[i] * force[i];
    for(int q = 0; q < NGLLEM; ++q)        rhs += theta[q] * load[q];

    // guard against the identity holding because both sides are zero
    EXPECT_GT(std::abs(lhs), 1e-2) << "adjoint test is not exercising the operator";
    EXPECT_NEAR(lhs, rhs, kAdjointTol * std::max<Real>(1.0, std::abs(lhs)));
}

// A spatially constant temperature is a pure gradient in the weak form: the
// thermal force reduces to a boundary term, so the interior nodes -- those with
// no face on the element boundary -- must receive exactly zero. Mirrors
// HeatKernel.ConstantThetaHasZeroForce for the vector-valued operator.
TEST(ThermoelasticKernel, ConstantThetaLoadsOnlyTheBoundary)
{
    libgll::initialize();
    OneElement el(1.0);

    std::vector<Real> kappa(NGLLEM, 2.5), alpha(NGLLEM, 0.4);
    std::vector<Real> theta(NGLLEM, 4.0);
    std::vector<Real> force(NGLLEM * NDIM, 0.0);

    kernels::add_thermal_stress_force(
        View<const Real,1>(theta.data(), NGLLEM),
        el.conn, el.conn, el.jacodet, el.jacomat,
        View<const Real,2>(kappa.data(), 1, NGLLEM),
        View<const Real,2>(alpha.data(), 1, NGLLEM),
        1.0, 0, 1, 0,
        View<Real,2>(force.data(), NGLLEM, NDIM));

    auto f = View<const Real,2>(force.data(), NGLLEM, NDIM);
    for(int k = 0; k < NGLL; ++k) {
    for(int j = 0; j < NGLL; ++j) {
    for(int i = 0; i < NGLL; ++i) {
        const bool interior = (i > 0 && i < NGLL-1) && (j > 0 && j < NGLL-1) &&
                              (k > 0 && k < NGLL-1);
        if(!interior) continue;
        const int q = i + NGLL * (j + NGLL * k);
        for(int d = 0; d < NDIM; ++d) {
            EXPECT_NEAR(f(q, d), 0.0, kAdjointTol) << "interior node " << q << " comp " << d;
        }
    }}}
}

// C_chitheta is diagonal under GLL collocation, so it is trivially symmetric.
// The test pins the actual entry, w*J*(gamma_f/kappa_f) = w*J*3*alpha, not just
// the symmetry: a diagonal operator whose weight is wrong is still symmetric.
TEST(ThermoelasticKernel, ThermoAcousticCouplingIsDiagonal)
{
    libgll::initialize();
    OneElement el(1.3);

    std::vector<Real> alpha(NGLLEM);
    for(int q = 0; q < NGLLEM; ++q) alpha[q] = 0.5 + 0.1 * q;
    const auto in = random_vec(NGLLEM, 33);

    std::vector<Real> out(NGLLEM, 0.0);
    kernels::add_thermo_acoustic_coupling(
        View<const Real,1>(in.data(), NGLLEM),
        el.conn, el.conn, el.jacodet,
        View<const Real,2>(alpha.data(), 1, NGLLEM),
        -1.0, 0, 1, 0,
        View<Real,1>(out.data(), NGLLEM));

    for(int q = 0; q < NGLLEM; ++q) {
        const Real want = -1.0 * libgll::wgll_elem[q] * el.jacodet(0, q) * 3 * alpha[q] * in[q];
        EXPECT_NEAR(out[q], want, kAdjointTol * std::max<Real>(1.0, std::abs(want)));
    }
}

// C_thetachi is a grad-grad operator: symmetric, and annihilating a constant.
TEST(ThermoelasticKernel, FluidStrainRateHeatIsSymmetric)
{
    libgll::initialize();
    OneElement el(0.9);

    std::vector<Real> kappa(NGLLEM), rho(NGLLEM), alpha(NGLLEM);
    for(int q = 0; q < NGLLEM; ++q) {
        kappa[q] = 1.0 + 0.05 * q; rho[q] = 0.9 + 0.02 * (q % 3); alpha[q] = 0.3 + 0.01 * q;
    }
    auto kappa_v = View<const Real,2>(kappa.data(), 1, NGLLEM);
    auto rho_v   = View<const Real,2>(rho.data(), 1, NGLLEM);
    auto alpha_v = View<const Real,2>(alpha.data(), 1, NGLLEM);

    const auto a = random_vec(NGLLEM, 44);
    const auto b = random_vec(NGLLEM, 55);

    std::vector<Real> Ca(NGLLEM, 0.0), Cb(NGLLEM, 0.0);
    kernels::add_strain_rate_heat_fluid(
        View<const Real,1>(a.data(), NGLLEM), el.conn, el.conn, el.jacodet, el.jacomat,
        kappa_v, rho_v, alpha_v, 1.0, 0, 1, 0, View<Real,1>(Ca.data(), NGLLEM));
    kernels::add_strain_rate_heat_fluid(
        View<const Real,1>(b.data(), NGLLEM), el.conn, el.conn, el.jacodet, el.jacomat,
        kappa_v, rho_v, alpha_v, 1.0, 0, 1, 0, View<Real,1>(Cb.data(), NGLLEM));

    Real bCa = 0, aCb = 0;
    for(int q = 0; q < NGLLEM; ++q) { bCa += b[q] * Ca[q]; aCb += a[q] * Cb[q]; }
    EXPECT_NEAR(bCa, aCb, kAdjointTol * std::max<Real>(1.0, std::abs(bCa)));

    // constant field -> zero (a grad-grad operator has the constants in its kernel)
    std::vector<Real> ones(NGLLEM, 1.0), Cone(NGLLEM, 0.0);
    kernels::add_strain_rate_heat_fluid(
        View<const Real,1>(ones.data(), NGLLEM), el.conn, el.conn, el.jacodet, el.jacomat,
        kappa_v, rho_v, alpha_v, 1.0, 0, 1, 0, View<Real,1>(Cone.data(), NGLLEM));
    for(int q = 0; q < NGLLEM; ++q) EXPECT_NEAR(Cone[q], 0.0, kAdjointTol);
}

// `scale` must be a plain multiplier and the routines must accumulate, not
// assign: the solver adds several coupling terms into one force array.
TEST(ThermoelasticKernel, ScaleIsLinearAndResultAccumulates)
{
    libgll::initialize();
    OneElement el(1.1);

    std::vector<Real> kappa(NGLLEM, 1.7), alpha(NGLLEM, 0.6);
    auto kappa_v = View<const Real,2>(kappa.data(), 1, NGLLEM);
    auto alpha_v = View<const Real,2>(alpha.data(), 1, NGLLEM);
    const auto theta = random_vec(NGLLEM, 66);
    auto theta_v = View<const Real,1>(theta.data(), NGLLEM);

    std::vector<Real> once(NGLLEM * NDIM, 0.0), twice(NGLLEM * NDIM, 0.0);
    kernels::add_thermal_stress_force(theta_v, el.conn, el.conn, el.jacodet, el.jacomat,
        kappa_v, alpha_v, 2.0, 0, 1, 0, View<Real,2>(once.data(), NGLLEM, NDIM));
    // same total via two accumulated calls of half the scale
    kernels::add_thermal_stress_force(theta_v, el.conn, el.conn, el.jacodet, el.jacomat,
        kappa_v, alpha_v, 1.0, 0, 1, 0, View<Real,2>(twice.data(), NGLLEM, NDIM));
    kernels::add_thermal_stress_force(theta_v, el.conn, el.conn, el.jacodet, el.jacomat,
        kappa_v, alpha_v, 1.0, 0, 1, 0, View<Real,2>(twice.data(), NGLLEM, NDIM));

    for(size_t i = 0; i < once.size(); ++i) {
        EXPECT_NEAR(once[i], twice[i], kAdjointTol * std::max<Real>(1.0, std::abs(once[i])));
    }
}


namespace {

// A small interface patch: one face of one element, with a normal that is NOT
// axis-aligned (an axis-aligned normal would hide a component mix-up the same
// way a diagonal jacobian hid the transposed index above).
struct InterfacePatch {
    static constexpr int nfaces = 1;
    std::vector<int> ielem_v{0};
    std::vector<int> gll_v;
    std::vector<Real> norm_v, jw_v;
    std::vector<int> conn_v;

    View<const int,1> face_ielem;
    View<const int,2> gll_nodes;
    View<const Real,3> norm;
    View<const Real,2> jacoSFw;
    View<const int,2> conn;

    InterfacePatch()
        : gll_v(NGLLSF), norm_v(NGLLSF*NDIM), jw_v(NGLLSF), conn_v(NGLLEM)
    {
        for(int q = 0; q < NGLLEM; ++q) conn_v[q] = q;
        // the xi=0 face: element-local GLL indices with i == 0
        int c = 0;
        for(int k = 0; k < NGLL; ++k)
        for(int j = 0; j < NGLL; ++j) gll_v[c++] = 0 + NGLL * (j + NGLL * k);

        const Real n[NDIM] = {0.6, -0.48, 0.64};   // unit-ish, all components live
        for(int q = 0; q < NGLLSF; ++q) {
            jw_v[q] = 0.5 + 0.02 * q;
            for(int i = 0; i < NDIM; ++i) norm_v[q*NDIM + i] = n[i];
        }

        face_ielem = View<const int,1>(ielem_v.data(), nfaces);
        gll_nodes  = View<const int,2>(gll_v.data(), nfaces, NGLLSF);
        norm       = View<const Real,3>(norm_v.data(), nfaces, NGLLSF, NDIM);
        jacoSFw    = View<const Real,2>(jw_v.data(), nfaces, NGLLSF);
        conn       = View<const int,2>(conn_v.data(), 1, NGLLEM);
    }
};

const View<const Real,2> kNoKappa{};      // empty -> unit coefficient

} // namespace


// Q_uchi and Q_uchi^T of heat.pdf (25) must be exact discrete adjoints:
//     u . (Q_uchi chi)  ==  chi . (Q_uchi^T u)
// Same role as the volume adjoint test: it catches a dropped surface jacobian, a
// normal component swapped between scatter and gather, and a sign flip in one
// direction only.
TEST(ThermoelasticKernel, InterfaceCouplingIsSelfAdjoint)
{
    libgll::initialize();
    InterfacePatch p;

    const auto chi = random_vec(NGLLEM, 77);
    const auto u   = random_vec(NGLLEM * NDIM, 88);

    std::vector<Real> force(NGLLEM * NDIM, 0.0);
    kernels::add_interface_normal_scatter(
        View<const Real,1>(chi.data(), NGLLEM),
        p.face_ielem, p.gll_nodes, p.face_ielem, p.gll_nodes, p.norm, p.jacoSFw,
        p.conn, 0, p.conn, 0, kNoKappa, {}, 0, 1.0,
        View<Real,2>(force.data(), NGLLEM, NDIM));

    std::vector<Real> out(NGLLEM, 0.0);
    kernels::add_interface_normal_gather(
        View<const Real,2>(u.data(), NGLLEM, NDIM),
        p.face_ielem, p.gll_nodes, p.face_ielem, p.gll_nodes, p.norm, p.jacoSFw,
        p.conn, 0, p.conn, 0, kNoKappa, {}, 0, 1.0,
        View<Real,1>(out.data(), NGLLEM));

    Real lhs = 0, rhs = 0;
    for(int i = 0; i < NGLLEM * NDIM; ++i) lhs += u[i] * force[i];
    for(int q = 0; q < NGLLEM; ++q)        rhs += chi[q] * out[q];

    EXPECT_GT(std::abs(lhs), 1e-2) << "adjoint test is not exercising the operator";
    EXPECT_NEAR(lhs, rhs, kAdjointTol * std::max<Real>(1.0, std::abs(lhs)));
}

// The adjoint pair must survive a per-point coefficient (gamma_f for Q_theta_u)
// applied to BOTH sides, the coefficient must be exactly 3*kappa*alpha, and an
// empty kappa must mean exactly 1.
TEST(ThermoelasticKernel, InterfaceCoefficientIsAppliedOnBothSides)
{
    libgll::initialize();
    InterfacePatch p;

    // uniform first, with 3*kappa*alpha = 0.75 exactly representable
    std::vector<Real> kappa(NGLLEM, 2.0), alpha(NGLLEM, 0.125);
    auto kappa_v = View<const Real,2>(kappa.data(), 1, NGLLEM);
    auto alpha_v = View<const Real,2>(alpha.data(), 1, NGLLEM);

    const auto chi = random_vec(NGLLEM, 99);
    std::vector<Real> with_coef(NGLLEM * NDIM, 0.0), with_empty(NGLLEM * NDIM, 0.0);

    kernels::add_interface_normal_scatter(
        View<const Real,1>(chi.data(), NGLLEM),
        p.face_ielem, p.gll_nodes, p.face_ielem, p.gll_nodes, p.norm, p.jacoSFw,
        p.conn, 0, p.conn, 0, kappa_v, alpha_v, 0, 1.0,
        View<Real,2>(with_coef.data(), NGLLEM, NDIM));
    kernels::add_interface_normal_scatter(
        View<const Real,1>(chi.data(), NGLLEM),
        p.face_ielem, p.gll_nodes, p.face_ielem, p.gll_nodes, p.norm, p.jacoSFw,
        p.conn, 0, p.conn, 0, kNoKappa, {}, 0, 1.0,
        View<Real,2>(with_empty.data(), NGLLEM, NDIM));

    for(size_t i = 0; i < with_coef.size(); ++i) {
        EXPECT_NEAR(with_coef[i], 0.75 * with_empty[i], kAdjointTol)
            << "coefficient is not 3*kappa*alpha (or empty is not 1), component " << i;
    }

    // now a varying coefficient, and the adjoint identity again
    for(int q = 0; q < NGLLEM; ++q) { kappa[q] = 0.3 + 0.11 * q; alpha[q] = 1.0 + 0.02 * (q % 4); }
    const auto u = random_vec(NGLLEM * NDIM, 101);

    std::vector<Real> force(NGLLEM * NDIM, 0.0), out(NGLLEM, 0.0);
    kernels::add_interface_normal_scatter(
        View<const Real,1>(chi.data(), NGLLEM),
        p.face_ielem, p.gll_nodes, p.face_ielem, p.gll_nodes, p.norm, p.jacoSFw,
        p.conn, 0, p.conn, 0, kappa_v, alpha_v, 0, 1.0,
        View<Real,2>(force.data(), NGLLEM, NDIM));
    kernels::add_interface_normal_gather(
        View<const Real,2>(u.data(), NGLLEM, NDIM),
        p.face_ielem, p.gll_nodes, p.face_ielem, p.gll_nodes, p.norm, p.jacoSFw,
        p.conn, 0, p.conn, 0, kappa_v, alpha_v, 0, 1.0,
        View<Real,1>(out.data(), NGLLEM));

    Real lhs = 0, rhs = 0;
    for(int i = 0; i < NGLLEM * NDIM; ++i) lhs += u[i] * force[i];
    for(int q = 0; q < NGLLEM; ++q)        rhs += chi[q] * out[q];
    EXPECT_NEAR(lhs, rhs, kAdjointTol * std::max<Real>(1.0, std::abs(lhs)));
}

// Only the face nodes may be touched: a scatter that leaked into the element
// interior would double-count when several faces share an element.
TEST(ThermoelasticKernel, InterfaceTouchesOnlyItsFaceNodes)
{
    libgll::initialize();
    InterfacePatch p;

    std::vector<Real> chi(NGLLEM, 1.0), force(NGLLEM * NDIM, 0.0);
    kernels::add_interface_normal_scatter(
        View<const Real,1>(chi.data(), NGLLEM),
        p.face_ielem, p.gll_nodes, p.face_ielem, p.gll_nodes, p.norm, p.jacoSFw,
        p.conn, 0, p.conn, 0, kNoKappa, {}, 0, 1.0,
        View<Real,2>(force.data(), NGLLEM, NDIM));

    auto f = View<const Real,2>(force.data(), NGLLEM, NDIM);
    for(int k = 0; k < NGLL; ++k) {
    for(int j = 0; j < NGLL; ++j) {
    for(int i = 0; i < NGLL; ++i) {
        if(i == 0) continue;                       // this is the face itself
        const int q = i + NGLL * (j + NGLL * k);
        for(int d = 0; d < NDIM; ++d) EXPECT_EQ(f(q, d), 0.0) << "node " << q;
    }}}
}

// Separate input and output connectivities are what let the coupling operators
// read the solid solver's own numbering and write the temperature's, which
// differ in any coupled run. Two things can go wrong and only one of them is
// caught by symmetry: one connectivity could be used for both, or `conn_theta`
// and `conn_u` could be swapped. Renumbering the SOLID side only, and leaving the
// temperature in mesh numbering, distinguishes them -- with the two swapped the
// operator reads the wrong field entirely.
TEST(ThermoelasticKernel, ConnectivitiesRenumberOneSideOnly)
{
    libgll::initialize();
    OneElement el(0.7);

    // a non-trivial permutation of the solid dofs: mesh dof q -> solid dof
    // perm[q]. Reversal is enough and is its own inverse, which keeps the
    // expected values easy to state.
    std::vector<int> perm(NGLLEM);
    for(int q = 0; q < NGLLEM; ++q) perm[q] = NGLLEM - 1 - q;
    auto conn_perm = View<const int,2>(perm.data(), 1, NGLLEM);

    std::vector<Real> kappa(NGLLEM), alpha(NGLLEM, 0.4);
    for(int q = 0; q < NGLLEM; ++q) kappa[q] = 1.0 + 0.3 * q;
    auto kappa_v = View<const Real,2>(kappa.data(), 1, NGLLEM);
    auto alpha_v = View<const Real,2>(alpha.data(), 1, NGLLEM);

    const auto theta = random_vec(NGLLEM, 77);
    auto theta_v = View<const Real,1>(theta.data(), NGLLEM);

    // C_utheta: theta stays in mesh numbering, the force lands in solid numbering
    std::vector<Real> f_plain(NGLLEM * NDIM, 0.0), f_perm(NGLLEM * NDIM, 0.0);
    kernels::add_thermal_stress_force(theta_v, el.conn, el.conn,
        el.jacodet, el.jacomat, kappa_v, alpha_v, 1.0, 0, 1, 0,
        View<Real,2>(f_plain.data(), NGLLEM, NDIM));
    kernels::add_thermal_stress_force(theta_v, el.conn, conn_perm,
        el.jacodet, el.jacomat, kappa_v, alpha_v, 1.0, 0, 1, 0,
        View<Real,2>(f_perm.data(), NGLLEM, NDIM));

    auto fp = View<const Real,2>(f_plain.data(), NGLLEM, NDIM);
    auto fq = View<const Real,2>(f_perm.data(), NGLLEM, NDIM);
    Real fnorm = 0;
    for(int q = 0; q < NGLLEM; ++q) {
        for(int d = 0; d < NDIM; ++d) {
            fnorm = std::max(fnorm, std::abs(fp(q, d)));
            EXPECT_NEAR(fq(perm[q], d), fp(q, d),
                        kAdjointTol * std::max<Real>(1.0, std::abs(fp(q, d))))
                << "mesh dof " << q << " comp " << d;
        }
    }
    EXPECT_GT(fnorm, 1e-2) << "permutation test is not exercising the operator";

    // and the adjoint identity must survive the renumbering, with the connectivities
    // exchanged between the operator and its transpose
    const auto veloc = random_vec(NGLLEM * NDIM, 88);
    std::vector<Real> load(NGLLEM, 0.0);
    kernels::add_strain_rate_heat_solid(
        View<const Real,2>(veloc.data(), NGLLEM, NDIM), conn_perm, el.conn,
        el.jacodet, el.jacomat, kappa_v, alpha_v, 1.0, 0, 1, 0,
        View<Real,1>(load.data(), NGLLEM));

    Real lhs = 0, rhs = 0;
    for(int i = 0; i < NGLLEM * NDIM; ++i) lhs += veloc[i] * f_perm[i];
    for(int q = 0; q < NGLLEM; ++q)        rhs += theta[q] * load[q];
    EXPECT_GT(std::abs(lhs), 1e-2);
    EXPECT_NEAR(lhs, rhs, kAdjointTol * std::max<Real>(1.0, std::abs(lhs)));
}

// kappa, rho and the connectivities belong to a region and take the
// material-local ispec, while alpha_T and the geometry span the whole mesh and
// take ielem = ispec + offset. With one element and offset 0 the two are the
// same number and a swapped index is invisible, so this places the element at
// mesh position 1 behind a poisoned position 0 (and poisons the region's
// position 1): reading any array with the other's index picks up the poison.
TEST(ThermoelasticKernel, MaterialArraysUseIspecAndAlphaUsesIelem)
{
    libgll::initialize();
    OneElement el(0.8);

    // the same element twice, so mesh arrays are valid at ielem 0 and 1. The
    // region connectivity (conn_u, conn_chi) is real at ispec 0 and the mesh one
    // (conn_theta) at ielem 1; the other row of each is a reversal, so reading
    // either at the wrong index scrambles every node.
    std::vector<int>  conn_reg(2 * NGLLEM), conn_mesh(2 * NGLLEM);
    std::vector<Real> jd2(2 * NGLLEM), jm2(2 * NDIM * NDIM * NGLLEM);
    for(int q = 0; q < NGLLEM; ++q) {
        conn_reg[q]           = q;
        conn_reg[NGLLEM + q]  = NGLLEM - 1 - q;
        conn_mesh[q]          = NGLLEM - 1 - q;
        conn_mesh[NGLLEM + q] = q;
    }
    for(int e = 0; e < 2; ++e) {
        std::copy(el.jacodet_v.begin(), el.jacodet_v.end(), jd2.begin() + e * NGLLEM);
        std::copy(el.jacomat_v.begin(), el.jacomat_v.end(),
                  jm2.begin() + e * NDIM * NDIM * NGLLEM);
    }
    auto creg  = View<const int,2>(conn_reg.data(), 2, NGLLEM);
    auto cmesh = View<const int,2>(conn_mesh.data(), 2, NGLLEM);
    auto jd_v   = View<const Real,2>(jd2.data(), 2, NGLLEM);
    auto jm_v   = View<const Real,4>(jm2.data(), 2, NDIM, NDIM, NGLLEM);

    constexpr Real poison = 1000.0;
    std::vector<Real> kappa(NGLLEM), rho(NGLLEM), alpha(NGLLEM);
    for(int q = 0; q < NGLLEM; ++q) {
        kappa[q] = 1.0 + 0.1 * q; rho[q] = 0.8 + 0.03 * (q % 4); alpha[q] = 0.2 + 0.02 * (q % 6);
    }
    // region arrays: real at ispec 0, poison at 1; alpha: poison at ielem 0, real at 1
    std::vector<Real> kappa2(2 * NGLLEM, poison), rho2(2 * NGLLEM, poison), alpha2(2 * NGLLEM, poison);
    std::copy(kappa.begin(), kappa.end(), kappa2.begin());
    std::copy(rho.begin(), rho.end(), rho2.begin());
    std::copy(alpha.begin(), alpha.end(), alpha2.begin() + NGLLEM);

    auto k1 = View<const Real,2>(kappa.data(), 1, NGLLEM);
    auto r1 = View<const Real,2>(rho.data(), 1, NGLLEM);
    auto a1 = View<const Real,2>(alpha.data(), 1, NGLLEM);
    auto k2 = View<const Real,2>(kappa2.data(), 2, NGLLEM);
    auto r2 = View<const Real,2>(rho2.data(), 2, NGLLEM);
    auto a2 = View<const Real,2>(alpha2.data(), 2, NGLLEM);

    const auto sv = random_vec(NGLLEM, 13);
    const auto vv = random_vec(NGLLEM * NDIM, 14);
    auto s1 = View<const Real,1>(sv.data(), NGLLEM);
    auto v2 = View<const Real,2>(vv.data(), NGLLEM, NDIM);

    auto expect_same = [](const std::vector<Real> &ref, const std::vector<Real> &got,
                          const char *what) {
        for(size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(got[i], ref[i], kAdjointTol * std::max<Real>(1.0, std::abs(ref[i])))
                << what << " entry " << i;
        }
    };

    {   // C_utheta
        std::vector<Real> ref(NGLLEM * NDIM, 0), got(NGLLEM * NDIM, 0);
        kernels::add_thermal_stress_force(s1, el.conn, el.conn, el.jacodet, el.jacomat,
            k1, a1, 1.0, 0, 1, 0, View<Real,2>(ref.data(), NGLLEM, NDIM));
        kernels::add_thermal_stress_force(s1, cmesh, creg, jd_v, jm_v,
            k2, a2, 1.0, 0, 1, 1, View<Real,2>(got.data(), NGLLEM, NDIM));
        expect_same(ref, got, "add_thermal_stress_force");
    }
    {   // C_utheta^T
        std::vector<Real> ref(NGLLEM, 0), got(NGLLEM, 0);
        kernels::add_strain_rate_heat_solid(v2, el.conn, el.conn, el.jacodet, el.jacomat,
            k1, a1, 1.0, 0, 1, 0, View<Real,1>(ref.data(), NGLLEM));
        kernels::add_strain_rate_heat_solid(v2, creg, cmesh, jd_v, jm_v,
            k2, a2, 1.0, 0, 1, 1, View<Real,1>(got.data(), NGLLEM));
        expect_same(ref, got, "add_strain_rate_heat_solid");
    }
    {   // C_chitheta
        std::vector<Real> ref(NGLLEM, 0), got(NGLLEM, 0);
        kernels::add_thermo_acoustic_coupling(s1, el.conn, el.conn, el.jacodet,
            a1, 1.0, 0, 1, 0, View<Real,1>(ref.data(), NGLLEM));
        kernels::add_thermo_acoustic_coupling(s1, cmesh, creg, jd_v,
            a2, 1.0, 0, 1, 1, View<Real,1>(got.data(), NGLLEM));
        expect_same(ref, got, "add_thermo_acoustic_coupling");
    }
    {   // C_thetachi
        std::vector<Real> ref(NGLLEM, 0), got(NGLLEM, 0);
        kernels::add_strain_rate_heat_fluid(s1, el.conn, el.conn, el.jacodet, el.jacomat,
            k1, r1, a1, 1.0, 0, 1, 0, View<Real,1>(ref.data(), NGLLEM));
        kernels::add_strain_rate_heat_fluid(s1, creg, cmesh, jd_v, jm_v,
            k2, r2, a2, 1.0, 0, 1, 1, View<Real,1>(got.data(), NGLLEM));
        expect_same(ref, got, "add_strain_rate_heat_fluid");
    }
    {   // Q_theta_u: the face names mesh element 1, and kappa is read at 1 - offset
        InterfacePatch p;
        const std::vector<int> ielem1{1};
        const auto fe1 = View<const int,1>(ielem1.data(), 1);
        std::vector<Real> ref(NGLLEM, 0), got(NGLLEM, 0);
        kernels::add_interface_normal_gather(v2,
            p.face_ielem, p.gll_nodes, p.face_ielem, p.gll_nodes, p.norm, p.jacoSFw,
            p.conn, 0, p.conn, 0, k1, a1, 0, 1.0, View<Real,1>(ref.data(), NGLLEM));
        kernels::add_interface_normal_gather(v2,
            fe1, p.gll_nodes, fe1, p.gll_nodes, p.norm, p.jacoSFw,
            creg, 1, creg, 1, k2, a2, 1, 1.0, View<Real,1>(got.data(), NGLLEM));
        expect_same(ref, got, "add_interface_normal_gather");
    }
}
