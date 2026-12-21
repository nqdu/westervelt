#include "gtest/gtest.h"

#include "constants.hpp"
#include "kernels/gravity.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using namespace WaveSem3D;
using namespace constants;

namespace {

// One element, jacomat = I, jacodet = 1, so physical coordinates are the
// reference ones and the element is exactly [-1,1]^3.
struct UnitElement {
    std::vector<int>  conn;
    std::vector<Real> jacodet;
    std::vector<Real> jacomat;

    UnitElement() {
        conn.resize(NGLLEM);
        jacodet.assign(NGLLEM, 1.0);
        jacomat.assign(NDIM * NDIM * NGLLEM, 0.0);
        for(int q = 0; q < NGLLEM; ++q) {
            conn[q] = q;
            for(int d = 0; d < NDIM; ++d) {
                jacomat[(d * NDIM + d) * NGLLEM + q] = 1.0;
            }
        }
    }

    static int idx(int iz, int iy, int ix) {
        return (iz * NGLLY + iy) * NGLLX + ix;
    }
};

} // namespace

// Every element in these tests is a finite (GLL) element. is_inf_elem is a
// required argument and is read without a bounds check, so it has to be a real
// one-element array rather than an empty view.
static View<const uint8_t,1> kFinite()
{
    static const uint8_t flag = 0;
    return View<const uint8_t,1>(&flag, 1);
}

TEST(GravityKernel, ConstantFieldHasZeroStiffness)
{
    libgll::initialize();
    UnitElement e;

    std::vector<Real> x(NGLLEM, 3.0), y(NGLLEM, 0.0);
    kernels::add_poisson_stiffness(
        View<Real,1>(x.data(), NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        kFinite(),
        View<Real,1>(y.data(), NGLLEM),
        0, 1, false);

    for(int q = 0; q < NGLLEM; ++q) {
        EXPECT_NEAR(y[q], 0.0, 1e-5) << "at node " << q;
    }
}

TEST(GravityKernel, InfiniteElementConstantFieldHasZeroStiffness)
{
    // The GRL radial path must annihilate a constant field, exactly like the
    // finite GLL path: a constant has zero gradient whatever the radial basis.
    libgll::initialize();
    libgrl::initialize();
    UnitElement e;

    std::vector<uint8_t> inf(1, 1);
    std::vector<Real> x(NGLLEM, 3.0), y(NGLLEM, 0.0);
    kernels::add_poisson_stiffness(
        View<Real,1>(x.data(), NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<const uint8_t,1>(inf.data(), 1),
        View<Real,1>(y.data(), NGLLEM),
        0, 1, false);

    for(int q = 0; q < NGLLEM; ++q) {
        EXPECT_NEAR(y[q], 0.0, 1e-5) << "at node " << q;
    }
}

TEST(GravityKernel, RecoversTheLaplacianOnAQuadratic)
{
    libgll::initialize();
    UnitElement e;

    // x = X^2 + Y^2 + Z^2, whose Laplacian is 2*NDIM = 6
    std::vector<Real> x(NGLLEM, 0.0), y(NGLLEM, 0.0);
    for(int iz = 0; iz < NGLLZ; ++iz) {
    for(int iy = 0; iy < NGLLY; ++iy) {
    for(int ix = 0; ix < NGLLX; ++ix) {
        const Real X = libgll::knots[ix];
        const Real Y = libgll::knots[iy];
        const Real Z = libgll::knots[iz];
        x[UnitElement::idx(iz,iy,ix)] = X*X + Y*Y + Z*Z;
    }}}

    kernels::add_poisson_stiffness(
        View<Real,1>(x.data(), NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        kFinite(),
        View<Real,1>(y.data(), NGLLEM),
        0, 1, false);

    // add_poisson_stiffness returns +K x, so y/w is the negative Laplacian of x
    // at the interior nodes, where no surface term of the integration by parts
    // contributes.
    for(int iz = 1; iz < NGLLZ-1; ++iz) {
    for(int iy = 1; iy < NGLLY-1; ++iy) {
    for(int ix = 1; ix < NGLLX-1; ++ix) {
        const int q = UnitElement::idx(iz,iy,ix);
        const Real lap = -y[q] / libgll::wgll_elem[q];
        EXPECT_NEAR(lap, 6.0, 1e-4) << "at GLL node (" << ix << "," << iy << "," << iz << ")";
    }}}
}

TEST(GravityKernel, MassSourceIntegratesDensity)
{
    libgll::initialize();
    UnitElement e;

    // int rho psi_i dV over the unit element = rho * w_i, so the assembled mass
    // load must be -4 pi G * rho * w_i at every node.
    const Real rho = 2.0, four_pi_G = 0.5;
    std::vector<Real> rho_vec(NGLLEM, rho), y(NGLLEM, 0.0);
    kernels::assemble_poisson_mass_source(
        View<Real,2>(rho_vec.data(), 1, NGLLEM),
        four_pi_G,
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        kFinite(),
        View<Real,1>(y.data(), NGLLEM),
        0, 1, false);

    for(int q = 0; q < NGLLEM; ++q) {
        EXPECT_NEAR(y[q], -four_pi_G * rho * libgll::wgll_elem[q], 1e-5) << "at node " << q;
    }
}

namespace {

// shapes for one element, mesh element order
struct GravityFields {
    std::vector<Real> rho;
    std::vector<Real> g;        // NODAL (NGLLEM,NDIM); node id == GLL id here
    std::vector<Real> H;        // (1,NDIM,NDIM,NGLLEM), H(e,i,j,q) = d_j g_i
    std::vector<Real> grad_phi; // (1,NDIM,NGLLEM)

    GravityFields()
        : rho(NGLLEM, 0.0),
          g(NDIM * NGLLEM, 0.0),
          H(NDIM * NDIM * NGLLEM, 0.0),
          grad_phi(NDIM * NGLLEM, 0.0) {}
};

} // namespace

TEST(GravityForceKernel, PotentialGradientIsADiagonalLoad)
{
    libgll::initialize();
    UnitElement e;
    GravityFields f;

    const Real rho = 2.5;
    std::fill(f.rho.begin(), f.rho.end(), rho);
    // grad(phi) = (1,2,3), constant
    for(int q = 0; q < NGLLEM; ++q) {
        f.grad_phi[0*NGLLEM + q] = 1.0;
        f.grad_phi[1*NGLLEM + q] = 2.0;
        f.grad_phi[2*NGLLEM + q] = 3.0;
    }

    std::vector<Real> displ(NDIM * NGLLEM, 0.0);
    std::vector<Real> force(NDIM * NGLLEM, 0.0);

    kernels::add_gravity_force_el(
        View<Real,2>(displ.data(), NGLLEM, NDIM),
        View<Real,2>(f.rho.data(), 1, NGLLEM),
        View<Real,4>(f.H.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,3>(f.grad_phi.data(), 1, NDIM, NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    const Real gp[NDIM] = {1.0, 2.0, 3.0};
    for(int q = 0; q < NGLLEM; ++q) {
        for(int i = 0; i < NDIM; ++i) {
            EXPECT_NEAR(force[q*NDIM + i], -rho * libgll::wgll_elem[q] * gp[i], 1e-5)
                << "component " << i << " node " << q;
        }
    }
}

// grad(p0) = rho g at the GLL points, shape (1,NDIM,NGLLEM); g is nodal and
// node id == GLL id on the unit element
static std::vector<Real> hydrostatic_grad_p0(const GravityFields &f)
{
    std::vector<Real> gp(NDIM * NGLLEM);
    for(int q = 0; q < NGLLEM; ++q)
        for(int i = 0; i < NDIM; ++i)
            gp[i*NGLLEM + q] = f.rho[q] * f.g[q*NDIM + i];
    return gp;
}

// Eq. (107) has ONE gravity-prestress divergence, assembled by
// add_prestress_force_el. add_gravity_force_el used to add the hydrostatic
// form of the same tensor on top of it, which doubled the term in the coupled
// step; it must now contribute the two pointwise loads and nothing else. With
// H = 0 and grad(phi) = 0 those loads vanish, so any force left is a Gamma
// divergence that should not be there. A divergence of a non-uniform Gamma is
// non-zero node by node, which is what makes this a real check.
TEST(GravityForceKernel, GravityLoadsCarryNoGammaDivergence)
{
    libgll::initialize();
    UnitElement e;
    GravityFields f;

    std::fill(f.rho.begin(), f.rho.end(), 3.0);
    std::vector<Real> displ(NDIM * NGLLEM, 0.0);
    for(int iz = 0; iz < NGLLZ; ++iz)
        for(int iy = 0; iy < NGLLY; ++iy)
            for(int ix = 0; ix < NGLLX; ++ix) {
                const int q = UnitElement::idx(iz,iy,ix);
                displ[q*NDIM + 0] = static_cast<Real>(libgll::knots[ix]);
                displ[q*NDIM + 1] = static_cast<Real>(libgll::knots[iz]);
                displ[q*NDIM + 2] = 1.0;
            }
    std::vector<Real> force(NDIM * NGLLEM, 0.0);

    kernels::add_gravity_force_el(
        View<Real,2>(displ.data(), NGLLEM, NDIM),
        View<Real,2>(f.rho.data(), 1, NGLLEM),
        View<Real,4>(f.H.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,3>(f.grad_phi.data(), 1, NDIM, NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    for(size_t i = 0; i < force.size(); ++i) EXPECT_EQ(force[i], Real(0)) << "entry " << i;
}

TEST(GravityForceKernel, GammaDivergenceConservesTotalForce)
{
    libgll::initialize();
    UnitElement e;
    GravityFields f;

    std::fill(f.rho.begin(), f.rho.end(), 3.0);
    // uniform g and s give a uniform Gamma, whose weak divergence integrates to
    // zero over the element: sum of all test functions is 1, so the total force
    // must vanish.
    for(int q = 0; q < NGLLEM; ++q) {
        f.g[q*NDIM + 0] = 1.0;
        f.g[q*NDIM + 1] = -2.0;
        f.g[q*NDIM + 2] = 0.5;
    }
    std::vector<Real> displ(NDIM * NGLLEM, 0.0);
    for(int q = 0; q < NGLLEM; ++q) {
        displ[q*NDIM + 0] = 1.0;
        displ[q*NDIM + 1] = 2.0;
        displ[q*NDIM + 2] = -1.0;
    }
    std::vector<Real> force(NDIM * NGLLEM, 0.0);

    // hydrostatic reference, grad(p0) = rho g: Gamma_p,S = rho[(s.g)I - s(x)g]
    const auto grad_p0 = hydrostatic_grad_p0(f);
    kernels::add_prestress_force_el(
        View<const Real,2>(displ.data(), NGLLEM, NDIM),
        View<const Real,3>(grad_p0.data(), 1, NDIM, NGLLEM),
        View<const int,2>(e.conn.data(), 1, NGLLEM),
        View<const Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<const Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    Real total = 0.0;
    for(size_t i = 0; i < force.size(); ++i) total += force[i];
    EXPECT_NEAR(total, 0.0, 1e-4);
}

TEST(Coriolis, BlockInverseInvertsTheCoriolisOperator)
{
    libgll::initialize();

    const Real omega[3] = {0.3, -0.7, 1.1};
    const Real dt = 0.05;
    const int nn = 3;

    // a0 = (I + dt[Omega]x) a  <=>  a = (I + dt[Omega]x)^-1 a0
    std::vector<Real> a0 = {1.0, 2.0, 3.0,  -0.5, 0.25, 4.0,  2.0, 0.0, -1.0};
    std::vector<Real> a = a0;
    View<Real,2> av(a.data(), nn, NDIM);
    kernels::apply_coriolis_block_inverse(av, omega, dt, false);

    for(int n = 0; n < nn; ++n) {
        const Real ax = a[n*NDIM+0], ay = a[n*NDIM+1], az = a[n*NDIM+2];
        const Real cx = omega[1]*az - omega[2]*ay;
        const Real cy = omega[2]*ax - omega[0]*az;
        const Real cz = omega[0]*ay - omega[1]*ax;
        EXPECT_NEAR(ax + dt*cx, a0[n*NDIM+0], 1e-5);
        EXPECT_NEAR(ay + dt*cy, a0[n*NDIM+1], 1e-5);
        EXPECT_NEAR(az + dt*cz, a0[n*NDIM+2], 1e-5);
    }
}

TEST(Coriolis, ForceKernelTakesNodalVelocity)
{
    libgll::initialize();
    UnitElement e;

    const Real omega[3] = {0.3, -0.7, 1.1};
    const Real rho = 2.0;

    std::vector<Real> v(NGLLEM * NDIM), w(NGLLEM, rho), force(NGLLEM * NDIM, 0.0);
    for(int q = 0; q < NGLLEM; ++q) {
        v[q*NDIM+0] = 1.0 + 0.01 * q;
        v[q*NDIM+1] = -0.5;
        v[q*NDIM+2] = 0.25;
    }

    kernels::add_coriolis_force_el(
        View<Real,2>(v.data(), NGLLEM, NDIM),      // nodal velocity
        View<Real,2>(w.data(), 1, NGLLEM),         // weight rho per GLL
        omega,
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    for(int q = 0; q < NGLLEM; ++q) {
        const Real vx = v[q*NDIM+0], vy = v[q*NDIM+1], vz = v[q*NDIM+2];
        const Real cx = omega[1]*vz - omega[2]*vy;
        const Real cy = omega[2]*vx - omega[0]*vz;
        const Real cz = omega[0]*vy - omega[1]*vx;
        const Real Jw = libgll::wgll_elem[q]; // jacodet = 1
        EXPECT_NEAR(force[q*NDIM+0], -2.0*rho*Jw*cx, 1e-5);
        EXPECT_NEAR(force[q*NDIM+1], -2.0*rho*Jw*cy, 1e-5);
        EXPECT_NEAR(force[q*NDIM+2], -2.0*rho*Jw*cz, 1e-5);
    }
}

// ---------------------------------------------------------------------------
//  The gravity tensors Gamma_ji = dg delta_ji - a_j b_i are NOT symmetric.
//  Storing one in the elastic kernel's Voigt-6 slots silently symmetrises it,
//  which drops the antisymmetric part of the divergence. The two tests below
//  are built so that the symmetric store gives exactly HALF the right answer:
//  every earlier test in this file uses a spatially constant q or s, whose
//  Gamma is constant and whose divergence therefore vanishes either way.
//
//  Take b = g constant and a linear, with a.b == 0 everywhere:
//      d_j Gamma_ji = d_i (a.b) - (div a) b_i = -(div a) b_i.
//  With a = (x,0,0) and b = (0,1,0): div a = 1, a.b = 0, so the divergence is
//  exactly (0,-1,0). Symmetrising a_j b_i -> (a_j b_i + a_i b_j)/2 turns that
//  into (0,-1/2,0), since b.grad(a_i) = d_y a_i = 0 for this field.
//
//  The kernels assemble -int Gamma_ji d_j psi_i, which for a basis function
//  supported strictly inside the element is +int (d_j Gamma_ji) psi_i, and GLL
//  quadrature makes that (d_j Gamma_ji)(x_n) w_n at the interior node n.
// ---------------------------------------------------------------------------

namespace {

// interior nodes only: a basis function touching the element face picks up the
// surface term of the integration by parts, which this identity excludes
bool is_interior_node(int q)
{
    const int iz = q / (NGLLX * NGLLY);
    const int iy = (q - iz * NGLLX * NGLLY) / NGLLX;
    const int ix = q - iz * NGLLX * NGLLY - iy * NGLLX;
    return ix > 0 && ix < NGLLX - 1 && iy > 0 && iy < NGLLY - 1
        && iz > 0 && iz < NGLLZ - 1;
}

} // namespace

TEST(GravityForceKernel, SolidGammaDivergenceUsesTheFullNonSymmetricTensor)
{
    libgll::initialize();
    UnitElement e;
    GravityFields f;

    std::fill(f.rho.begin(), f.rho.end(), 1.0);
    for(int q = 0; q < NGLLEM; ++q) {
        f.g[q*NDIM + 0] = 0.0;
        f.g[q*NDIM + 1] = 1.0;
        f.g[q*NDIM + 2] = 0.0;
    }

    // NODAL displacement s = (x, 0, 0); conn[q] == q here
    std::vector<Real> displ(NGLLEM * NDIM, 0.0);
    for(int iz = 0; iz < NGLLZ; ++iz)
        for(int iy = 0; iy < NGLLY; ++iy)
            for(int ix = 0; ix < NGLLX; ++ix)
                displ[UnitElement::idx(iz,iy,ix)*NDIM + 0] =
                    static_cast<Real>(libgll::knots[ix]);

    std::vector<Real> force(NGLLEM * NDIM, 0.0);
    // hydrostatic reference, grad(p0) = rho g: Gamma_p,S = rho[(s.g)I - s(x)g]
    const auto grad_p0 = hydrostatic_grad_p0(f);
    kernels::add_prestress_force_el(
        View<const Real,2>(displ.data(), NGLLEM, NDIM),
        View<const Real,3>(grad_p0.data(), 1, NDIM, NGLLEM),
        View<const int,2>(e.conn.data(), 1, NGLLEM),
        View<const Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<const Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    int checked = 0;
    for(int q = 0; q < NGLLEM; ++q) {
        if(!is_interior_node(q)) continue;
        const Real wq = libgll::wgll_elem[q];
        EXPECT_NEAR(force[q*NDIM + 0],  0.0,    1e-5 + 1e-3*wq) << "x at node " << q;
        EXPECT_NEAR(force[q*NDIM + 1], -1.0*wq, 1e-5 + 1e-3*wq) << "y at node " << q;
        EXPECT_NEAR(force[q*NDIM + 2],  0.0,    1e-5 + 1e-3*wq) << "z at node " << q;
        ++checked;
    }
    EXPECT_GT(checked, 0);
}

// ---------------------------------------------------------------------------
//  Eulerian-pressure potential (Elasto_Gravity.pdf): the fluid
//  kernels of Eqs. (98)-(106). The unit element has node id == GLL id, and the
//  fluid batch starts at mesh element 0.
// ---------------------------------------------------------------------------

namespace {

Real knot_x(int q) { return static_cast<Real>(libgll::knots[q % NGLLX]); }

struct AuxCase {
    std::vector<Real> dchi, ddchi, w_dot, q, kg, A, rho, g, grad_phi, w_ddot;
    AuxCase()
        : dchi(NGLLEM, 0.0), ddchi(NGLLEM, 0.0), w_dot(NDIM*NGLLEM, 0.0),
          q(NDIM*NGLLEM, 0.0), kg(NDIM*NGLLEM, 0.0), A(NDIM*NGLLEM, 0.0),
          rho(NGLLEM, 1.0), g(NGLLEM*NDIM, 0.0), grad_phi(NDIM*NGLLEM, 0.0),
          w_ddot(NDIM*NGLLEM, -999.0) {}

    void run(const UnitElement &e, Real half_dt, const Real omega[3], Real dt) {
        kernels::gasi_aux_acceleration(
            View<Real,1>(dchi.data(), NGLLEM), View<Real,1>(ddchi.data(), NGLLEM), half_dt,
            View<Real,3>(w_dot.data(), 1, NDIM, NGLLEM), View<Real,3>(q.data(), 1, NDIM, NGLLEM),
            View<Real,3>(kg.data(), 1, NDIM, NGLLEM), View<Real,3>(A.data(), 1, NDIM, NGLLEM),
            View<Real,2>(rho.data(), 1, NGLLEM), View<Real,2>(g.data(), NGLLEM, NDIM),
            View<Real,3>(grad_phi.data(), 1, NDIM, NGLLEM),
            View<int,2>(const_cast<int*>(e.conn.data()), 1, NGLLEM),
            View<int,2>(const_cast<int*>(e.conn.data()), 1, NGLLEM),
            View<Real,4>(const_cast<Real*>(e.jacomat.data()), 1, NDIM, NDIM, NGLLEM),
            omega, dt, View<Real,3>(w_ddot.data(), 1, NDIM, NGLLEM), 0, 1, false);
    }
    Real a(int i, int qq) const { return w_ddot[i*NGLLEM + qq]; }
};

} // namespace

// Coriolis on the CORRECTED chi_dot_{n+1} = dchi + dt/2 chi_ddot (Eq. 169),
// followed by the exact (I + dt[Omega]x)^-1 of Eq. (171)
TEST(GasiFluid, AuxAccelerationUsesTheCorrectedChiDot)
{
    libgll::initialize();
    UnitElement e;
    AuxCase c;
    // dchi = 0, ddchi = x  =>  grad(chi_dot_{n+1}) = (half_dt,0,0); kg = 0 so
    // chi_ddot enters nowhere else
    for(int qq = 0; qq < NGLLEM; ++qq) c.ddchi[qq] = knot_x(qq);
    const Real half_dt = 0.5, dt = 0.1;
    const Real omega[3] = {0.0, 0.0, 1.0};
    c.run(e, half_dt, omega, dt);

    // r = -2 Omega x (0.5,0,0) = (0,-1,0); Omega x r = (1,0,0); Omega.r = 0
    const Real den = 1.0 + dt*dt;
    for(int qq = 0; qq < NGLLEM; ++qq) {
        EXPECT_NEAR(c.a(0,qq), -dt * 1.0 / den, 1e-5) << "x at node " << qq;
        EXPECT_NEAR(c.a(1,qq), -1.0 / den,      1e-5) << "y at node " << qq;
        EXPECT_NEAR(c.a(2,qq),  0.0,            1e-6) << "z at node " << qq;
    }
}

// the predictor velocity v* of u enters the same cross product
TEST(GasiFluid, AuxAccelerationIncludesTheAuxiliaryVelocity)
{
    libgll::initialize();
    UnitElement e;
    AuxCase c;
    for(int qq = 0; qq < NGLLEM; ++qq) c.w_dot[0*NGLLEM + qq] = 1.0;  // v* = (1,0,0)
    const Real omega[3] = {0.0, 0.0, 2.0};
    const Real dt = 0.05;
    c.run(e, 0.025, omega, dt);

    // r = -2 Omega x v* = (0,-4,0); check (I + dt[Omega]x) a == r
    for(int qq = 0; qq < NGLLEM; ++qq) {
        const Real a0 = c.a(0,qq), a1 = c.a(1,qq), a2 = c.a(2,qq);
        const Real r0 = a0 + dt*(omega[1]*a2 - omega[2]*a1);
        const Real r1 = a1 + dt*(omega[2]*a0 - omega[0]*a2);
        const Real r2 = a2 + dt*(omega[0]*a1 - omega[1]*a0);
        EXPECT_NEAR(r0,  0.0, 1e-5) << "node " << qq;
        EXPECT_NEAR(r1, -4.0, 1e-5) << "node " << qq;
        EXPECT_NEAR(r2,  0.0, 1e-5) << "node " << qq;
    }
}

// without rotation: u.. = -b g chi_ddot - g (A.q) - rho grad(phi), b g = rho kg
TEST(GasiFluid, AuxAccelerationGravityTerms)
{
    libgll::initialize();
    UnitElement e;
    AuxCase c;
    const Real rho = 2.0, kz = 0.3, ax = 0.7, qx = 1.5, g0 = 9.0, cdd = 4.0, px = 0.25;
    for(int qq = 0; qq < NGLLEM; ++qq) {
        c.rho[qq] = rho;
        c.ddchi[qq] = cdd;
        c.kg[2*NGLLEM + qq] = kz;
        c.A[0*NGLLEM + qq] = ax;
        c.q[0*NGLLEM + qq] = qx;
        c.g[qq*NDIM + 2] = -g0;
        c.grad_phi[0*NGLLEM + qq] = px;
    }
    const Real omega[3] = {0.0, 0.0, 0.0};
    c.run(e, 0.01, omega, 0.02);

    for(int qq = 0; qq < NGLLEM; ++qq) {
        EXPECT_NEAR(c.a(0,qq), -rho * px, 1e-5) << "node " << qq;
        EXPECT_NEAR(c.a(1,qq), 0.0, 1e-6) << "node " << qq;
        EXPECT_NEAR(c.a(2,qq), -rho * kz * cdd + g0 * ax * qx, 1e-4) << "node " << qq;
    }
}

// Eq. (105): +int kappa^-1 (q.g) psi is a diagonal load; with u = 0 and
// chi = x it is w_q kg_x at every node
TEST(GasiFluid, ScalarGravityLoadIsDiagonal)
{
    libgll::initialize();
    UnitElement e;
    std::vector<Real> chi(NGLLEM), w(NDIM*NGLLEM, 0.0), rho(NGLLEM, 1.3),
                      kg(NDIM*NGLLEM, 0.0), force(NGLLEM, 0.0);
    for(int qq = 0; qq < NGLLEM; ++qq) {
        chi[qq] = knot_x(qq);
        kg[0*NGLLEM + qq] = 0.8;
        kg[1*NGLLEM + qq] = 5.0;   // grad(chi) has no y part, so this must not show
    }
    kernels::add_fluid_scalar_gravity_force(
        View<Real,1>(chi.data(), NGLLEM), View<Real,3>(w.data(), 1, NDIM, NGLLEM),
        View<Real,2>(rho.data(), 1, NGLLEM), View<Real,3>(kg.data(), 1, NDIM, NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM), View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,1>(force.data(), NGLLEM), 0, 1, 0, false);
    for(int qq = 0; qq < NGLLEM; ++qq) {
        EXPECT_NEAR(force[qq], libgll::wgll_elem[qq] * 0.8, 1e-5) << "node " << qq;
    }
}

// -int rho^-1 u.grad(psi) = +int rho^-1 div(u) psi at interior nodes; u = (x,0,0)
TEST(GasiFluid, ScalarGravityTakesTheDivergenceOfU)
{
    libgll::initialize();
    UnitElement e;
    std::vector<Real> chi(NGLLEM, 0.0), w(NDIM*NGLLEM, 0.0), rho(NGLLEM, 2.0),
                      kg(NDIM*NGLLEM, 0.0), force(NGLLEM, 0.0);
    for(int qq = 0; qq < NGLLEM; ++qq) w[0*NGLLEM + qq] = knot_x(qq);
    kernels::add_fluid_scalar_gravity_force(
        View<Real,1>(chi.data(), NGLLEM), View<Real,3>(w.data(), 1, NDIM, NGLLEM),
        View<Real,2>(rho.data(), 1, NGLLEM), View<Real,3>(kg.data(), 1, NDIM, NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM), View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,1>(force.data(), NGLLEM), 0, 1, 0, false);
    for(int qq = 0; qq < NGLLEM; ++qq) {
        if(!is_interior_node(qq)) continue;
        EXPECT_NEAR(force[qq], 0.5 * libgll::wgll_elem[qq], 1e-5) << "node " << qq;
    }
}

// Eq. (104): the solid gets +rho_F (n.s) g jacow on Sigma_FS, from the SOLID s
TEST(GasiFluid, InterfaceTractionUsesTheSolidNormalDisplacement)
{
    libgll::initialize();
    UnitElement e;
    std::vector<int> faces = {0}, gll_nodes(NGLLSF), ig2local(NGLLEM);
    std::vector<Real> norm(NGLLSF*NDIM, 0.0), jacow(NGLLSF, 1.0),
                      displ(NGLLEM*NDIM, 0.0), rho(NGLLEM, 3.0),
                      g(NGLLEM*NDIM, 0.0), force(NGLLEM*NDIM, 0.0);
    for(int i = 0; i < NGLLSF; ++i) {
        gll_nodes[i] = i;                 // the z = -1 face of the unit element
        norm[i*NDIM + 2] = 1.0;
        jacow[i] = 0.5;
    }
    for(int qq = 0; qq < NGLLEM; ++qq) {
        ig2local[qq] = qq;
        displ[qq*NDIM + 0] = 7.0;          // tangential: must not contribute
        displ[qq*NDIM + 2] = 2.0;
        g[qq*NDIM + 0] = 1.0;
        g[qq*NDIM + 2] = -4.0;
    }
    kernels::add_interface_gravity_force_ac2el(
        View<int,1>(faces.data(), 1), View<int,2>(gll_nodes.data(), 1, NGLLSF),
        View<Real,3>(norm.data(), 1, NGLLSF, NDIM), View<Real,2>(jacow.data(), 1, NGLLSF),
        View<int,2>(e.conn.data(), 1, NGLLEM), View<int,1>(ig2local.data(), NGLLEM),
        View<Real,2>(displ.data(), NGLLEM, NDIM), View<Real,2>(rho.data(), 1, NGLLEM),
        View<Real,2>(g.data(), NGLLEM, NDIM), View<Real,2>(force.data(), NGLLEM, NDIM),
        1, false);
    for(int qq = 0; qq < NGLLEM; ++qq) {
        const Real c = (qq < NGLLSF) ? 0.5 * 3.0 * 2.0 : 0.0;
        EXPECT_NEAR(force[qq*NDIM + 0],  c * 1.0, 1e-6) << "node " << qq;
        EXPECT_NEAR(force[qq*NDIM + 1],  0.0,     1e-6) << "node " << qq;
        EXPECT_NEAR(force[qq*NDIM + 2], -c * 4.0, 1e-6) << "node " << qq;
    }
}

// Eq. (98): A = grad(ln rho) - rho kappa^-1 g, kg = kappa^-1 g; rho = exp(x)
TEST(GasiFluid, CoefficientsFromDensityAndBulkModulus)
{
    libgll::initialize();
    UnitElement e;
    std::vector<Real> rho(NGLLEM), kappa(NGLLEM, 2.0), g(NGLLEM*NDIM, 0.0),
                      kg(NDIM*NGLLEM), A(NDIM*NGLLEM);
    for(int qq = 0; qq < NGLLEM; ++qq) {
        rho[qq] = std::exp(knot_x(qq));
        g[qq*NDIM + 2] = -1.0;
    }
    kernels::gasi_fluid_coefficients(
        View<Real,2>(rho.data(), 1, NGLLEM), View<Real,2>(kappa.data(), 1, NGLLEM),
        View<Real,2>(g.data(), NGLLEM, NDIM), View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,3>(kg.data(), 1, NDIM, NGLLEM), View<Real,3>(A.data(), 1, NDIM, NGLLEM),
        0, 1);
    for(int qq = 0; qq < NGLLEM; ++qq) {
        EXPECT_NEAR(kg[2*NGLLEM + qq], -0.5, 1e-6) << "node " << qq;
        EXPECT_NEAR(A[0*NGLLEM + qq], 1.0, 1e-4) << "node " << qq;
        EXPECT_NEAR(A[1*NGLLEM + qq], 0.0, 1e-5) << "node " << qq;
        EXPECT_NEAR(A[2*NGLLEM + qq], 0.5 * rho[qq], 1e-5) << "node " << qq;
    }
}

// ---------------------------------------------------------------------------
//  GASI adjoint (Elasto_Gravity.pdf Eqs. 172-174): every adjoint kernel is the
//  Euclidean transpose of its forward block, <y, F x> = <F^T y, x>, on one
//  sheared element (a diagonal jacobian would hide a transposed index) with
//  random coefficients. The fluid vector mass is J w, so a node-local
//  acceleration a stands for the assembled residual J w a.
// ---------------------------------------------------------------------------

namespace {

struct ShearedElement {
    std::vector<int>  conn;
    std::vector<Real> jacodet, jacomat;
    ShearedElement() : conn(NGLLEM), jacodet(NGLLEM), jacomat(NDIM*NDIM*NGLLEM)
    {
        // dxi_a/dx_i: an arbitrary well-conditioned full matrix
        const Real Ai[NDIM][NDIM] = {{1.1, 0.3, -0.2}, {0.15, 0.9, 0.25}, {-0.1, 0.2, 1.3}};
        const Real det = Ai[0][0]*(Ai[1][1]*Ai[2][2] - Ai[1][2]*Ai[2][1])
                       - Ai[0][1]*(Ai[1][0]*Ai[2][2] - Ai[1][2]*Ai[2][0])
                       + Ai[0][2]*(Ai[1][0]*Ai[2][1] - Ai[1][1]*Ai[2][0]);
        for(int q = 0; q < NGLLEM; ++q) {
            conn[q] = q;
            jacodet[q] = Real(1) / det;
            for(int a = 0; a < NDIM; ++a)
                for(int i = 0; i < NDIM; ++i) jacomat[(a*NDIM + i)*NGLLEM + q] = Ai[a][i];
        }
    }
    View<const int,2>  c() const { return View<const int,2>(conn.data(), 1, NGLLEM); }
    View<const Real,2> jd() const { return View<const Real,2>(jacodet.data(), 1, NGLLEM); }
    View<const Real,4> jm() const { return View<const Real,4>(jacomat.data(), 1, NDIM, NDIM, NGLLEM); }
};

std::vector<Real> rnd(size_t n, unsigned seed, Real lo = -1, Real hi = 1)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> d(lo, hi);
    std::vector<Real> v(n);
    for(auto &x : v) x = d(rng);
    return v;
}

// a.b with a scale for the comparison tolerance
struct Dot { double v = 0, s = 0; };
Dot dot(const std::vector<Real> &a, const std::vector<Real> &b, const std::vector<Real> *w = nullptr)
{
    Dot d;
    for(size_t i = 0; i < a.size(); ++i) {
        const double t = double(a[i]) * b[i] * (w ? (*w)[i] : 1.0);
        d.v += t; d.s += std::abs(t);
    }
    return d;
}
void expect_equal_dots(Dot l, Dot r, const char *what)
{
    const double tol = 2e-5 * (l.s + r.s) + 1e-12;
    EXPECT_NEAR(l.v, r.v, tol) << what << ": <y,Fx> = " << l.v << ", <F^T y,x> = " << r.v;
    EXPECT_GT(std::abs(l.v), 1e-3 * l.s) << what << ": degenerate test";
}

// J w per GLL point, repeated for each of the NDIM components (layout (NDIM,NGLLEM))
std::vector<Real> vec_mass(const ShearedElement &e)
{
    std::vector<Real> m(NDIM*NGLLEM);
    for(int i = 0; i < NDIM; ++i)
        for(int q = 0; q < NGLLEM; ++q) m[i*NGLLEM + q] = e.jacodet[q] * libgll::wgll_elem[q];
    return m;
}

// the fluid coefficients the kernels read, all random (A need not come from rho)
struct FluidCoefs {
    std::vector<Real> rho, kg, A, g;
    FluidCoefs() : rho(rnd(NGLLEM, 11, 0.5, 2.0)), kg(rnd(NDIM*NGLLEM, 12)),
                   A(rnd(NDIM*NGLLEM, 13)), g(rnd(NGLLEM*NDIM, 14)) {}
    View<const Real,2> r() const { return View<const Real,2>(rho.data(), 1, NGLLEM); }
    View<const Real,3> k() const { return View<const Real,3>(kg.data(), 1, NDIM, NGLLEM); }
    View<const Real,3> a() const { return View<const Real,3>(A.data(), 1, NDIM, NGLLEM); }
    View<const Real,2> gg() const { return View<const Real,2>(g.data(), NGLLEM, NDIM); }
};

View<const Real,3> v3(const std::vector<Real> &x) { return View<const Real,3>(x.data(), 1, NDIM, NGLLEM); }
View<Real,3> v3m(std::vector<Real> &x) { return View<Real,3>(x.data(), 1, NDIM, NGLLEM); }
View<const Real,1> v1(const std::vector<Real> &x) { return View<const Real,1>(x.data(), x.size()); }
View<Real,1> v1m(std::vector<Real> &x) { return View<Real,1>(x.data(), x.size()); }

const std::vector<Real> &zeros3() { static std::vector<Real> z(NDIM*NGLLEM, 0.0); return z; }
const std::vector<Real> &zeros1() { static std::vector<Real> z(NGLLEM, 0.0); return z; }

// forward node-local auxiliary acceleration of Eq. (169) with chosen inputs
std::vector<Real> fwd_aux(const ShearedElement &e, const FluidCoefs &f,
                          const std::vector<Real> &dchi, const std::vector<Real> &ddchi,
                          const std::vector<Real> &q, const std::vector<Real> &grad_phi,
                          const Real omega[3])
{
    std::vector<Real> a(NDIM*NGLLEM, 0.0);
    kernels::gasi_aux_acceleration(v1(dchi), v1(ddchi), 0.0, v3(zeros3()), v3(q),
        f.k(), f.a(), f.r(), f.gg(), v3(grad_phi), e.c(), e.c(), e.jm(),
        omega, 0.0, v3m(a), 0, 1, false);
    return a;
}

// adjoint node-local auxiliary acceleration of Eq. (173)
std::vector<Real> adj_aux(const ShearedElement &e, const FluidCoefs &f,
                          const std::vector<Real> &eta, const std::vector<Real> &mu_dot,
                          const std::vector<Real> &mu, const std::vector<Real> &grad_psi,
                          const Real omega[3], Real dt)
{
    std::vector<Real> a(NDIM*NGLLEM, -999.0);
    kernels::gasi_aux_adjoint_acceleration(v1(eta), v3(mu_dot), v3(mu), f.k(), f.a(), f.r(),
        f.gg(), v3(grad_psi), e.c(), e.c(), e.jm(), omega, dt, v3m(a), 0, 1, false);
    return a;
}

// adjoint scalar gravity force of Eq. (174)
std::vector<Real> adj_scalar(const ShearedElement &e, const FluidCoefs &f,
                             const std::vector<Real> &eta, const std::vector<Real> &mu,
                             const std::vector<Real> &mu_dot, const std::vector<Real> &mu_ddot,
                             const std::vector<Real> &grad_psi, const Real omega[3])
{
    std::vector<Real> force(NGLLEM, 0.0);
    kernels::add_fluid_scalar_gravity_force_adjoint(v1(eta), v3(mu), v3(mu_dot), v3(mu_ddot),
        f.r(), f.k(), f.a(), f.gg(), v3(grad_psi), omega, e.c(), e.c(), e.jd(), e.jm(),
        v1m(force), 0, 1, 0, false);
    return force;
}

std::vector<Real> gradient(const ShearedElement &e, const std::vector<Real> &x)
{
    std::vector<Real> gx(NDIM*NGLLEM, 0.0);
    kernels::compute_scalar_gradient(v1(x), e.c(), e.jm(), kFinite(), v3m(gx), 0, 1, false);
    return gx;
}

std::vector<Real> plus(std::vector<Real> a, const std::vector<Real> &b)
{
    for(size_t i = 0; i < a.size(); ++i) a[i] += b[i];
    return a;
}

const Real kNoRotation[3] = {0, 0, 0};

} // namespace

// K_chi_chi (gravity part) and K_chi_u: the scalar force of (chi, u), against
// the eta parts of the adjoint scalar force and auxiliary acceleration
TEST(GasiAdjoint, ScalarGravityForceTranspose)
{
    libgll::initialize();
    ShearedElement e; FluidCoefs f;
    const auto chi = rnd(NGLLEM, 1), u = rnd(NDIM*NGLLEM, 2), eta = rnd(NGLLEM, 3);

    std::vector<Real> force(NGLLEM, 0.0);
    kernels::add_fluid_scalar_gravity_force(v1(chi), v3(u), f.r(), f.k(), e.c(), e.jd(), e.jm(),
                                            v1m(force), 0, 1, 0, false);
    const Dot lhs = dot(eta, force);

    const auto fchi = adj_scalar(e, f, eta, zeros3(), zeros3(), zeros3(), zeros3(), kNoRotation);
    const auto au = adj_aux(e, f, eta, zeros3(), zeros3(), zeros3(), kNoRotation, 0.0);
    const auto m = vec_mass(e);
    Dot rhs = dot(fchi, chi);
    const Dot r2 = dot(au, u, &m);
    rhs.v += r2.v; rhs.s += r2.s;
    expect_equal_dots(lhs, rhs, "K_chichi + K_chiu");
}

// K_u_chi and K_u_u: -g (A.q) of the auxiliary equation, against the mu parts
TEST(GasiAdjoint, StratificationTranspose)
{
    libgll::initialize();
    ShearedElement e; FluidCoefs f;
    const auto chi = rnd(NGLLEM, 4), u = rnd(NDIM*NGLLEM, 5), mu = rnd(NDIM*NGLLEM, 6);

    const auto q = plus(gradient(e, chi), u);
    const auto a = fwd_aux(e, f, zeros1(), zeros1(), q, zeros3(), kNoRotation);
    const auto m = vec_mass(e);
    const Dot lhs = dot(mu, a, &m);

    const auto fchi = adj_scalar(e, f, zeros1(), mu, zeros3(), zeros3(), zeros3(), kNoRotation);
    const auto au = adj_aux(e, f, zeros1(), zeros3(), mu, zeros3(), kNoRotation, 0.0);
    Dot rhs = dot(fchi, chi);
    const Dot r2 = dot(au, u, &m);
    rhs.v += r2.v; rhs.s += r2.s;
    expect_equal_dots(lhs, rhs, "K_uchi + K_uu");
}

// C_u_chi: the forward -2 Omega x grad(chi_dot) against +2 (Omega x mu_dot).grad
TEST(GasiAdjoint, CoriolisCouplingTranspose)
{
    libgll::initialize();
    ShearedElement e; FluidCoefs f;
    const Real omega[3] = {0.3, -0.7, 1.1};
    const auto x = rnd(NGLLEM, 7), y = rnd(NDIM*NGLLEM, 8);
    // dt = 0 in fwd_aux: no Coriolis inverse, so a = -M^-1 C_uchi x exactly
    const auto a = fwd_aux(e, f, x, zeros1(), zeros3(), zeros3(), omega);
    const auto m = vec_mass(e);
    const auto fchi = adj_scalar(e, f, zeros1(), zeros3(), y, zeros3(), zeros3(), omega);
    // both sides are -C: <y, -C x> = <-C^T y, x>
    expect_equal_dots(dot(y, a, &m), dot(fchi, x), "C_uchi");
}

// D_u_chi: the forward -b g chi_ddot against -(rho kg . mu_ddot) psi
TEST(GasiAdjoint, AccelerationCouplingTranspose)
{
    libgll::initialize();
    ShearedElement e; FluidCoefs f;
    const auto x = rnd(NGLLEM, 9), y = rnd(NDIM*NGLLEM, 10);
    const auto a = fwd_aux(e, f, zeros1(), x, zeros3(), zeros3(), kNoRotation);
    const auto m = vec_mass(e);
    const auto fchi = adj_scalar(e, f, zeros1(), zeros3(), zeros3(), y, zeros3(), kNoRotation);
    expect_equal_dots(dot(y, a, &m), dot(fchi, x), "D_uchi");
}

// C_phi_chi^T and C_phi_u^T: the potential enters the adjoint scalar force as
// -(grad psi, grad psi_chi) and the adjoint auxiliary acceleration as -grad psi
TEST(GasiAdjoint, PotentialLoads)
{
    libgll::initialize();
    ShearedElement e; FluidCoefs f;
    const auto G = rnd(NDIM*NGLLEM, 15), x = rnd(NGLLEM, 16);
    const auto fchi = adj_scalar(e, f, zeros1(), zeros3(), zeros3(), zeros3(), G, kNoRotation);
    const auto gx = gradient(e, x);
    const auto m = vec_mass(e);
    Dot ref = dot(G, gx, &m);
    ref.v = -ref.v;
    expect_equal_dots(dot(fchi, x), ref, "C_phichi");

    const auto au = adj_aux(e, f, zeros1(), zeros3(), zeros3(), G, kNoRotation, 0.0);
    for(int i = 0; i < NDIM*NGLLEM; ++i) EXPECT_NEAR(au[i], -G[i], 1e-6) << i;
}

// the reversed adjoint's Coriolis block: (I - dt[Omega]x) mu_ddot = 2 Omega x mu_dot
TEST(GasiAdjoint, AuxCoriolisUsesTheReversedRotation)
{
    libgll::initialize();
    ShearedElement e; FluidCoefs f;
    const Real omega[3] = {0.4, 0.2, -0.9}, dt = 0.7;
    const auto v = rnd(NDIM*NGLLEM, 17);
    const auto a = adj_aux(e, f, zeros1(), v, zeros3(), zeros3(), omega, dt);
    for(int q = 0; q < NGLLEM; ++q) {
        const Real av[3] = {a[q], a[NGLLEM + q], a[2*NGLLEM + q]};
        const Real vv[3] = {v[q], v[NGLLEM + q], v[2*NGLLEM + q]};
        const Real oxa[3] = {omega[1]*av[2] - omega[2]*av[1], omega[2]*av[0] - omega[0]*av[2],
                             omega[0]*av[1] - omega[1]*av[0]};
        const Real oxv[3] = {omega[1]*vv[2] - omega[2]*vv[1], omega[2]*vv[0] - omega[0]*vv[2],
                             omega[0]*vv[1] - omega[1]*vv[0]};
        for(int i = 0; i < NDIM; ++i) {
            EXPECT_NEAR(av[i] - dt * oxa[i], 2 * oxv[i], 1e-5) << "node " << q;
        }
    }
}

// the solid prestress Gamma_p,S and its transpose b_S
TEST(GasiAdjoint, PrestressTranspose)
{
    libgll::initialize();
    ShearedElement e;
    const auto gp0 = rnd(NDIM*NGLLEM, 19);
    const auto x = rnd(NGLLEM*NDIM, 21), y = rnd(NGLLEM*NDIM, 22);
    auto run = [&](const std::vector<Real> &s, bool adjoint) {
        std::vector<Real> force(NGLLEM*NDIM, 0.0);
        (adjoint ? kernels::add_prestress_force_el_adjoint : kernels::add_prestress_force_el)(
            View<const Real,2>(s.data(), NGLLEM, NDIM), v3(gp0), e.c(), e.jd(), e.jm(),
            View<Real,2>(force.data(), NGLLEM, NDIM), 0, 1, 0, false);
        return force;
    };
    expect_equal_dots(dot(y, run(x, false)), dot(run(y, true), x), "Gamma_p,S");
}

// ---------------------------------------------------------------------------
//  Gamma_p,S = (s.P) I - s(x)P with P = grad(p0) (Eq. 55), for a p0 that is not
//  hydrostatic. On a block of affine (sheared) elements with low-degree
//  polynomials every integrand is integrated exactly by the GLL rule, so the
//  continuous identities of Eq. (54) hold to round-off.
// ---------------------------------------------------------------------------

namespace {

/// nb^3 sheared elements on [0,nb]^3 in xi: x = B xi
struct AffineBlock {
    static constexpr int nb = 2;
    static constexpr int NE = nb * nb * nb, NN = nb * (NGLLX - 1) + 1, ND = NN * NN * NN;
    std::vector<int>  conn;
    std::vector<Real> jacodet, jacomat, x;   // x(node, i), physical
    std::vector<uint8_t> finite, inner;      // inner(node): off the block's boundary

    AffineBlock() : conn(NE*NGLLEM), jacodet(NE*NGLLEM), jacomat(NE*NDIM*NDIM*NGLLEM),
                    x(ND*NDIM), finite(NE, 0), inner(ND, 0)
    {
        // dxi_a/dx_i of the reference element [-1,1]^3
        const double A[NDIM][NDIM] = {{1.1, 0.3, -0.2}, {0.15, 0.9, 0.25}, {-0.1, 0.2, 1.3}};
        double B[NDIM][NDIM];                 // its inverse
        const double det = A[0][0]*(A[1][1]*A[2][2] - A[1][2]*A[2][1])
                         - A[0][1]*(A[1][0]*A[2][2] - A[1][2]*A[2][0])
                         + A[0][2]*(A[1][0]*A[2][1] - A[1][1]*A[2][0]);
        for(int a = 0; a < NDIM; ++a)
            for(int i = 0; i < NDIM; ++i) {
                const int a1 = (a+1)%3, a2 = (a+2)%3, i1 = (i+1)%3, i2 = (i+2)%3;
                B[i][a] = (A[a1][i1]*A[a2][i2] - A[a1][i2]*A[a2][i1]) / det;
            }
        for(int ez = 0; ez < nb; ++ez) for(int ey = 0; ey < nb; ++ey) for(int ex = 0; ex < nb; ++ex) {
            const int e = ex + nb * (ey + nb * ez);
            for(int q = 0; q < NGLLEM; ++q) {
                const int k = q / (NGLLX*NGLLY), j = (q / NGLLX) % NGLLY, i = q % NGLLX;
                const int n[3] = {ex*(NGLLX-1) + i, ey*(NGLLX-1) + j, ez*(NGLLX-1) + k};
                const int node = n[0] + NN * (n[1] + NN * n[2]);
                conn[e*NGLLEM + q] = node;
                inner[node] = n[0] > 0 && n[0] < NN-1 && n[1] > 0 && n[1] < NN-1
                           && n[2] > 0 && n[2] < NN-1;
                const double xi[3] = {2.0*ex + libgll::knots[i], 2.0*ey + libgll::knots[j],
                                      2.0*ez + libgll::knots[k]};
                for(int c = 0; c < NDIM; ++c)
                    x[node*NDIM + c] = B[c][0]*xi[0] + B[c][1]*xi[1] + B[c][2]*xi[2];
                jacodet[e*NGLLEM + q] = 1.0 / det;
                for(int a = 0; a < NDIM; ++a)
                    for(int c = 0; c < NDIM; ++c)
                        jacomat[((e*NDIM + a)*NDIM + c)*NGLLEM + q] = A[a][c];
            }
        }
    }
    View<const int,2>  c() const { return View<const int,2>(conn.data(), NE, NGLLEM); }
    View<const Real,2> jd() const { return View<const Real,2>(jacodet.data(), NE, NGLLEM); }
    View<const Real,4> jm() const { return View<const Real,4>(jacomat.data(), NE, NDIM, NDIM, NGLLEM); }

    /// the prestress force of the nodal displacement s in the nodal pressure p0
    std::vector<Real> force(const std::vector<Real> &s, const std::vector<Real> &p0) const
    {
        std::vector<Real> gp(NE*NDIM*NGLLEM, 0.0), f(ND*NDIM, 0.0);
        kernels::compute_scalar_gradient(View<const Real,1>(p0.data(), ND), c(), jm(),
            View<const uint8_t,1>(finite.data(), NE), View<Real,3>(gp.data(), NE, NDIM, NGLLEM),
            0, NE, false);
        kernels::add_prestress_force_el(View<const Real,2>(s.data(), ND, NDIM),
            View<const Real,3>(gp.data(), NE, NDIM, NGLLEM), c(), jd(), jm(),
            View<Real,2>(f.data(), ND, NDIM), 0, NE, 0, false);
        return f;
    }
    /// assembled J w at the nodes
    std::vector<double> mass() const
    {
        std::vector<double> m(ND, 0.0);
        for(int e = 0; e < NE; ++e)
            for(int q = 0; q < NGLLEM; ++q)
                m[conn[e*NGLLEM + q]] += double(jacodet[e*NGLLEM + q]) * libgll::wgll_elem[q];
        return m;
    }
};

// p0 = b.x + x.C.x/2 with a full symmetric C, so grad(p0) = b + C x
struct QuadraticPressure {
    double b[NDIM] = {0.7, -1.2, 0.4};
    double C[NDIM][NDIM] = {{0.5, 0.2, -0.3}, {0.2, -0.4, 0.1}, {-0.3, 0.1, 0.6}};
    double grad(const Real *x, int i) const
    { return b[i] + C[i][0]*x[0] + C[i][1]*x[1] + C[i][2]*x[2]; }
    std::vector<Real> nodal(const AffineBlock &B) const
    {
        std::vector<Real> p(AffineBlock::ND);
        for(int n = 0; n < AffineBlock::ND; ++n) {
            const Real *x = &B.x[n*NDIM];
            p[n] = 0;
            for(int i = 0; i < NDIM; ++i) p[n] += x[i] * (b[i] + 0.5*(grad(x, i) - b[i]));
        }
        return p;
    }
};

} // namespace

// T1: against the closed form of Eq. (54), div(Gamma)_i = P_k d_i s_k - P_i div(s),
// which has no second derivative of p0
TEST(SolidPrestress, ClosedFormWithANonHydrostaticPressure)
{
    libgll::initialize();
    AffineBlock B;
    QuadraticPressure P;
    // s_k = a_k + D_ki x_i + e_k x_0 x_2
    const double a[NDIM] = {0.3, -0.8, 0.5}, ek[NDIM] = {0.25, -0.15, 0.35};
    const double D[NDIM][NDIM] = {{0.4, -0.2, 0.1}, {0.3, 0.5, -0.6}, {-0.1, 0.2, 0.7}};
    std::vector<Real> s(B.ND*NDIM);
    for(int n = 0; n < B.ND; ++n) {
        const Real *x = &B.x[n*NDIM];
        for(int k = 0; k < NDIM; ++k)
            s[n*NDIM + k] = a[k] + D[k][0]*x[0] + D[k][1]*x[1] + D[k][2]*x[2] + ek[k]*x[0]*x[2];
    }
    const auto f = B.force(s, P.nodal(B));
    const auto m = B.mass();
    double err = 0, ref = 0;
    for(int n = 0; n < B.ND; ++n) {
        if(!B.inner[n]) continue;
        const Real *x = &B.x[n*NDIM];
        double ds[NDIM][NDIM];   // d_i s_k
        for(int k = 0; k < NDIM; ++k)
            for(int i = 0; i < NDIM; ++i)
                ds[k][i] = D[k][i] + (i == 0 ? ek[k]*x[2] : 0.0) + (i == 2 ? ek[k]*x[0] : 0.0);
        const double div = ds[0][0] + ds[1][1] + ds[2][2];
        for(int i = 0; i < NDIM; ++i) {
            double e = -P.grad(x, i) * div;
            for(int k = 0; k < NDIM; ++k) e += P.grad(x, k) * ds[k][i];
            err = std::max(err, std::abs(f[n*NDIM + i] - m[n] * e));
            ref = std::max(ref, std::abs(m[n] * e));
        }
    }
    printf("  closed form: max error / max force = %.2e\n", err / ref);
    EXPECT_LT(err, (sizeof(Real) == 4 ? 1e-4 : 1e-12) * ref);
}

// T2: a rigid translation carries no prestress force, whatever p0 is
TEST(SolidPrestress, RigidTranslationFeelsNoForce)
{
    libgll::initialize();
    AffineBlock B;
    QuadraticPressure P;
    std::vector<Real> s(B.ND*NDIM);
    for(int n = 0; n < B.ND; ++n) { s[n*NDIM] = 0.6; s[n*NDIM+1] = -1.1; s[n*NDIM+2] = 0.9; }
    const auto f = B.force(s, P.nodal(B));
    const auto m = B.mass();
    double err = 0, ref = 0;
    for(int n = 0; n < B.ND; ++n) {
        if(!B.inner[n]) continue;
        // the size of the two terms that cancel: |s| |grad P| J w
        ref = std::max(ref, m[n] * 1.5 * 1.0);
        for(int i = 0; i < NDIM; ++i) err = std::max(err, std::abs(double(f[n*NDIM + i])));
    }
    printf("  rigid translation: max force / (|s| |grad grad p0| J w) = %.2e\n", err / ref);
    EXPECT_LT(err, (sizeof(Real) == 4 ? 1e-4 : 1e-12) * ref);
}

// T3: <lam, K s> = <s, K lam> for fields that vanish on the block's boundary
TEST(SolidPrestress, SymmetricOperator)
{
    libgll::initialize();
    AffineBlock B;
    QuadraticPressure P;
    // bubble * linear, cubic per direction in xi: s lam' P is of degree 7
    auto field = [&](unsigned seed) {
        const auto c = rnd(NDIM * 4, seed);
        std::vector<Real> s(B.ND*NDIM);
        for(int n = 0; n < B.ND; ++n) {
            const double L = 2.0 * B.nb;
            const double A[NDIM][NDIM] = {{1.1, 0.3, -0.2}, {0.15, 0.9, 0.25}, {-0.1, 0.2, 1.3}};
            double xi[NDIM], b = 1;
            for(int a = 0; a < NDIM; ++a) {
                xi[a] = A[a][0]*B.x[n*NDIM] + A[a][1]*B.x[n*NDIM+1] + A[a][2]*B.x[n*NDIM+2];
                b *= (xi[a] + 1) * (L - 1 - xi[a]) / 4;
            }
            for(int k = 0; k < NDIM; ++k)
                s[n*NDIM + k] = b * (c[4*k] + 0.5*(c[4*k+1]*xi[0] + c[4*k+2]*xi[1] + c[4*k+3]*xi[2]));
        }
        return s;
    };
    const auto s = field(301), lam = field(302), p0 = P.nodal(B);
    const auto Ks = B.force(s, p0), Kl = B.force(lam, p0);
    const Dot l = dot(lam, Ks), r = dot(s, Kl);
    printf("  symmetry: <lam,K s> = %.8e, <s,K lam> = %.8e\n", l.v, r.v);
    EXPECT_NEAR(l.v, r.v, (sizeof(Real) == 4 ? 2e-5 : 1e-13) * (l.s + r.s));
    EXPECT_GT(std::abs(l.v), 1e-3 * l.s);
}

// the Sigma_FS gravity traction rho_F (n.s) g and its transpose rho_F (g.lam) n
TEST(GasiAdjoint, InterfaceGravityTranspose)
{
    libgll::initialize();
    ShearedElement e;
    std::vector<int> faces = {0}, gll_nodes(NGLLSF), ig2local(NGLLEM);
    for(int i = 0; i < NGLLSF; ++i) gll_nodes[i] = i;
    for(int q = 0; q < NGLLEM; ++q) ig2local[q] = q;
    const auto norm = rnd(NGLLSF*NDIM, 23), jacow = rnd(NGLLSF, 24, 0.1, 1.0),
               rho = rnd(NGLLEM, 25, 0.5, 2.0), g = rnd(NGLLEM*NDIM, 26);
    const auto x = rnd(NGLLEM*NDIM, 27), y = rnd(NGLLEM*NDIM, 28);
    auto run = [&](const std::vector<Real> &s, bool adjoint) {
        std::vector<Real> force(NGLLEM*NDIM, 0.0);
        (adjoint ? kernels::add_interface_gravity_force_ac2el_adjoint
                 : kernels::add_interface_gravity_force_ac2el)(
            View<const int,1>(faces.data(), 1), View<const int,2>(gll_nodes.data(), 1, NGLLSF),
            View<const Real,3>(norm.data(), 1, NGLLSF, NDIM), View<const Real,2>(jacow.data(), 1, NGLLSF),
            e.c(), View<const int,1>(ig2local.data(), NGLLEM),
            View<const Real,2>(s.data(), NGLLEM, NDIM), View<const Real,2>(rho.data(), 1, NGLLEM),
            View<const Real,2>(g.data(), NGLLEM, NDIM), View<Real,2>(force.data(), NGLLEM, NDIM),
            1, false);
        return force;
    };
    expect_equal_dots(dot(y, run(x, false)), dot(run(y, true), x), "rho_F s_n g");
}

// the q.g part of the Lagrangian-pressure receiver and its two adjoint loads
TEST(GasiAdjoint, PressureReceiverTranspose)
{
    libgll::initialize();
    ShearedElement e; FluidCoefs f;
    const auto chi = rnd(NGLLEM, 29), u = rnd(NDIM*NGLLEM, 30), terms = rnd(NGLLEM, 31);
    const std::vector<int> relem = {0};
    const std::vector<Real> r = {1.7};

    // forward: sum_q l_q (q.g)_q, the receiver interpolation of gasi_fluid_observables
    const auto q = plus(gradient(e, chi), u);
    std::vector<Real> qg(NGLLEM, 0.0);
    kernels::gasi_fluid_observables(v3(q), v3(u), f.r(), f.gg(), e.c(),
                                    View<Real,3>(qg.data(), 1, 1, NGLLEM), View<Real,3>(), 0, 1, false);
    Dot lhs = dot(terms, qg);
    lhs.v *= r[0]; lhs.s *= std::abs(r[0]);

    std::vector<Real> force(NGLLEM, 0.0), mu_ddot(NDIM*NGLLEM, 0.0);
    kernels::gasi_adjoint_pressure_load(v1(r), View<const int,1>(relem.data(), 1),
        View<const Real,2>(terms.data(), 1, NGLLEM), f.gg(), e.c(), e.c(), e.jd(), e.jm(),
        kNoRotation, 0.0, v1m(force), v3m(mu_ddot), 0, false);
    const auto m = vec_mass(e);
    Dot rhs = dot(force, chi);
    const Dot r2 = dot(mu_ddot, u, &m);
    rhs.v += r2.v; rhs.s += r2.s;
    expect_equal_dots(lhs, rhs, "receiver q.g");
}

// Eq. (155) at fixed rho: kappa^-1 (chi_ddot - q.g)(eta + rho g.mu); g = 0 gives
// the acoustic kappa^-1 chi_ddot eta
TEST(GasiAdjoint, KappaKernel)
{
    libgll::initialize();
    ShearedElement e; FluidCoefs f;
    const auto dd = rnd(NGLLEM, 32), q = rnd(NDIM*NGLLEM, 33), eta = rnd(NGLLEM, 34),
               mu = rnd(NDIM*NGLLEM, 35), kappa = rnd(NGLLEM, 36, 1.0, 3.0);
    std::vector<Real> kl(NGLLEM, 0.0);
    kernels::gasi_kappa_kernel_ac(0.5, v1(dd), v3(q), v1(eta), v3(mu), f.r(),
        View<const Real,2>(kappa.data(), 1, NGLLEM), f.gg(), e.c(), e.c(),
        View<Real,2>(kl.data(), 1, NGLLEM), 0, 1, false);
    for(int p = 0; p < NGLLEM; ++p) {
        Real qg = 0, gm = 0;
        for(int i = 0; i < NDIM; ++i) {
            qg += q[i*NGLLEM + p] * f.g[p*NDIM + i];
            gm += mu[i*NGLLEM + p] * f.g[p*NDIM + i];
        }
        const Real ref = 0.5 / kappa[p] * (dd[p] - qg) * (eta[p] + f.rho[p] * gm);
        EXPECT_NEAR(kl[p], ref, 1e-5 * (1 + std::abs(ref))) << p;
    }
}

// the stratification part of the fluid ln(rho) kernel is minus the derivative of
// F = sum_q J w (g.mu) (A.q) with A = grad(ln rho) - rho kappa^-1 g taken by
// gasi_fluid_coefficients itself (the grad(delta rho/rho) term, E5)
TEST(GasiAdjoint, DensityKernelDifferentiatesTheStratification)
{
    libgll::initialize();
    ShearedElement e;
    const auto lnr0 = rnd(NGLLEM, 40, -0.3, 0.3), kappa = rnd(NGLLEM, 41, 1.0, 2.0),
               g = rnd(NGLLEM*NDIM, 42), q = rnd(NDIM*NGLLEM, 43), mu = rnd(NDIM*NGLLEM, 44),
               dir = rnd(NGLLEM, 45);
    const auto m = vec_mass(e);

    auto F = [&](Real eps) {
        std::vector<Real> rho(NGLLEM), kg(NDIM*NGLLEM), A(NDIM*NGLLEM);
        for(int p = 0; p < NGLLEM; ++p) rho[p] = std::exp(lnr0[p] + eps * dir[p]);
        kernels::gasi_fluid_coefficients(View<Real,2>(rho.data(), 1, NGLLEM),
            View<Real,2>(const_cast<Real*>(kappa.data()), 1, NGLLEM),
            View<Real,2>(const_cast<Real*>(g.data()), NGLLEM, NDIM),
            View<int,2>(const_cast<int*>(e.conn.data()), 1, NGLLEM),
            View<Real,4>(const_cast<Real*>(e.jacomat.data()), 1, NDIM, NDIM, NGLLEM),
            View<Real,3>(kg.data(), 1, NDIM, NGLLEM), View<Real,3>(A.data(), 1, NDIM, NGLLEM), 0, 1);
        double f = 0;
        for(int p = 0; p < NGLLEM; ++p) {
            double gm = 0, Aq = 0;
            for(int i = 0; i < NDIM; ++i) {
                gm += g[p*NDIM + i] * mu[i*NGLLEM + p];
                Aq += A[i*NGLLEM + p] * q[i*NGLLEM + p];
            }
            f += m[p] * gm * Aq;
        }
        return f;
    };
    const Real eps = 1e-2;
    const double dF = (F(eps) - F(-eps)) / (2 * eps);

    std::vector<Real> rho(NGLLEM), kl(NGLLEM, 0.0);
    for(int p = 0; p < NGLLEM; ++p) rho[p] = std::exp(lnr0[p]);
    kernels::gasi_rho_kernel_ac(1.0, v1(zeros1()), v3(q), v1(zeros1()), v3(mu), v3(zeros3()),
        View<const Real,2>(rho.data(), 1, NGLLEM), View<const Real,2>(kappa.data(), 1, NGLLEM),
        View<const Real,2>(g.data(), NGLLEM, NDIM), e.c(), e.c(), e.jd(), e.jm(),
        View<Real,2>(kl.data(), 1, NGLLEM), 0, 1, false);
    double pred = 0, scale = 0;
    for(int p = 0; p < NGLLEM; ++p) {
        pred += dir[p] * kl[p] * m[p];
        scale += std::abs(dir[p] * kl[p] * m[p]);
    }
    EXPECT_NEAR(pred, -dF, 2e-3 * scale) << "kernel " << pred << " vs -dF " << -dF;
    EXPECT_GT(std::abs(dF), 1e-2 * scale);
}

// ---------------------------------------------------------------------------
//  Stage 4: the reference-field sensitivities and the transposes of the
//  reference steps they are pulled back through.
// ---------------------------------------------------------------------------

namespace {
double plain_dot(const std::vector<Real> &a, const std::vector<Real> &b)
{
    double s = 0;
    for(size_t i = 0; i < a.size(); ++i) s += double(a[i]) * b[i];
    return s;
}
double abs_scale(const std::vector<Real> &a, const std::vector<Real> &b)
{
    double s = 0;
    for(size_t i = 0; i < a.size(); ++i) s += std::abs(double(a[i]) * b[i]);
    return s;
}
} // namespace

// the lumped projection's numerator -sum w J grad(phi0) l, finite and infinite
TEST(GasiReference, ProjectionTranspose)
{
    libgll::initialize();
    libgrl::initialize();
    ShearedElement e;
    for(uint8_t inf : {uint8_t(0), uint8_t(1)}) {
        const auto phi = rnd(NGLLEM, 50), v = rnd(NGLLEM*NDIM, 51), xyz = rnd(NGLLEM*NDIM, 52);
        std::vector<Real> num(NGLLEM*NDIM, 0.0), vol(NGLLEM, 0.0), lphi(NGLLEM, 0.0);
        const View<const uint8_t,1> flag(&inf, 1);
        kernels::project_reference_gravity(v1(phi), e.c(), e.jd(), e.jm(),
            View<const Real,2>(xyz.data(), NGLLEM, NDIM), 0, 0, 0, flag,
            View<Real,2>(num.data(), NGLLEM, NDIM), v1m(vol), 0, 1, false);
        kernels::project_reference_gravity_adjoint(View<const Real,2>(v.data(), NGLLEM, NDIM),
            e.c(), e.jd(), e.jm(), flag, v1m(lphi), 0, 1);
        const double l = plain_dot(v, num), r = plain_dot(lphi, phi);
        EXPECT_NEAR(l, r, 2e-5 * (abs_scale(v, num) + abs_scale(lphi, phi))) << "inf " << int(inf);
    }
}

// H = the symmetric part of grad g (Eq. 79) and grad p0, against
// gasi_reference_gradients_transpose, for a lam_H with no symmetry
TEST(GasiReference, GradientsTranspose)
{
    libgll::initialize();
    ShearedElement e;
    const auto g = rnd(NGLLEM*NDIM, 53), p0 = rnd(NGLLEM, 54);
    const auto lH = rnd(NDIM*NDIM*NGLLEM, 55), lP = rnd(NDIM*NGLLEM, 56);
    std::vector<Real> H(NDIM*NDIM*NGLLEM, 0.0), gp(NDIM*NGLLEM, 0.0);
    kernels::compute_gravity_gradient(View<const Real,2>(g.data(), NGLLEM, NDIM), e.c(), e.jm(),
        kFinite(), View<Real,4>(H.data(), 1, NDIM, NDIM, NGLLEM), 0, 1, false);
    for(int i = 0; i < NDIM; ++i) for(int j = 0; j < i; ++j) for(int q = 0; q < NGLLEM; ++q)
        EXPECT_EQ(H[(i*NDIM + j)*NGLLEM + q], H[(j*NDIM + i)*NGLLEM + q]);
    kernels::compute_scalar_gradient(v1(p0), e.c(), e.jm(), kFinite(), v3m(gp), 0, 1, false);
    std::vector<Real> lg(NGLLEM*NDIM, 0.0), lp(NGLLEM, 0.0);
    kernels::gasi_reference_gradients_transpose(
        View<const Real,4>(lH.data(), 1, NDIM, NDIM, NGLLEM), v3(lP), e.c(), e.jm(),
        View<Real,2>(lg.data(), NGLLEM, NDIM), v1m(lp), 0, 1);
    EXPECT_NEAR(plain_dot(lH, H), plain_dot(lg, g), 2e-5 * (abs_scale(lH, H) + abs_scale(lg, g)));
    EXPECT_NEAR(plain_dot(lP, gp), plain_dot(lp, p0), 2e-5 * (abs_scale(lP, gp) + abs_scale(lp, p0)));
}

// solid: <lam, force(H, grad p0)> is linear in each, and its increment is
// Lam_H.dH + Lam_P.dP
TEST(GasiReference, SolidSensitivities)
{
    libgll::initialize();
    ShearedElement e;
    const auto rho = rnd(NGLLEM, 57, 0.5, 2.0), s = rnd(NGLLEM*NDIM, 58), lam = rnd(NGLLEM*NDIM, 59);
    const auto H = rnd(NDIM*NDIM*NGLLEM, 61), P = rnd(NDIM*NGLLEM, 62);
    const auto dH = rnd(NDIM*NDIM*NGLLEM, 64), dP = rnd(NDIM*NGLLEM, 65);
    auto pair = [&](const std::vector<Real> &HH, const std::vector<Real> &PP) {
        std::vector<Real> force(NGLLEM*NDIM, 0.0);
        const View<const Real,2> sv(s.data(), NGLLEM, NDIM), rv(rho.data(), 1, NGLLEM);
        kernels::add_gravity_force_el(sv, rv, View<const Real,4>(HH.data(), 1, NDIM, NDIM, NGLLEM),
            v3(zeros3()), e.c(), e.jd(), View<Real,2>(force.data(), NGLLEM, NDIM), 0, 1, 0, false);
        kernels::add_prestress_force_el(sv, v3(PP), e.c(), e.jd(), e.jm(),
            View<Real,2>(force.data(), NGLLEM, NDIM), 0, 1, 0, false);
        return plain_dot(lam, force);
    };
    const double inc = pair(plus(H, dH), plus(P, dP)) - pair(H, P);
    std::vector<Real> lH(NDIM*NDIM*NGLLEM, 0.0), lP(NDIM*NGLLEM, 0.0);
    kernels::gasi_reference_sensitivity_el(1.0, View<const Real,2>(s.data(), NGLLEM, NDIM),
        View<const Real,2>(lam.data(), NGLLEM, NDIM), View<const Real,2>(rho.data(), 1, NGLLEM),
        e.c(), e.jd(), e.jm(), View<Real,4>(lH.data(), 1, NDIM, NDIM, NGLLEM), v3m(lP), 0, 1);
    const double pred = plain_dot(lH, dH) + plain_dot(lP, dP);
    const double sc = abs_scale(lH, dH) + abs_scale(lP, dP);
    EXPECT_NEAR(pred, inc, 2e-4 * sc) << pred << " vs " << inc;
}

// fluid: <eta, scalar force> + <mu, J w a_u> through kg = g/kappa and
// A = grad ln rho - rho g/kappa; quadratic in g, so a central difference is exact
TEST(GasiReference, FluidSensitivities)
{
    libgll::initialize();
    ShearedElement e;
    const auto rho = rnd(NGLLEM, 66, 0.5, 2.0), kappa = rnd(NGLLEM, 67, 1.0, 2.0);
    const auto g = rnd(NGLLEM*NDIM, 68), dg = rnd(NGLLEM*NDIM, 69);
    const auto chi = rnd(NGLLEM, 70), u = rnd(NDIM*NGLLEM, 71), dd = rnd(NGLLEM, 72);
    const auto eta = rnd(NGLLEM, 73), mu = rnd(NDIM*NGLLEM, 74);
    const auto q = plus(gradient(e, chi), u);
    const auto m = vec_mass(e);
    auto coefs = [&](const std::vector<Real> &gg, std::vector<Real> &kg, std::vector<Real> &A) {
        kg.assign(NDIM*NGLLEM, 0.0); A.assign(NDIM*NGLLEM, 0.0);
        kernels::gasi_fluid_coefficients(View<Real,2>(const_cast<Real*>(rho.data()), 1, NGLLEM),
            View<Real,2>(const_cast<Real*>(kappa.data()), 1, NGLLEM),
            View<Real,2>(const_cast<Real*>(gg.data()), NGLLEM, NDIM),
            View<int,2>(const_cast<int*>(e.conn.data()), 1, NGLLEM),
            View<Real,4>(const_cast<Real*>(e.jacomat.data()), 1, NDIM, NDIM, NGLLEM),
            v3m(kg), v3m(A), 0, 1);
    };
    auto pair = [&](Real eps) {
        std::vector<Real> gg(g.size()), kg, A;
        for(size_t i = 0; i < g.size(); ++i) gg[i] = g[i] + eps * dg[i];
        coefs(gg, kg, A);
        std::vector<Real> force(NGLLEM, 0.0), a(NDIM*NGLLEM, 0.0);
        kernels::add_fluid_scalar_gravity_force(v1(chi), v3(u), View<const Real,2>(rho.data(), 1, NGLLEM),
            v3(kg), e.c(), e.jd(), e.jm(), v1m(force), 0, 1, 0, false);
        kernels::gasi_aux_acceleration(v1(zeros1()), v1(dd), 0.0, v3(zeros3()), v3(q), v3(kg), v3(A),
            View<const Real,2>(rho.data(), 1, NGLLEM), View<const Real,2>(gg.data(), NGLLEM, NDIM),
            v3(zeros3()), e.c(), e.c(), e.jm(), kNoRotation, 0.0, v3m(a), 0, 1, false);
        double s = plain_dot(eta, force);
        for(size_t i = 0; i < a.size(); ++i) s += double(mu[i]) * m[i] * a[i];
        return s;
    };
    const Real eps = 1e-2;
    const double dQ = (pair(eps) - pair(-eps)) / (2 * eps);
    std::vector<Real> kg, A, lg(NGLLEM*NDIM, 0.0);
    coefs(g, kg, A);
    kernels::gasi_reference_sensitivity_ac(1.0, v1(dd), v3(q), v1(eta), v3(mu),
        View<const Real,2>(rho.data(), 1, NGLLEM), View<const Real,2>(kappa.data(), 1, NGLLEM),
        v3(A), View<const Real,2>(g.data(), NGLLEM, NDIM), e.c(), e.c(), e.jd(),
        View<Real,2>(lg.data(), NGLLEM, NDIM), 0, 1);
    EXPECT_NEAR(plain_dot(lg, dg), dQ, 1e-3 * abs_scale(lg, dg)) << plain_dot(lg, dg) << " vs " << dQ;
}

// Sigma_FS: <lam, rho_F (n.s) g> is linear in g
TEST(GasiReference, InterfaceSensitivity)
{
    libgll::initialize();
    ShearedElement e;
    std::vector<int> faces = {0}, gll_nodes(NGLLSF), ig2local(NGLLEM);
    for(int i = 0; i < NGLLSF; ++i) gll_nodes[i] = i;
    for(int q = 0; q < NGLLEM; ++q) ig2local[q] = q;
    const auto norm = rnd(NGLLSF*NDIM, 75), jacow = rnd(NGLLSF, 76, 0.1, 1.0),
               rho = rnd(NGLLEM, 77, 0.5, 2.0), g = rnd(NGLLEM*NDIM, 78), dg = rnd(NGLLEM*NDIM, 79),
               s = rnd(NGLLEM*NDIM, 80), lam = rnd(NGLLEM*NDIM, 81);
    const View<const int,1> fv(faces.data(), 1), il(ig2local.data(), NGLLEM);
    const View<const int,2> gn(gll_nodes.data(), 1, NGLLSF);
    const View<const Real,3> nv(norm.data(), 1, NGLLSF, NDIM);
    const View<const Real,2> jw(jacow.data(), 1, NGLLSF), rv(rho.data(), 1, NGLLEM);
    std::vector<Real> f0(NGLLEM*NDIM, 0.0), f1(NGLLEM*NDIM, 0.0), lg(NGLLEM*NDIM, 0.0);
    const auto g1 = plus(g, dg);
    kernels::add_interface_gravity_force_ac2el(fv, gn, nv, jw, e.c(), il,
        View<const Real,2>(s.data(), NGLLEM, NDIM), rv, View<const Real,2>(g.data(), NGLLEM, NDIM),
        View<Real,2>(f0.data(), NGLLEM, NDIM), 1, false);
    kernels::add_interface_gravity_force_ac2el(fv, gn, nv, jw, e.c(), il,
        View<const Real,2>(s.data(), NGLLEM, NDIM), rv, View<const Real,2>(g1.data(), NGLLEM, NDIM),
        View<Real,2>(f1.data(), NGLLEM, NDIM), 1, false);
    kernels::gasi_reference_sensitivity_interface(1.0, fv, gn, nv, jw, e.c(), il,
        View<const Real,2>(s.data(), NGLLEM, NDIM), View<const Real,2>(lam.data(), NGLLEM, NDIM), rv,
        View<Real,2>(lg.data(), NGLLEM, NDIM), 1);
    const double inc = plain_dot(lam, f1) - plain_dot(lam, f0);
    EXPECT_NEAR(plain_dot(lg, dg), inc, 2e-5 * abs_scale(lg, dg)) << plain_dot(lg, dg) << " vs " << inc;
}
