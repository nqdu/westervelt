#include "gtest/gtest.h"

#include "constants.hpp"
#include "kernels/gravity.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"

#include <cstdint>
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

// Eq. (93) has ONE gravity-prestress divergence, assembled by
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
        View<const Real,2>(f.rho.data(), 1, NGLLEM),
        View<const Real,3>(grad_p0.data(), 1, NDIM, NGLLEM),
        View<const Real,2>(f.g.data(), NGLLEM, NDIM),
        View<const int,2>(e.conn.data(), 1, NGLLEM),
        View<const Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<const Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    Real total = 0.0;
    for(size_t i = 0; i < force.size(); ++i) total += force[i];
    EXPECT_NEAR(total, 0.0, 1e-4);
}

TEST(GravityForceKernel, FluidPotentialGradientIsADiagonalLoad)
{
    libgll::initialize();
    UnitElement e;
    GravityFields f;

    const Real rho = 1.7;
    std::fill(f.rho.begin(), f.rho.end(), rho);
    for(int q = 0; q < NGLLEM; ++q) {
        f.grad_phi[0*NGLLEM + q] = 1.0;
        f.grad_phi[1*NGLLEM + q] = 2.0;
        f.grad_phi[2*NGLLEM + q] = 3.0;
    }

    std::vector<Real> displ(NDIM * NGLLEM, 0.0);  // s = 0 => q = rho*s = 0
    std::vector<Real> force(NDIM * NGLLEM, 0.0);

    kernels::add_gravity_force_fluid_u(
        View<Real,3>(displ.data(), 1, NDIM, NGLLEM),
        View<Real,2>(f.rho.data(), 1, NGLLEM),
        View<Real,2>(f.g.data(), NGLLEM, NDIM),
        View<Real,4>(f.H.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,3>(f.grad_phi.data(), 1, NDIM, NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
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

TEST(GravityForceKernel, FluidGammaDivergenceConservesTotalForce)
{
    libgll::initialize();
    UnitElement e;
    GravityFields f;

    std::fill(f.rho.begin(), f.rho.end(), 2.0);
    for(int q = 0; q < NGLLEM; ++q) {
        f.g[q*NDIM + 0] = 1.0;
        f.g[q*NDIM + 1] = -2.0;
        f.g[q*NDIM + 2] = 0.5;
    }

    // constant acoustic displacement a, so q = rho*s is constant and the
    // Gamma divergence integrates to zero
    const Real a[NDIM] = {1.0, -1.0, 2.0};
    std::vector<Real> displ(NDIM * NGLLEM, 0.0);
    for(int q = 0; q < NGLLEM; ++q) {
        for(int i = 0; i < NDIM; ++i) displ[i*NGLLEM + q] = a[i];  // element-wise layout
    }
    std::vector<Real> force(NDIM * NGLLEM, 0.0);

    kernels::add_gravity_force_fluid_u(
        View<Real,3>(displ.data(), 1, NDIM, NGLLEM),
        View<Real,2>(f.rho.data(), 1, NGLLEM),
        View<Real,2>(f.g.data(), NGLLEM, NDIM),
        View<Real,4>(f.H.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,3>(f.grad_phi.data(), 1, NDIM, NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    Real total = 0.0;
    for(size_t i = 0; i < force.size(); ++i) total += force[i];
    EXPECT_NEAR(total, 0.0, 1e-3);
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

TEST(GravityForceKernel, FluidGammaDivergenceUsesTheFullNonSymmetricTensor)
{
    libgll::initialize();
    UnitElement e;
    GravityFields f;

    std::fill(f.rho.begin(), f.rho.end(), 1.0);   // only scales grad_phi, kept 0
    for(int q = 0; q < NGLLEM; ++q) {
        f.g[q*NDIM + 0] = 0.0;
        f.g[q*NDIM + 1] = 1.0;
        f.g[q*NDIM + 2] = 0.0;
    }

    // q = grad(chi) + w = (x, 0, 0), with w = 0 so grad_chi carries it all
    std::vector<Real> grad_chi(NDIM * NGLLEM, 0.0);
    std::vector<Real> w(NGLLEM * NDIM, 0.0);
    for(int iz = 0; iz < NGLLZ; ++iz)
        for(int iy = 0; iy < NGLLY; ++iy)
            for(int ix = 0; ix < NGLLX; ++ix)
                grad_chi[0*NGLLEM + UnitElement::idx(iz,iy,ix)] =
                    static_cast<Real>(libgll::knots[ix]);

    std::vector<Real> force(NGLLEM * NDIM, 0.0);
    kernels::add_aux_fluid_gravity_force(
        View<Real,3>(grad_chi.data(), 1, NDIM, NGLLEM),
        View<Real,2>(w.data(), NGLLEM, NDIM),
        View<Real,2>(f.rho.data(), 1, NGLLEM),
        View<Real,2>(f.g.data(), NGLLEM, NDIM),
        View<Real,4>(f.H.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,3>(f.grad_phi.data(), 1, NDIM, NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    int checked = 0;
    for(int q = 0; q < NGLLEM; ++q) {
        if(!is_interior_node(q)) continue;
        const Real wq = libgll::wgll_elem[q];
        EXPECT_NEAR(force[q*NDIM + 0],  0.0,   1e-5 + 1e-3*wq) << "x at node " << q;
        EXPECT_NEAR(force[q*NDIM + 1], -1.0*wq, 1e-5 + 1e-3*wq) << "y at node " << q;
        EXPECT_NEAR(force[q*NDIM + 2],  0.0,   1e-5 + 1e-3*wq) << "z at node " << q;
        ++checked;
    }
    EXPECT_GT(checked, 0);
}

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
        View<const Real,2>(f.rho.data(), 1, NGLLEM),
        View<const Real,3>(grad_p0.data(), 1, NDIM, NGLLEM),
        View<const Real,2>(f.g.data(), NGLLEM, NDIM),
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

// The auxiliary Coriolis load is a pointwise quadrature load, not a weak-form
// divergence, so it holds at EVERY node rather than only the interior ones.
// grad(chi_dot) is formed inside the kernel, so a linear chi_dot also pins the
// element gradient.
TEST(Coriolis, AuxiliaryLoadUsesTheGradientOfChiDot)
{
    libgll::initialize();
    UnitElement e;

    // chi_dot = x  =>  grad(chi_dot) = (1,0,0); w_dot = 0
    std::vector<Real> dchi(NGLLEM, 0.0);
    for(int iz = 0; iz < NGLLZ; ++iz)
        for(int iy = 0; iy < NGLLY; ++iy)
            for(int ix = 0; ix < NGLLX; ++ix)
                dchi[UnitElement::idx(iz,iy,ix)] = static_cast<Real>(libgll::knots[ix]);

    std::vector<Real> w_dot(NGLLEM * NDIM, 0.0);
    std::vector<Real> force(NGLLEM * NDIM, 0.0);
    const Real omega[NDIM] = {0.0, 0.0, 1.0};

    kernels::add_aux_coriolis_force(
        View<Real,1>(dchi.data(), NGLLEM),
        View<Real,2>(w_dot.data(), NGLLEM, NDIM),
        omega,
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        kFinite(),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    // v = (1,0,0), Omega x v = (0,1,0), load = -2 Jw (Omega x v)
    for(int q = 0; q < NGLLEM; ++q) {
        const Real wq = libgll::wgll_elem[q];
        EXPECT_NEAR(force[q*NDIM + 0],  0.0,     1e-5) << "x at node " << q;
        EXPECT_NEAR(force[q*NDIM + 1], -2.0*wq,  1e-4) << "y at node " << q;
        EXPECT_NEAR(force[q*NDIM + 2],  0.0,     1e-5) << "z at node " << q;
    }
}

// w_dot enters the same cross product as grad(chi_dot): with chi_dot constant
// the load must come entirely from w_dot.
TEST(Coriolis, AuxiliaryLoadIncludesTheAuxiliaryVelocity)
{
    libgll::initialize();
    UnitElement e;

    std::vector<Real> dchi(NGLLEM, 4.2);   // constant => grad(chi_dot) = 0
    std::vector<Real> w_dot(NGLLEM * NDIM, 0.0);
    for(int q = 0; q < NGLLEM; ++q) w_dot[q*NDIM + 0] = 1.0;   // w_dot = (1,0,0)

    std::vector<Real> force(NGLLEM * NDIM, 0.0);
    const Real omega[NDIM] = {0.0, 0.0, 1.0};

    kernels::add_aux_coriolis_force(
        View<Real,1>(dchi.data(), NGLLEM),
        View<Real,2>(w_dot.data(), NGLLEM, NDIM),
        omega,
        View<int,2>(e.conn.data(), 1, NGLLEM),
        View<Real,2>(e.jacodet.data(), 1, NGLLEM),
        View<Real,4>(e.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        kFinite(),
        View<Real,2>(force.data(), NGLLEM, NDIM),
        0, 1, 0, false);

    for(int q = 0; q < NGLLEM; ++q) {
        const Real wq = libgll::wgll_elem[q];
        EXPECT_NEAR(force[q*NDIM + 0],  0.0,    1e-5) << "x at node " << q;
        EXPECT_NEAR(force[q*NDIM + 1], -2.0*wq, 1e-4) << "y at node " << q;
        EXPECT_NEAR(force[q*NDIM + 2],  0.0,    1e-5) << "z at node " << q;
    }
}
