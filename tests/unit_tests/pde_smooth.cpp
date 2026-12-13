// xpde_smooth (solver/heat/smooth.cpp) and the heat-solver hooks it needs:
// the off-diagonal conductivity of compute_forces_heat, the per-domain run, the
// widths it produces in a Cartesian and in a spherical (r, theta, phi) frame, the
// pole rule and the WSEM_USE_CURVSYS rule. Plan: .claude/plans/pde-smooth.md, S3.
#include "gtest/gtest.h"

#include "constants.hpp"
#include "database/database.hpp"
#include "kernels/heat_eq.hpp"
#include "mesh/Mesh.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "solver/heat/smooth.hpp"

#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <vector>

using namespace WaveSem3D;
using namespace constants;
namespace ps = WaveSem3D::pde_smooth;

namespace {

constexpr int FLUID = static_cast<int>(MaterialType::FLUID);
constexpr int SOLID = static_cast<int>(MaterialType::SOLID);

#ifdef WSEM_USE_CURVSYS
constexpr bool CURVSYS = true;
#else
constexpr bool CURVSYS = false;
#endif

int idx3(int iz, int iy, int ix) { return (iz * NGLLY + iy) * NGLLX + ix; }

// ---------------------------------------------------------------------------
// one affine element x = A xi, for the kernel-level tests
// ---------------------------------------------------------------------------
struct AffineElement {
    double A[3][3] = {{1.0, 0.2, 0.1}, {0.0, 0.9, 0.3}, {0.1, 0.0, 1.1}};   // dx_i/dxi_j
    std::vector<int> conn = std::vector<int>(NGLLEM);
    std::vector<Real> jacodet = std::vector<Real>(NGLLEM);
    std::vector<Real> jacomat = std::vector<Real>(NDIM * NDIM * NGLLEM);
    std::vector<std::array<double,3>> x = std::vector<std::array<double,3>>(NGLLEM);
    double det = 0;

    AffineElement() {
        det = A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1])
            - A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0])
            + A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]);
        double inv[3][3];
        for(int i = 0; i < 3; i ++) for(int j = 0; j < 3; j ++) {
            const int i1 = (j+1)%3, i2 = (j+2)%3, j1 = (i+1)%3, j2 = (i+2)%3;
            inv[i][j] = (A[i1][j1]*A[i2][j2] - A[i1][j2]*A[i2][j1]) / det;
        }
        for(int iz = 0; iz < NGLLZ; iz ++)
        for(int iy = 0; iy < NGLLY; iy ++)
        for(int ix = 0; ix < NGLLX; ix ++) {
            const int q = idx3(iz,iy,ix);
            conn[q] = q;
            jacodet[q] = det;
            const double xi[3] = {libgll::knots[ix], libgll::knots[iy], libgll::knots[iz]};
            for(int i = 0; i < 3; i ++) {
                x[q][i] = A[i][0]*xi[0] + A[i][1]*xi[1] + A[i][2]*xi[2];
                // jacomat(i,j) = dxi_i/dx_j
                for(int j = 0; j < 3; j ++) jacomat[(i * NDIM + j) * NGLLEM + q] = inv[i][j];
            }
        }
    }
};

// a full SPD conductivity D = R diag(e) R^T
void full_tensor(double D[3][3])
{
    const double a = 0.4, b = -0.7, c = 1.1;   // rotation angles
    const double Rx[3][3] = {{1,0,0},{0,std::cos(a),-std::sin(a)},{0,std::sin(a),std::cos(a)}};
    const double Ry[3][3] = {{std::cos(b),0,std::sin(b)},{0,1,0},{-std::sin(b),0,std::cos(b)}};
    const double Rz[3][3] = {{std::cos(c),-std::sin(c),0},{std::sin(c),std::cos(c),0},{0,0,1}};
    double T[3][3] = {}, R[3][3] = {};
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) for(int k=0;k<3;k++) T[i][j] += Ry[i][k]*Rz[k][j];
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) for(int k=0;k<3;k++) R[i][j] += Rx[i][k]*T[k][j];
    const double e[3] = {1.0, 0.5, 0.2};
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
        D[i][j] = 0;
        for(int k=0;k<3;k++) D[i][j] += R[i][k]*e[k]*R[j][k];
    }
}

// ---------------------------------------------------------------------------
// an in-memory structured mesh of unit elements, (u,v,w) centred on 0, mapped
// by `map`; the lowest nz_fluid element layers are FLUID, the rest SOLID
// ---------------------------------------------------------------------------
using MapFn = std::function<std::array<double,3>(double,double,double)>;

std::unique_ptr<Mesh> make_box_mesh(int nx, int ny, int nz, int nz_fluid, const MapFn &map,
                                    int *center_node = nullptr)
{
    const int N1 = NGLLX - 1;
    const int nI = nx * N1 + 1, nJ = ny * N1 + 1, nK = nz * N1 + 1;
    const int nf = nx * ny * nz_fluid, ns = nx * ny * (nz - nz_fluid);

    std::vector<MaterialBatch> layout(static_cast<int>(MaterialType::SIZE));
    layout[FLUID] = MaterialBatch{0, 0, 0, nf, 0};
    layout[SOLID] = MaterialBatch{nf, 0, 0, ns, 0};

    auto mesh = std::make_unique<Mesh>();
    mesh->initialize(nf + ns, layout);
    mesh->ndof = nI * nJ * nK;
    mesh->num_nbrs = 0;
    mesh->nbr_ptr = {0};
    mesh->SCALE_LENGTH = 1;
    mesh->nelmnts_abs = 0;
    mesh->globcoord = mesh->add<Real>("globcoord", mesh->ndof, NDIM);

    // fluid elements first, then solid, as the batches require
    std::vector<std::array<int,3>> order;
    for(int pass = 0; pass < 2; pass ++)
    for(int ez = 0; ez < nz; ez ++) {
        if((pass == 0) != (ez < nz_fluid)) continue;
        for(int ey = 0; ey < ny; ey ++)
        for(int ex = 0; ex < nx; ex ++) order.push_back({ex, ey, ez});
    }

    for(int e = 0; e < (int)order.size(); e ++) {
        const auto [ex, ey, ez] = order[e];
        mesh->elem_mat_type[e] = ez < nz_fluid ? FLUID : SOLID;
        mesh->is_abs[e] = 0;
        for(int iz = 0; iz < NGLLZ; iz ++)
        for(int iy = 0; iy < NGLLY; iy ++)
        for(int ix = 0; ix < NGLLX; ix ++) {
            const int I = ex * N1 + ix, J = ey * N1 + iy, K = ez * N1 + iz;
            mesh->conn(e, idx3(iz,iy,ix)) = (K * nJ + J) * nI + I;
        }
        for(int kz = 0; kz < NCTRL; kz ++)
        for(int ky = 0; ky < NCTRL; ky ++)
        for(int kx = 0; kx < NCTRL; kx ++) {
            const double s = 1.0 / (NCTRL - 1);
            const double u = -0.5 * nx + ex + kx * s;
            const double v = -0.5 * ny + ey + ky * s;
            const double w = -0.5 * nz + ez + kz * s;
            const auto p = map(u, v, w);
            const int ic = (kz * NCTRL + ky) * NCTRL + kx;
            for(int d = 0; d < NDIM; d ++) mesh->skelcoord(e, ic, d) = p[d];
        }
    }
    mesh->compute_jacobian();   // GLL coordinates, Jacobians, to_device()

    if(center_node) {
        const int I = (nx / 2) * N1, J = (ny / 2) * N1, K = (nz / 2) * N1;
        *center_node = (K * nJ + J) * nI + I;
    }
    return mesh;
}

MapFn cartesian_map(double x0 = 0, double y0 = 0, double z0 = 0)
{
    return [=](double u, double v, double w) { return std::array<double,3>{x0 + u, y0 + v, z0 + w}; };
}

// local frame at colatitude th, longitude ph: rows r_hat, e_theta, e_phi
// (the columns 2, 0, 1 of Cube2SphTransformer's rot_matrix, transform.cpp:340)
void local_frame(double th, double ph, double F[3][3])
{
    const double r[3]  = {std::sin(th)*std::cos(ph), std::sin(th)*std::sin(ph), std::cos(th)};
    const double et[3] = {std::cos(th)*std::cos(ph), std::cos(th)*std::sin(ph), -std::sin(th)};
    const double ep[3] = {-std::sin(ph), std::cos(ph), 0.};
    for(int i = 0; i < 3; i ++) { F[0][i] = r[i]; F[1][i] = et[i]; F[2][i] = ep[i]; }
}

// a chunk of a shell of radius R0 centred on (th, ph): u along e_phi, v along
// -e_theta (north), w radial; gnomonic in (u, v)
MapFn shell_map(double R0, double th, double ph)
{
    double F[3][3];
    local_frame(th, ph, F);
    std::array<double,9> f;
    for(int i = 0; i < 3; i ++) for(int j = 0; j < 3; j ++) f[i*3+j] = F[i][j];
    return [=](double u, double v, double w) {
        double d[3], n = 0;
        for(int i = 0; i < 3; i ++) {
            d[i] = f[i] + (u / R0) * f[6+i] - (v / R0) * f[3+i];
            n += d[i]*d[i];
        }
        n = std::sqrt(n);
        return std::array<double,3>{(R0 + w)*d[0]/n, (R0 + w)*d[1]/n, (R0 + w)*d[2]/n};
    };
}

int nspec_of(const Mesh &m, int iph)
{
    const auto &b = m.material_batches[iph];
    return b.cnt_reg_mpi + b.cnt_pml_mpi + b.cnt_reg_inner + b.cnt_pml_inner;
}

// element-wise kernel storage of one domain
struct Kernel {
    std::vector<Real> data;
    View<Real,2> v;
    Kernel(int nspec) : data(std::max(1, nspec) * NGLLEM, 0), v(data.data(), nspec, NGLLEM) {}
};

// integral of an element kernel over its domain (GLL quadrature)
double integral(const Mesh &m, int iph, const View<Real,2> &k)
{
    const int s0 = m.material_batches[iph].start_index;
    double sum = 0;
    for(size_t i = 0; i < k.extent(0); i ++)
        for(int q = 0; q < NGLLEM; q ++)
            sum += (double)k(i,q) * m.jacodet(s0 + i, q) * libgll::wgll_elem[q];
    return sum;
}

// second moments of an element kernel in the frame F (rows) around x0:
// cov_ab = <d_a d_b> - <d_a><d_b>, d = F (x - x0)
void moments(const Mesh &m, int iph, const View<Real,2> &k, const double x0[3],
             const double F[3][3], double &M0, double cov[3][3])
{
    const int s0 = m.material_batches[iph].start_index;
    double S0 = 0, S1[3] = {}, S2[3][3] = {};
    for(size_t i = 0; i < k.extent(0); i ++)
        for(int q = 0; q < NGLLEM; q ++) {
            const double w = (double)k(i,q) * m.jacodet(s0 + i, q) * libgll::wgll_elem[q];
            const int node = m.conn(s0 + i, q);
            double d[3];
            for(int a = 0; a < 3; a ++) {
                d[a] = 0;
                for(int c = 0; c < 3; c ++) d[a] += F[a][c] * ((double)m.globcoord(node,c) - x0[c]);
            }
            S0 += w;
            for(int a = 0; a < 3; a ++) {
                S1[a] += w * d[a];
                for(int b = 0; b < 3; b ++) S2[a][b] += w * d[a] * d[b];
            }
        }
    M0 = S0;
    for(int a = 0; a < 3; a ++) for(int b = 0; b < 3; b ++)
        cov[a][b] = S2[a][b] / S0 - (S1[a] / S0) * (S1[b] / S0);
}

// a kernel equal to 1 at every GLL point that sits on `node`, 0 elsewhere: its
// nodal projection is the discrete delta at `node`
void point_kernel(const Mesh &m, int iph, int node, View<Real,2> k)
{
    const int s0 = m.material_batches[iph].start_index;
    for(size_t i = 0; i < k.extent(0); i ++)
        for(int q = 0; q < NGLLEM; q ++) k(i,q) = m.conn(s0 + i, q) == node ? 1 : 0;
}

ps::Options quiet(std::array<double,3> sigma, bool spherical, bool keep_abs = true)
{
    ps::Options o;
    o.sigma = sigma;
    o.spherical = spherical;
    o.keep_abs = keep_abs;
    o.verbose = false;
    o.nt_check = 0;
    return o;
}

} // namespace

// ============================================================================
// 1. off-diagonal patch test: interior nodes of C^-1(-K u) = 2 tr(DB) for u = x^T B x
// ============================================================================
TEST(PdeSmoothKernel, OffDiagonalPatchTest)
{
    libgll::initialize();
    AffineElement el;
    double D[3][3];
    full_tensor(D);
    const double B[3][3] = {{0.7, 0.3, -0.2}, {0.3, -0.4, 0.5}, {-0.2, 0.5, 0.9}};
    double expect = 0;
    for(int i = 0; i < 3; i ++) for(int j = 0; j < 3; j ++) expect += 2 * D[i][j] * B[j][i];

    std::vector<Real> theta(NGLLEM), force(NGLLEM, 0), kd(NDIM * NGLLEM), ko(3 * NGLLEM);
    for(int q = 0; q < NGLLEM; q ++) {
        double u = 0;
        for(int i = 0; i < 3; i ++) for(int j = 0; j < 3; j ++) u += el.x[q][i] * B[i][j] * el.x[q][j];
        theta[q] = u;
        kd[0 * NGLLEM + q] = D[0][0]; kd[1 * NGLLEM + q] = D[1][1]; kd[2 * NGLLEM + q] = D[2][2];
        ko[0 * NGLLEM + q] = D[0][1]; ko[1 * NGLLEM + q] = D[0][2]; ko[2 * NGLLEM + q] = D[1][2];
    }
    kernels::compute_forces_heat(
        View<Real,1>(theta.data(), NGLLEM), View<int,2>(el.conn.data(), 1, NGLLEM),
        View<Real,2>(el.jacodet.data(), 1, NGLLEM), View<Real,4>(el.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,3>(kd.data(), 1, NDIM, NGLLEM), View<Real,3>(ko.data(), 1, 3, NGLLEM),
        0, 1, View<Real,1>(force.data(), NGLLEM), false);

    int n = 0;
    for(int iz = 1; iz < NGLLZ-1; iz ++)
    for(int iy = 1; iy < NGLLY-1; iy ++)
    for(int ix = 1; ix < NGLLX-1; ix ++) {
        const int q = idx3(iz,iy,ix);
        const double val = force[q] / (libgll::wgll_elem[q] * el.det);
        EXPECT_NEAR(val, expect, 2e-4 * std::abs(expect)) << "GLL (" << ix << "," << iy << "," << iz << ")";
        n ++;
    }
    EXPECT_GT(n, 0);
    // the off-diagonal part matters here: the diagonal-only answer is different
    double diag_only = 0;
    for(int i = 0; i < 3; i ++) diag_only += 2 * D[i][i] * B[i][i];
    EXPECT_GT(std::abs(diag_only - expect), 0.05 * std::abs(expect));
}

// ============================================================================
// 2. k_off empty vs k_off = 0: the same force
// ============================================================================
TEST(PdeSmoothKernel, EmptyAndZeroOffDiagonalAgree)
{
    libgll::initialize();
    AffineElement el;
    std::mt19937 gen(7);
    std::uniform_real_distribution<double> U(-1, 1);
    std::vector<Real> theta(NGLLEM), kd(NDIM * NGLLEM), ko(3 * NGLLEM, 0);
    for(int q = 0; q < NGLLEM; q ++) theta[q] = U(gen);
    for(auto &v : kd) v = 1.5 + U(gen);

    std::vector<Real> f_empty(NGLLEM, 0), f_zero(NGLLEM, 0);
    auto call = [&](View<const Real,3> off, std::vector<Real> &f) {
        kernels::compute_forces_heat(
            View<Real,1>(theta.data(), NGLLEM), View<int,2>(el.conn.data(), 1, NGLLEM),
            View<Real,2>(el.jacodet.data(), 1, NGLLEM), View<Real,4>(el.jacomat.data(), 1, NDIM, NDIM, NGLLEM),
            View<Real,3>(kd.data(), 1, NDIM, NGLLEM), off,
            0, 1, View<Real,1>(f.data(), NGLLEM), false);
    };
    call(View<const Real,3>{}, f_empty);
    call(View<const Real,3>(ko.data(), 1, 3, NGLLEM), f_zero);
    for(int q = 0; q < NGLLEM; q ++) EXPECT_EQ(f_empty[q], f_zero[q]) << "GLL point " << q;
}

// ============================================================================
// 3. a constant stays constant (--keep_abs), and int k dV is conserved per domain
// ============================================================================
TEST(PdeSmooth, ConstantStaysConstantAndIntegralIsConserved)
{
    libgll::initialize();
    // a fluid layer under a solid one, off the axis so --spherical is defined everywhere
    auto mesh = make_box_mesh(6, 6, 6, 3, shell_map(30.0, 0.9, 0.4));
    const auto opt = quiet({1.0, 0.8, 1.3}, true);

    for(int iph : {FLUID, SOLID}) {
        const int ns = nspec_of(*mesh, iph);
        const Real c0 = iph == FLUID ? 2.0 : 5.0;
        Kernel kc(ns), kr(ns);
        std::mt19937 gen(11 + iph);
        std::uniform_real_distribution<double> U(-1, 1);
        for(int i = 0; i < ns; i ++) for(int q = 0; q < NGLLEM; q ++) {
            kc.v(i,q) = c0;
            kr.v(i,q) = U(gen);
        }
        const double I0 = integral(*mesh, iph, kr.v);
        const auto rep = ps::smooth_domain(*mesh, iph, opt, {kc.v, kr.v});
        EXPECT_GT(rep.sched.nt, 10);

        double dev = 0;
        for(int i = 0; i < ns; i ++) for(int q = 0; q < NGLLEM; q ++)
            dev = std::max(dev, std::abs((double)kc.v(i,q) - c0));
        EXPECT_LT(dev, 1e-5 * c0) << "domain " << iph;

        const double I1 = integral(*mesh, iph, kr.v);
        double absint = 0;
        for(int i = 0; i < ns; i ++) for(int q = 0; q < NGLLEM; q ++)
            absint += std::abs(kr.v(i,q)) * mesh->jacodet(mesh->material_batches[iph].start_index + i, q)
                    * libgll::wgll_elem[q];
        EXPECT_NEAR(I1, I0, 1e-5 * absint) << "domain " << iph;
        std::printf("[ domain %d ] nt = %d, integral before %.7g after %.7g\n", iph, rep.sched.nt, I0, I1);
    }
}

// ============================================================================
// 4. domain independence
// ============================================================================
TEST(PdeSmooth, DomainsAreIndependent)
{
    libgll::initialize();
    auto mesh = make_box_mesh(6, 6, 6, 3, shell_map(30.0, 0.9, 0.4));
    const auto opt = quiet({1.2, 1.2, 1.2}, true);
    const int nf = nspec_of(*mesh, FLUID), ns = nspec_of(*mesh, SOLID);

    // solid kernel: 1 in the solid layer on the interface, 0 above
    auto solid_kernel = [&](Kernel &k) {
        for(int i = 0; i < ns; i ++) {
            // lowest solid element layer = first nx*ny solid elements
            for(int q = 0; q < NGLLEM; q ++) k.v(i,q) = i < 36 ? 1 : 0;
        }
    };

    // A: the solid alone
    Kernel ka(ns);
    solid_kernel(ka);
    const double I0 = integral(*mesh, SOLID, ka.v);
    ps::smooth_domain(*mesh, SOLID, opt, {ka.v});

    // B: fluid first (zero kernel), then the solid
    Kernel kf(nf), kb(ns);
    solid_kernel(kb);
    ps::smooth_domain(*mesh, FLUID, opt, {kf.v});
    ps::smooth_domain(*mesh, SOLID, opt, {kb.v});

    for(int i = 0; i < nf; i ++) for(int q = 0; q < NGLLEM; q ++) EXPECT_EQ(kf.v(i,q), 0);
    int ndiff = 0;
    for(int i = 0; i < ns; i ++) for(int q = 0; q < NGLLEM; q ++) ndiff += ka.v(i,q) != kb.v(i,q);
    EXPECT_EQ(ndiff, 0);
    // nothing leaked through the interface: the solid keeps its integral
    EXPECT_NEAR(integral(*mesh, SOLID, ka.v), I0, 1e-5 * I0);

    // and the reverse: a fluid-only kernel stays in the fluid
    Kernel kf2(nf), ks2(ns);
    for(int i = nf - 36; i < nf; i ++) for(int q = 0; q < NGLLEM; q ++) kf2.v(i,q) = 1;
    const double If = integral(*mesh, FLUID, kf2.v);
    ps::smooth_domain(*mesh, FLUID, opt, {kf2.v});
    ps::smooth_domain(*mesh, SOLID, opt, {ks2.v});
    for(int i = 0; i < ns; i ++) for(int q = 0; q < NGLLEM; q ++) EXPECT_EQ(ks2.v(i,q), 0);
    EXPECT_NEAR(integral(*mesh, FLUID, kf2.v), If, 1e-5 * If);
}

// ============================================================================
// 5. widths, Cartesian: a point kernel spreads to sigma_x^2, sigma_y^2, sigma_z^2
// ============================================================================
TEST(PdeSmooth, CartesianWidths)
{
    if(CURVSYS) GTEST_SKIP() << "WSEM_USE_CURVSYS requires --spherical";
    libgll::initialize();
    int c = -1;
    auto mesh = make_box_mesh(12, 12, 12, 0, cartesian_map(3.0, -2.0, 1.0), &c);
    const int ns = nspec_of(*mesh, SOLID);
    const std::array<double,3> sig = {1.0, 1.5, 0.7};

    Kernel k(ns);
    point_kernel(*mesh, SOLID, c, k.v);
    const auto rep = ps::smooth_domain(*mesh, SOLID, quiet(sig, false), {k.v});

    const double x0[3] = {mesh->globcoord(c,0), mesh->globcoord(c,1), mesh->globcoord(c,2)};
    const double I[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    double M0, cov[3][3];
    moments(*mesh, SOLID, k.v, x0, I, M0, cov);
    std::printf("[ cartesian ] nt = %d, measured sigma^2 = (%.5f %.5f %.5f), target (%.5f %.5f %.5f), "
                "cross (%.2e %.2e %.2e)\n", rep.sched.nt, cov[0][0], cov[1][1], cov[2][2],
                sig[0]*sig[0], sig[1]*sig[1], sig[2]*sig[2], cov[0][1], cov[0][2], cov[1][2]);
    for(int a = 0; a < 3; a ++) {
        EXPECT_NEAR(cov[a][a], sig[a]*sig[a], 5e-3 * sig[a]*sig[a]) << "direction " << a;
    }
    EXPECT_LT(std::abs(cov[0][1]), 1e-3);
    EXPECT_LT(std::abs(cov[0][2]), 1e-3);
    EXPECT_LT(std::abs(cov[1][2]), 1e-3);
}

// ============================================================================
// 6. widths, --spherical: (r, theta, phi) at mid-latitude, and through the pole
// ============================================================================
TEST(PdeSmooth, SphericalWidthsAtMidLatitude)
{
    libgll::initialize();
    const double R0 = 40.0, th = 50.0 * M_PI / 180, ph = 25.0 * M_PI / 180;
    int c = -1;
    auto mesh = make_box_mesh(12, 12, 12, 0, shell_map(R0, th, ph), &c);
    const int ns = nspec_of(*mesh, SOLID);
    const std::array<double,3> sig = {1.2, 0.8, 1.6};   // r, theta, phi

    Kernel k(ns);
    point_kernel(*mesh, SOLID, c, k.v);
    const auto rep = ps::smooth_domain(*mesh, SOLID, quiet(sig, true), {k.v});

    const double x0[3] = {mesh->globcoord(c,0), mesh->globcoord(c,1), mesh->globcoord(c,2)};
    double F[3][3];
    local_frame(th, ph, F);
    double M0, cov[3][3];
    moments(*mesh, SOLID, k.v, x0, F, M0, cov);
    std::printf("[ spherical ] nt = %d, measured (r, theta, phi) sigma^2 = (%.5f %.5f %.5f), "
                "target (%.5f %.5f %.5f), cross (%.2e %.2e %.2e)\n", rep.sched.nt,
                cov[0][0], cov[1][1], cov[2][2], sig[0]*sig[0], sig[1]*sig[1], sig[2]*sig[2],
                cov[0][1], cov[0][2], cov[1][2]);
    for(int a = 0; a < 3; a ++) {
        EXPECT_NEAR(cov[a][a], sig[a]*sig[a], 0.02 * sig[a]*sig[a]) << "direction " << a;
    }
    EXPECT_LT(std::abs(cov[0][1]), 0.02);
    EXPECT_LT(std::abs(cov[0][2]), 0.02);
    EXPECT_LT(std::abs(cov[1][2]), 0.02);
}

TEST(PdeSmooth, PoleRule)
{
    libgll::initialize();
    // the frame builder itself
    double D[6];
    const double zp[3] = {0, 0, 2.0}, zm[3] = {0, 0, -3.0};
    const double cu[3] = {1.0, 0.5, 0.7}, ce[3] = {1.0, 0.5, 0.5};
    EXPECT_FALSE(ps::diffusion_tensor(zp, cu, true, D));
    EXPECT_FALSE(ps::diffusion_tensor(zm, cu, true, D));
    ASSERT_TRUE(ps::diffusion_tensor(zp, ce, true, D));
    // c_r r r^T + c_h (I - r r^T) with r = z
    EXPECT_DOUBLE_EQ(D[0], 0.5); EXPECT_DOUBLE_EQ(D[1], 0.5); EXPECT_DOUBLE_EQ(D[2], 1.0);
    EXPECT_DOUBLE_EQ(D[3], 0.0); EXPECT_DOUBLE_EQ(D[4], 0.0); EXPECT_DOUBLE_EQ(D[5], 0.0);
    // the centre: only an isotropic D
    const double o[3] = {0, 0, 0}, ci[3] = {0.3, 0.3, 0.3};
    EXPECT_FALSE(ps::diffusion_tensor(o, ce, true, D));
    EXPECT_TRUE(ps::diffusion_tensor(o, ci, true, D));

    // a chunk centred on the north pole: GLL points on the axis
    const double R0 = 40.0;
    int c = -1;
    auto mesh = make_box_mesh(8, 8, 8, 0, shell_map(R0, 0.0, 0.0), &c);
    MaterialHeat heat;
    heat.initialize(mesh->nelmnts);
    const int nbad = ps::fill_conductivity(*mesh, SOLID, {1.0, 0.5, 0.7}, true, heat);
    EXPECT_GT(nbad, 0);   // smooth_domain aborts on this, naming the count
    EXPECT_EQ(ps::fill_conductivity(*mesh, SOLID, {1.0, 0.5, 0.5}, true, heat), 0);
    std::printf("[ pole ] %d GLL point(s) on the axis with sigma_theta != sigma_phi\n", nbad);

    // equal horizontal sigmas run through the pole: widths (h, h, r) in (x, y, z)
    const int ns = nspec_of(*mesh, SOLID);
    const std::array<double,3> sig = {1.1, 0.9, 0.9};
    Kernel k(ns);
    point_kernel(*mesh, SOLID, c, k.v);
    ps::smooth_domain(*mesh, SOLID, quiet(sig, true), {k.v});
    const double x0[3] = {mesh->globcoord(c,0), mesh->globcoord(c,1), mesh->globcoord(c,2)};
    EXPECT_NEAR(x0[0], 0.0, 1e-6);
    EXPECT_NEAR(x0[1], 0.0, 1e-6);
    const double I[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    double M0, cov[3][3];
    moments(*mesh, SOLID, k.v, x0, I, M0, cov);
    std::printf("[ pole ] measured (x, y, z) sigma^2 = (%.5f %.5f %.5f), target (%.5f %.5f %.5f)\n",
                cov[0][0], cov[1][1], cov[2][2], sig[1]*sig[1], sig[2]*sig[2], sig[0]*sig[0]);
    EXPECT_NEAR(cov[0][0], sig[1]*sig[1], 0.02 * sig[1]*sig[1]);
    EXPECT_NEAR(cov[1][1], sig[2]*sig[2], 0.02 * sig[2]*sig[2]);
    EXPECT_NEAR(cov[2][2], sig[0]*sig[0], 0.02 * sig[0]*sig[0]);
}

// ============================================================================
// 7. sigma_theta == sigma_phi is the reference's D = ch I + (cv - ch) r r^T, and
//    the frame is the one of cube2sph/transform.cpp
// ============================================================================
TEST(PdeSmooth, EqualHorizontalSigmasMatchTheReference)
{
    std::mt19937 gen(3);
    std::uniform_real_distribution<double> U(-1, 1);
    const double cv = 0.11, ch = 0.037;
    for(int n = 0; n < 200; n ++) {
        double x[3] = {5 * U(gen), 5 * U(gen), 5 * U(gen)};
        const double r = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
        const double c3[3] = {cv, ch, ch};
        double D[6];
        ASSERT_TRUE(ps::diffusion_tensor(x, c3, true, D));
        double Ref[3][3];
        for(int i = 0; i < 3; i ++) for(int j = 0; j < 3; j ++)
            Ref[i][j] = ch * (i == j) + (cv - ch) * x[i] * x[j] / (r * r);
        EXPECT_NEAR(D[0], Ref[0][0], 1e-14); EXPECT_NEAR(D[1], Ref[1][1], 1e-14);
        EXPECT_NEAR(D[2], Ref[2][2], 1e-14); EXPECT_NEAR(D[3], Ref[0][1], 1e-14);
        EXPECT_NEAR(D[4], Ref[0][2], 1e-14); EXPECT_NEAR(D[5], Ref[1][2], 1e-14);

        // three different values: the eigenvectors are rot_matrix's columns
        const double cr = 0.3, ct = 0.2, cp = 0.05;
        const double c4[3] = {cr, ct, cp};
        ASSERT_TRUE(ps::diffusion_tensor(x, c4, true, D));
        const double M[3][3] = {{D[0], D[3], D[4]}, {D[3], D[1], D[5]}, {D[4], D[5], D[2]}};
        const double th = std::acos(x[2] / r), ph = std::atan2(x[1], x[0]);
        double F[3][3];
        local_frame(th, ph, F);
        const double ev[3] = {cr, ct, cp};
        for(int a = 0; a < 3; a ++) {
            for(int i = 0; i < 3; i ++) {
                double Mv = 0;
                for(int j = 0; j < 3; j ++) Mv += M[i][j] * F[a][j];
                EXPECT_NEAR(Mv, ev[a] * F[a][i], 1e-13);
            }
        }
    }
}

// ============================================================================
// schedule: nt = ceil(smax^2 / (2 cmax)), c_k = sigma_k^2 / (2 nt) <= cmax
// ============================================================================
TEST(PdeSmooth, Schedule)
{
    const auto s = ps::make_schedule(0.3, {2.0, 1.0, 0.0});
    const double cmax = 0.09 / 9;
    EXPECT_DOUBLE_EQ(s.cmax, cmax);
    EXPECT_EQ(s.nt, (int)std::ceil(4.0 / (2 * cmax)));
    EXPECT_LE(s.c[0], cmax);
    EXPECT_NEAR(2 * s.c[0] * s.nt, 4.0, 1e-12);
    EXPECT_NEAR(2 * s.c[1] * s.nt, 1.0, 1e-12);
    EXPECT_EQ(s.c[2], 0.0);
    EXPECT_EQ(ps::make_schedule(0.3, {0, 0, 0}).nt, 0);
}

// ============================================================================
// absorbing layers: their nodes are 0 after smoothing unless --keep_abs
// ============================================================================
TEST(PdeSmooth, AbsorbingLayerNodesAreZeroed)
{
    libgll::initialize();
    auto mesh = make_box_mesh(6, 6, 6, 0, shell_map(30.0, 0.9, 0.4));
    const int ns = nspec_of(*mesh, SOLID);
    // the outermost element layer (top) is "absorbing"
    std::vector<uint8_t> node_abs(mesh->ndof, 0);
    for(int e = ns - 36; e < ns; e ++) {
        mesh->is_abs[e] = 1;
        for(int q = 0; q < NGLLEM; q ++) node_abs[mesh->conn(e,q)] = 1;
    }
    Kernel k0(ns), k1(ns);
    for(int i = 0; i < ns; i ++) for(int q = 0; q < NGLLEM; q ++) k0.v(i,q) = k1.v(i,q) = 1;
    ps::smooth_domain(*mesh, SOLID, quiet({1.0, 1.0, 1.0}, true, false), {k0.v});
    ps::smooth_domain(*mesh, SOLID, quiet({1.0, 1.0, 1.0}, true, true), {k1.v});
    int nz = 0, nabs = 0;
    for(int i = 0; i < ns; i ++) for(int q = 0; q < NGLLEM; q ++) {
        if(!node_abs[mesh->conn(i,q)]) continue;
        nabs ++;
        nz += k0.v(i,q) != 0;
        EXPECT_NEAR(k1.v(i,q), 1.0, 1e-5);
    }
    EXPECT_GT(nabs, 0);
    EXPECT_EQ(nz, 0);
    for(int e = 0; e < ns; e ++) mesh->is_abs[e] = 0;
}

// ============================================================================
// 9. a WSEM_USE_CURVSYS build refuses to run without --spherical
// ============================================================================
TEST(PdeSmooth, CurvsysRequiresSpherical)
{
    ps::Options o;
    o.sigma = {1, 1, 1};
    o.spherical = false;
    const std::string msg = ps::check_options(o);
    if(CURVSYS) {
        EXPECT_NE(msg.find("--spherical"), std::string::npos) << msg;
        EXPECT_NE(msg.find("SIGMA_R SIGMA_THETA SIGMA_PHI"), std::string::npos) << msg;
    }
    else {
        EXPECT_TRUE(msg.empty()) << msg;
    }
    o.spherical = true;
    EXPECT_TRUE(ps::check_options(o).empty());
    o.sigma = {1, -1, 1};
    EXPECT_FALSE(ps::check_options(o).empty());
}

// ============================================================================
// 8. GPU vs CPU
// ============================================================================
#ifdef WSEM_USE_GPU
namespace {
struct GpuModeGuard {
    bool saved;
    GpuModeGuard() : saved(gpu::GPU_MODE) {}
    ~GpuModeGuard() { gpu::GPU_MODE = saved; }
};
}

TEST(PdeSmoothKernelDevice, OffDiagonalMatchesHost)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "heat is not on the Metal backend";
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    using gpu::NGLL3PAD;
    libgll::initialize();
    GpuModeGuard guard;
    gpu::initialize(true);
    libgll::to_device();

    AffineElement el;
    double Dm[3][3];
    full_tensor(Dm);
    std::mt19937 gen(5);
    std::uniform_real_distribution<double> U(-1, 1);
    std::vector<Real> theta(NGLLEM), kd(NDIM * NGLLEM), ko(3 * NGLLEM);
    for(int q = 0; q < NGLLEM; q ++) {
        theta[q] = U(gen);
        kd[q] = Dm[0][0]; kd[NGLLEM + q] = Dm[1][1]; kd[2*NGLLEM + q] = Dm[2][2];
        ko[q] = Dm[0][1]; ko[NGLLEM + q] = Dm[0][2]; ko[2*NGLLEM + q] = Dm[1][2];
    }
    auto h_theta = View<Real,1>(theta.data(), NGLLEM);
    auto h_conn = View<int,2>(el.conn.data(), 1, NGLLEM);
    auto h_jd = View<Real,2>(el.jacodet.data(), 1, NGLLEM);
    auto h_jm = View<Real,4>(el.jacomat.data(), 1, NDIM, NDIM, NGLLEM);
    auto h_kd = View<Real,3>(kd.data(), 1, NDIM, NGLLEM);
    auto h_ko = View<Real,3>(ko.data(), 1, 3, NGLLEM);

    std::vector<Real> f_host(NGLLEM, 0);
    kernels::compute_forces_heat(h_theta, h_conn, h_jd, h_jm, h_kd, h_ko, 0, 1,
                                 View<Real,1>(f_host.data(), NGLLEM), false);

    MemoryPool pool;
    auto d_theta = pool.addDevice<Real>("t/theta", NGLLEM);
    auto d_force = pool.addDevice<Real>("t/force", NGLLEM);
    auto d_conn = pool.addDevice<int>("t/conn", 1, NGLL3PAD);
    auto d_jd = pool.addDevice<Real>("t/jd", 1, NGLL3PAD);
    auto d_jm = pool.addDevice<Real>("t/jm", 1, NDIM, NDIM, NGLL3PAD);
    auto d_kd = pool.addDevice<Real>("t/kd", 1, NDIM, NGLL3PAD);
    auto d_ko = pool.addDevice<Real>("t/ko", 1, 3, NGLL3PAD);
    detail::fill(d_force, 0.0);
    detail::fill(d_conn, 0);
    detail::deep_copy(d_theta, h_theta);
    detail::deep_copy2D(d_conn, h_conn);
    detail::deep_copy2D(d_jd, h_jd);
    detail::deep_copy2D(d_jm, h_jm);
    detail::deep_copy2D(d_kd, h_kd);
    detail::deep_copy2D(d_ko, h_ko);
    kernels::compute_forces_heat(d_theta, d_conn, d_jd, d_jm, d_kd, d_ko, 0, 1, d_force, true);
    gpu::sync_compute_stream();
    std::vector<Real> f_gpu(NGLLEM, 0);
    detail::deep_copy(View<Real,1>(f_gpu.data(), NGLLEM), d_force);

    double fmax = 0;
    for(auto v : f_host) fmax = std::max(fmax, (double)std::abs(v));
    for(int q = 0; q < NGLLEM; q ++) EXPECT_NEAR(f_gpu[q], f_host[q], 1e-5 * fmax) << "GLL point " << q;
}

TEST(PdeSmoothDevice, SmoothingMatchesHost)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "heat is not on the Metal backend";
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    libgll::initialize();
    const auto map = shell_map(30.0, 0.9, 0.4);
    const std::array<double,3> sig = {1.2, 0.8, 1.5};

    // host
    auto run = [&](std::vector<Real> &out, std::vector<Real> &out_f) {
        int c = -1;
        auto mesh = make_box_mesh(8, 8, 8, 2, map, &c);
        const int ns = nspec_of(*mesh, SOLID), nf = nspec_of(*mesh, FLUID);
        Kernel k(ns), kf(nf);
        point_kernel(*mesh, SOLID, c, k.v);
        std::mt19937 gen(9);
        std::uniform_real_distribution<double> U(-1, 1);
        for(int i = 0; i < nf; i ++) for(int q = 0; q < NGLLEM; q ++) kf.v(i,q) = U(gen);
        ps::smooth_domain(*mesh, SOLID, quiet(sig, true), {k.v});
        ps::smooth_domain(*mesh, FLUID, quiet(sig, true), {kf.v});
        out.assign(k.data.begin(), k.data.end());
        out_f.assign(kf.data.begin(), kf.data.end());
    };
    std::vector<Real> h_s, h_f, d_s, d_f;
    run(h_s, h_f);
    {
        GpuModeGuard guard;
        gpu::initialize(true);
        libgll::to_device();
        run(d_s, d_f);
    }
    ASSERT_EQ(h_s.size(), d_s.size());
    auto cmp = [](const std::vector<Real> &a, const std::vector<Real> &b, const char *name) {
        double amax = 0, dmax = 0;
        for(size_t i = 0; i < a.size(); i ++) {
            amax = std::max(amax, (double)std::abs(a[i]));
            dmax = std::max(dmax, (double)std::abs(a[i] - b[i]));
        }
        std::printf("[ gpu vs cpu ] %s: max |diff| / max |cpu| = %.3e\n", name, dmax / amax);
        EXPECT_LT(dmax, 1e-4 * amax) << name;
    };
    cmp(h_s, d_s, "solid point kernel");
    cmp(h_f, d_f, "fluid random kernel");
}
#endif // WSEM_USE_GPU

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
