// The two-stage reference pressure of GravitySolver (Elasto_Gravity.pdf Eqs. 82-90)
// and its transpose (Eqs. 156-157), with a prescribed gravity on a box of unit
// elements, cut into slabs along x when run in parallel. The box has fluid bodies
// inside solid, one of them around a solid core, under a vacuum layer; variants open a
// fluid to the vacuum or drop the fluid or the vacuum.
#include "gtest/gtest.h"

#include "constants.hpp"
#include "database/database.hpp"
#include "kernels/gravity.hpp"
#include "mesh/Mesh.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "solver/gravity/GravitySolver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace WaveSem3D;
using namespace constants;

namespace {

constexpr int FLUID = static_cast<int>(MaterialType::FLUID);
constexpr int SOLID = static_cast<int>(MaterialType::SOLID);
constexpr int VACUUM = static_cast<int>(MaterialType::GRAVITY);

constexpr int NX = 9, NY = 5, NZ = 6;        // elements of the whole box
constexpr double ZTOP = 5.0;                 // bottom of the vacuum layer

using MatFn = std::function<int(int,int,int)>;
using Field = std::function<double(const double*)>;
using Vec3  = std::function<std::array<double,3>(const double*)>;

// two closed fluid systems; the first one holds a solid core
int closed_model(int ex, int ey, int ez)
{
    if(ez == NZ - 1) return VACUUM;
    const bool a = ex >= 1 && ex <= 4 && ey >= 1 && ey <= 3 && ez >= 1 && ez <= 3;
    const bool core = (ex == 2 || ex == 3) && ey == 2 && ez == 2;
    const bool b = (ex == 6 || ex == 7) && ey == 2 && (ez == 2 || ez == 3);
    return ((a && !core) || b) ? FLUID : SOLID;
}
// the same plus an ocean that shares no node with either
int ocean_model(int ex, int ey, int ez)
{
    if(ez == NZ - 2 && ey == 4 && ex >= 6) return FLUID;
    return closed_model(ex, ey, ez);
}
int solid_model(int, int, int ez) { return ez == NZ - 1 ? VACUUM : SOLID; }
int no_vacuum_model(int ex, int ey, int ez)
{
    return ez == NZ - 1 ? SOLID : closed_model(ex, ey, ez);
}
int fluid_model(int, int, int ez) { return ez == NZ - 1 ? VACUUM : FLUID; }

struct Box {
    std::unique_ptr<Mesh> mesh;
    std::vector<int> gid;          // global number of a node
    std::vector<double> mult;      // ranks that hold it
};

Box make_box(const MatFn &mat)
{
    const int N1 = NGLLX - 1, np = mpi::size(), me = mpi::rank();
    const int x0 = NX * me / np, x1 = NX * (me + 1) / np, nx = x1 - x0;
    const int nI = nx * N1 + 1, nJ = NY * N1 + 1, nK = NZ * N1 + 1, nIg = NX * N1 + 1;

    // batches: per material the elements on a slab face first, then the inner ones
    std::vector<MaterialBatch> layout(static_cast<int>(MaterialType::SIZE));
    std::vector<std::array<int,3>> order;
    for(int m = 0; m < (int)layout.size(); m ++) {
        layout[m] = MaterialBatch{(int)order.size(), 0, 0, 0, 0};
        for(int inner = 0; inner < 2; inner ++)
        for(int ez = 0; ez < NZ; ez ++) for(int ey = 0; ey < NY; ey ++)
        for(int ex = x0; ex < x1; ex ++) {
            const bool face = (me > 0 && ex == x0) || (me < np - 1 && ex == x1 - 1);
            if(mat(ex, ey, ez) != m || face == (inner == 1)) continue;
            order.push_back({ex, ey, ez});
            (inner ? layout[m].cnt_reg_inner : layout[m].cnt_reg_mpi) ++;
        }
    }

    Box b;
    b.mesh = std::make_unique<Mesh>();
    Mesh &mesh = *b.mesh;
    mesh.initialize((int)order.size(), layout);
    mesh.ndof = nI * nJ * nK;
    mesh.SCALE_LENGTH = 1;
    mesh.nelmnts_abs = 0;
    mesh.globcoord = mesh.add<Real>("globcoord", mesh.ndof, NDIM);

    b.gid.resize(mesh.ndof);
    b.mult.assign(mesh.ndof, 1.0);
    for(int n = 0; n < mesh.ndof; n ++) {
        b.gid[n] = (n / nI) * nIg + n % nI + x0 * N1;
    }
    mesh.num_nbrs = 0;
    mesh.nbr_ptr = {0};
    for(int side = 0; side < 2; side ++) {
        const int other = side == 0 ? me - 1 : me + 1;
        if(other < 0 || other >= np) continue;
        mesh.num_nbrs ++;
        mesh.nbr_ranks.push_back(other);
        for(int k = 0; k < nK * nJ; k ++) {
            const int n = k * nI + (side == 0 ? 0 : nI - 1);
            mesh.nbr_indices.push_back(n);
            b.mult[n] = 2.0;
        }
        mesh.nbr_ptr.push_back((int)mesh.nbr_indices.size());
    }

    for(int e = 0; e < (int)order.size(); e ++) {
        const auto [ex, ey, ez] = order[e];
        mesh.elem_mat_type[e] = mat(ex, ey, ez);
        mesh.is_abs[e] = 0;
        for(int iz = 0; iz < NGLLZ; iz ++) for(int iy = 0; iy < NGLLY; iy ++)
        for(int ix = 0; ix < NGLLX; ix ++) {
            mesh.conn(e, (iz * NGLLY + iy) * NGLLX + ix) =
                ((ez * N1 + iz) * nJ + ey * N1 + iy) * nI + (ex - x0) * N1 + ix;
        }
        const double s = 1.0 / (NCTRL - 1);
        for(int kz = 0; kz < NCTRL; kz ++) for(int ky = 0; ky < NCTRL; ky ++)
        for(int kx = 0; kx < NCTRL; kx ++) {
            const int ic = (kz * NCTRL + ky) * NCTRL + kx;
            mesh.skelcoord(e, ic, 0) = ex + kx * s;
            mesh.skelcoord(e, ic, 1) = ey + ky * s;
            mesh.skelcoord(e, ic, 2) = ez + kz * s;
        }
    }
    mesh.compute_jacobian();
    return b;
}

// a solver on a box with prescribed densities, the config it keeps a pointer to, and
// the host arrays the checks read
struct Model {
    Box box;
    MaterialDatabase db;
    SolverConfig cfg;
    GravitySolver grav;

    Model(const MatFn &mat, const Field &rho_f, const Field &rho_s) : box(make_box(mat))
    {
        const Mesh &m = *box.mesh;
        db.SCALE_RHO = 1;
        db.SCALE_MODULUS = 1;
        auto coord = [&](int e, int q, double *x) {
            for(int d = 0; d < 3; d ++) x[d] = m.globcoord(m.conn(e, q), d);
        };
        double x[3];
        if(m.has_material[FLUID]) {
            auto f = std::make_unique<MaterialFluid>();
            f->initialize(m.elem_counts[FLUID], false, 0);
            for(int i = 0; i < m.elem_counts[FLUID]; i ++) for(int q = 0; q < NGLLEM; q ++) {
                coord(m.elem_offset[FLUID] + i, q, x);
                f->xrho(i, q) = rho_f(x);
            }
            db.add_material(std::move(f));
        }
        if(m.has_material[SOLID]) {
            auto s = std::make_unique<MaterialSolid>();
            s->initialize(m.elem_counts[SOLID], false, false, false, 0);
            for(int i = 0; i < m.elem_counts[SOLID]; i ++) for(int q = 0; q < NGLLEM; q ++) {
                coord(m.elem_offset[SOLID] + i, q, x);
                s->xrho(i, q) = rho_s(x);
            }
            db.add_material(std::move(s));
        }
        if(m.has_material[VACUUM]) {
            auto v = std::make_unique<MaterialGravity>();
            v->initialize(m.elem_counts[VACUUM]);
            db.add_material(std::move(v));
        }
        cfg.GRAVITY_ENABLED = true;
        cfg.GRAVITY_TOL = 1.0e-7;
        cfg.GRAVITY_MAXITER = 2000;
        grav.build(&m, &db, cfg);
        grav.initialize();
    }

    const Mesh &mesh() const { return *box.mesh; }
    int ndof() const { return box.mesh->ndof; }
    void x(int n, double *c) const
    {
        for(int d = 0; d < 3; d ++) c[d] = box.mesh->globcoord(n, d);
    }
    void set_gravity(const Vec3 &g)
    {
        double c[3];
        for(int n = 0; n < ndof(); n ++) {
            x(n, c);
            const auto v = g(c);
            for(int d = 0; d < 3; d ++) grav.h_g_node(n, d) = v[d];
        }
        if(gpu::GPU_MODE) detail::deep_copy(grav.g_node, grav.h_g_node);
    }
    std::vector<Real> pressure()
    {
        EXPECT_TRUE(grav.solve_pressure());
        grav.sync_reference_host();
        return std::vector<Real>(grav.h_p0.data_handle(), grav.h_p0.data_handle() + ndof());
    }
    // sum over the distinct nodes
    double dot(const std::vector<Real> &a, const std::vector<Real> &b) const
    {
        double s = 0;
        for(int n = 0; n < ndof(); n ++) s += (double)a[n] * b[n] / box.mult[n];
        mpi::sum_all(&s, &s, 1);
        return s;
    }
    // int over the elements of one material of (rho g - grad p) . grad v, and the size
    // of the terms that should cancel in it
    std::array<double,2> balance(int mat, const std::vector<Real> &p, const std::vector<Real> &v)
    {
        double s[2] = {0, 0};
        const Mesh &m = mesh();
        std::vector<Real> gp(NDIM * NGLLEM), gv(NDIM * NGLLEM);
        const View<const Real,2> rho = host_rho();
        for(int e = 0; e < m.nelmnts; e ++) {
            if(m.elem_mat_type[e] != mat) continue;
            gradient(e, p, gp);
            gradient(e, v, gv);
            for(int q = 0; q < NGLLEM; q ++) {
                const double w = (double)m.jacodet(e, q) * libgll::wgll_elem[q];
                for(int i = 0; i < NDIM; i ++) {
                    const double b = rho(e, q) * grav.h_g_node(m.conn(e, q), i);
                    s[0] += w * (b - gp[i * NGLLEM + q]) * gv[i * NGLLEM + q];
                    s[1] += w * std::abs(b * gv[i * NGLLEM + q]);
                }
            }
        }
        mpi::sum_all(s, s, 2);
        return {s[0], s[1]};
    }
    void gradient(int e, const std::vector<Real> &u, std::vector<Real> &g) const
    {
        const Mesh &m = mesh();
        kernels::compute_scalar_gradient(
            View<const Real,1>(u.data(), ndof()), View<const int,2>(&m.conn(e,0), 1, NGLLEM),
            View<const Real,4>(&m.jacomat(e,0,0,0), 1, NDIM, NDIM, NGLLEM),
            View<const uint8_t,1>(m.is_inf_elem.data() + e, 1),
            View<Real,3>(g.data(), 1, NDIM, NGLLEM), 0, 1, false);
    }
    // the density the solver uses, in host memory
    View<const Real,2> host_rho()
    {
        rho_.resize((size_t)mesh().nelmnts * NGLLEM);
        db.assemble_global_property("rho", mesh(), rho_.data());
        return View<const Real,2>(rho_.data(), mesh().nelmnts, NGLLEM);
    }

    // fluid system of a node from its position: 0 and 1 the closed systems, 2 the
    // ocean, -1 none. Valid for closed_model and ocean_model.
    int system(int n, bool ocean) const
    {
        double c[3];
        x(n, c);
        auto in = [&](double a0, double a1, double b0, double b1, double c0, double c1) {
            const double t = 1e-5;
            return c[0] > a0 - t && c[0] < a1 + t && c[1] > b0 - t && c[1] < b1 + t
                && c[2] > c0 - t && c[2] < c1 + t;
        };
        const double t = 1e-5;
        const bool core = c[0] > 2 + t && c[0] < 4 - t && c[1] > 2 + t && c[1] < 3 - t
                       && c[2] > 2 + t && c[2] < 3 - t;
        if(in(1, 5, 1, 4, 1, 4) && !core) return 0;
        if(in(6, 8, 2, 3, 2, 4)) return 1;
        if(ocean && in(6, 9, 4, 5, 4, 5)) return 2;
        return -1;
    }

private:
    std::vector<Real> rho_;
};

// a repeatable value in [-1, 1) for a global node
double noise(int gid, int seed)
{
    unsigned h = (unsigned)gid * 2654435761u + (unsigned)seed * 40503u + 12345u;
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
    return h / 2147483648.0 - 1.0;
}

// a cubic U that vanishes on the free surface z = ZTOP, and its gradient
double U(const double *x)
{
    return (x[2] - ZTOP) * (-1.0 + 0.10 * x[0] - 0.05 * x[1] + 0.02 * x[0] * x[2]);
}
std::array<double,3> gradU(const double *x)
{
    const double a = x[2] - ZTOP;
    return {a * (0.10 + 0.02 * x[2]), a * -0.05,
            -1.0 + 0.10 * x[0] - 0.05 * x[1] + 0.02 * x[0] * x[2] + a * 0.02 * x[0]};
}
// not the gradient of anything
std::array<double,3> twisted(const double *x)
{
    return {std::sin(0.7 * x[1]) + 0.2 * x[2], 0.5 * std::cos(0.5 * x[0] * x[2]),
            -1.0 + 0.3 * std::sin(x[0] + x[1])};
}
double heavy(const double *x) { return 3.0 + std::sin(0.6 * x[0]) * std::cos(0.8 * x[1]) + 0.2 * x[2]; }
double two(const double *) { return 2.0; }

// uniform density: the whole body is hydrostatic and p0 = rho U exactly
void check_uniform(const char *name, const MatFn &mat)
{
    Model m(mat, two, two);
    m.set_gravity(gradU);
    const auto p = m.pressure();
    double err = 0, pmax = 0, c[3];
    for(int n = 0; n < m.ndof(); n ++) {
        m.x(n, c);
        const double ref = c[2] > ZTOP ? 0.0 : 2.0 * U(c);
        err = std::max(err, std::abs(p[n] - ref));
        pmax = std::max(pmax, std::abs(ref));
    }
    mpi::max_all(&err, &err, 1);
    mpi::max_all(&pmax, &pmax, 1);
    if(mpi::rank() == 0) std::printf("[ uniform ] %s: max|p0 - rho U| / max = %.2e\n", name, err / pmax);
    EXPECT_LT(err, 2e-5 * pmax) << name;
}

// a laterally varying solid around fluids of one density: grad p0 = rho_F g in the
// fluid whatever the solid is, one offset per system, and the solid's equations (88)
// with the flux condition (90)
void check_stages(const std::string &name, const MatFn &mat, bool ocean)
{
    Model m(mat, two, heavy);
    m.set_gravity(gradU);
    const auto p = m.pressure();

    const int nsys = ocean ? 3 : 2;
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {1e30, 1e30, 1e30}, c[3], pmax = 0;   // hi: -max
    for(int n = 0; n < m.ndof(); n ++) {
        pmax = std::max(pmax, (double)std::abs(p[n]));
        const int k = m.system(n, ocean);
        if(k < 0) continue;
        m.x(n, c);
        const double off = p[n] - 2.0 * U(c);
        lo[k] = std::min(lo[k], off);
        hi[k] = std::min(hi[k], -off);
    }
    for(int k = 0; k < 3; k ++) { lo[k] = -lo[k]; hi[k] = -hi[k]; }
    mpi::max_all(lo, lo, 3);
    mpi::max_all(hi, hi, 3);
    mpi::max_all(&pmax, &pmax, 1);
    for(int k = 0; k < nsys; k ++) {
        if(mpi::rank() == 0) std::printf("[ offset ] %s system %d: C = %.5f, spread / max p0 = %.2e\n",
                                         name.c_str(), k, hi[k], (hi[k] + lo[k]) / pmax);
        EXPECT_LT(hi[k] + lo[k], 2e-5 * pmax) << name << " system " << k;
    }
    // the solid moves the closed systems, each by its own amount, and not the ocean
    EXPECT_GT(std::abs(hi[0]), 1e-2 * pmax);
    EXPECT_GT(std::abs(hi[0] - hi[1]), 1e-3 * pmax);
    if(ocean) { EXPECT_LT(std::abs(hi[2]), 2e-5 * pmax); }

    // admissible test functions: zero on the free surface (and on the ocean's
    // contacts), one value on the contacts of each closed system
    for(int seed = 1; seed <= 3; seed ++) {
        std::vector<Real> v(m.ndof()), w(m.ndof());
        const double val[3] = {0.8, -0.6, 0.0};
        for(int n = 0; n < m.ndof(); n ++) {
            m.x(n, c);
            const int k = m.system(n, ocean);
            w[n] = c[2] > ZTOP - 1e-5 ? 0.0 : noise(m.box.gid[n], seed);
            v[n] = k >= 0 ? val[k] : (double)w[n];
        }
        const auto r = m.balance(SOLID, p, v), r2 = m.balance(SOLID, p, w);
        if(mpi::rank() == 0) std::printf("[ weak ] %s: residual / terms = %.2e, tie ignored %.2e\n",
                                         name.c_str(), r[0] / r[1], r2[0] / r2[1]);
        EXPECT_LT(std::abs(r[0]), 1e-5 * r[1]) << name;
    }
}

// <L, p0(rho, g2)> = <dJ/dg, g2> for any g2, and <L, p0(rho, g)> = int rho K_rho / rho
void check_transpose(const char *name, const MatFn &mat)
{
    auto rho_f = [](const double *x) { return 2.0 + 0.3 * std::sin(x[0] * x[1]); };
    Model m(mat, rho_f, heavy);
    std::vector<Real> L(m.ndof()), lg(m.ndof() * NDIM, 0), kl((size_t)m.mesh().nelmnts * NGLLEM, 0);
    for(int n = 0; n < m.ndof(); n ++) L[n] = noise(m.box.gid[n], 17) + 0.3;

    m.set_gravity(gradU);
    const double j2 = m.dot(L, m.pressure());
    m.set_gravity(twisted);
    const double j1 = m.dot(L, m.pressure());
    EXPECT_TRUE(m.grav.pressure_adjoint(View<const Real,1>(L.data(), m.ndof()),
                                        View<Real,2>(lg.data(), m.ndof(), NDIM),
                                        View<Real,2>(kl.data(), m.mesh().nelmnts, NGLLEM)));
    double s[4] = {0, 0, 0, 0}, c[3];
    for(int n = 0; n < m.ndof(); n ++) {
        m.x(n, c);
        const auto g1 = twisted(c), g2 = gradU(c);
        for(int d = 0; d < 3; d ++) {
            s[0] += lg[n * NDIM + d] * g1[d];     // partial sums: every copy counts
            s[1] += lg[n * NDIM + d] * g2[d];
            s[3] += std::abs(lg[n * NDIM + d] * g1[d]);
        }
    }
    for(int e = 0; e < m.mesh().nelmnts; e ++) for(int q = 0; q < NGLLEM; q ++) {
        s[2] += (double)m.mesh().jacodet(e, q) * libgll::wgll_elem[q] * kl[(size_t)e * NGLLEM + q];
    }
    mpi::sum_all(s, s, 4);
    if(mpi::rank() == 0) {
        std::printf("[ transpose ] %s: <L,p0> = %.7e, <L_g,g> = %.7e, int K_rho = %.7e; "
                    "other g %.7e vs %.7e\n", name, j1, s[0], s[2], j2, s[1]);
    }
    const double tol = 2e-6 * s[3] + 2e-5 * std::abs(j1);
    EXPECT_NEAR(s[0], j1, tol) << name;
    EXPECT_NEAR(s[2], j1, tol) << name;
    EXPECT_NEAR(s[1], j2, 2e-6 * s[3] + 2e-5 * std::abs(j2)) << name;
}

void check_all()
{
    check_uniform("closed", closed_model);
    check_uniform("ocean", ocean_model);
    check_uniform("solid", solid_model);
    check_uniform("fluid", fluid_model);
    check_stages("closed", closed_model, false);
    check_stages("ocean", ocean_model, true);
    check_transpose("closed", closed_model);
    check_transpose("ocean", ocean_model);
    check_transpose("solid", solid_model);
    check_transpose("fluid", fluid_model);
    check_transpose("no vacuum", no_vacuum_model);
}

struct GpuModeGuard {
    bool saved;
    GpuModeGuard() : saved(gpu::GPU_MODE) {}
    ~GpuModeGuard() { gpu::GPU_MODE = saved; }
};

} // namespace

TEST(GravityPressure, TwoStages)
{
    libgll::initialize();
    check_all();
}

// without a vacuum p0 has no zero: uniform density gives rho U up to one constant
TEST(GravityPressure, NoVacuum)
{
    libgll::initialize();
    Model m(no_vacuum_model, two, two);
    m.set_gravity(gradU);
    const auto p = m.pressure();
    double lo = -1e30, hi = -1e30, c[3], pmax = 0;
    for(int n = 0; n < m.ndof(); n ++) {
        m.x(n, c);
        const double d = p[n] - 2.0 * U(c);
        lo = std::max(lo, -d);
        hi = std::max(hi, d);
        pmax = std::max(pmax, (double)std::abs(p[n]));
    }
    mpi::max_all(&lo, &lo, 1);
    mpi::max_all(&hi, &hi, 1);
    mpi::max_all(&pmax, &pmax, 1);
    if(mpi::rank() == 0) std::printf("[ no vacuum ] spread of p0 - rho U / max = %.2e\n", (hi + lo) / pmax);
    EXPECT_LT(hi + lo, 5e-5 * pmax);
}

TEST(GravityPressure, ComponentLabels)
{
    libgll::initialize();
    const Box b = make_box(closed_model);
    std::vector<uint8_t> use(static_cast<size_t>(MaterialType::SIZE), 0);
    std::vector<int> label;
    use[FLUID] = 1;
    EXPECT_EQ(label_components(*b.mesh, use, label), 2);
    use[FLUID] = 0; use[SOLID] = 1;
    EXPECT_EQ(label_components(*b.mesh, use, label), 2);   // outer solid and core
    use[FLUID] = 1;
    EXPECT_EQ(label_components(*b.mesh, use, label), 1);
    use.assign(use.size(), 0);
    EXPECT_EQ(label_components(*b.mesh, use, label), 0);
    EXPECT_EQ(*std::max_element(label.begin(), label.end()), -1);
}

#ifdef WSEM_USE_GPU
TEST(GravityPressureDevice, TwoStages)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "gravity is not on the Metal backend";
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    GpuModeGuard guard;
    gpu::initialize(true);
    libgll::initialize();
    libgll::to_device();
    check_all();
}
#endif

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
