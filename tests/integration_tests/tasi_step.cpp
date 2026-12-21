// Integration test for the whole TASISolver step, forward and adjoint, on a small mesh.
//
// ReproducesThePositionForm: the solver marches the Newmark corrections and takes the
// accelerations straight from the solve. The same scheme written for the new
// displacement, potential and temperature (the form the code had before) is coded here
// as the reference, and a step from a random state must give the same state. Its mass
// matrices are built here from the mesh, not taken from the solver.
//
// AdjointIsTheTransposeOfTheForward: for random loads and random measurement weights g,
//     sum_n g^n . s^n   =   sum_n F^n . P^n ,
// s the forward solver's U, Theta and pressure for the loads F, P the adjoint solver's
// fields for the adjoint sources g, which go through the files an adjoint run reads.
//
// The solver reads its mesh and database from the working directory, so ctest prepares
// one directory per case first (see tests/CMakeLists.txt):
//     integration_tasi_step --setup <fluid|solid> <free|fixed> <directory>
//     xmesh3D ; xgen_database
//     integration_tasi_step [gtest options]
// with a column of 2x2x4 elements: solid below, water above (or solid throughout), and
// either no prescribed dof (apart from the free surface of the water) or a fixed bottom
// and Dirichlet sides.

#include "solver/TASI/TASI.hpp"
#include "solver/utils/config.hpp"
#include "database/database.hpp"
#include "mesh/Mesh.hpp"
#include "mesh/SeisOBS.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "kernels/spmat_blas.hpp"
#include "kernels/utils.hpp"

#include <fmt/base.h>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace WaveSem3D;
using constants::NDIM;
using constants::NGLLEM;
using constants::NGLLSF;

namespace {

constexpr int NSTEP = 12;
constexpr double DT = 0.02;

// ---------------------------------------------------------------------------
// the case's input files

void write_file(const std::string &name, const std::string &text)
{
    std::filesystem::create_directories(std::filesystem::path(name).parent_path());
    std::ofstream(name) << text;
}

void setup_case(bool fluid, bool fixed)
{
    const int nx = 2, nz = 4;
    auto node = [&](int i, int j, int k) { return (k * (nx + 1) + j) * (nx + 1) + i; };
    auto elem = [&](int i, int j, int k) { return (k * nx + j) * nx + i; };

    std::string mesh = fmt::format("{} {}\n", nx * nx * nz, (nx + 1) * (nx + 1) * (nz + 1));
    for(int k = 0; k <= nz; ++k)
    for(int j = 0; j <= nx; ++j)
    for(int i = 0; i <= nx; ++i) {
        // the seafloor is uneven, so that its normal has all three components
        const double bump = (k == nz / 2) ? 0.1 * i - 0.07 * j : 0.;
        mesh += fmt::format("{} {} {}\n", double(i), double(j), double(k) + bump);
    }
    std::string mat = fluid ? "2\n0\n1\n" : "1\n1\n";
    std::string bottom, side_el, side_ac, top;
    int nb = 0, ns = 0, nt = 0;
    for(int k = 0; k < nz; ++k)
    for(int j = 0; j < nx; ++j)
    for(int i = 0; i < nx; ++i) {
        mesh += fmt::format("{} {} {} {} {} {} {} {}\n",
                            node(i,j,k), node(i+1,j,k), node(i+1,j+1,k), node(i,j+1,k),
                            node(i,j,k+1), node(i+1,j,k+1), node(i+1,j+1,k+1), node(i,j+1,k+1));
        mat += fmt::format("{} {}\n", (fluid && k < nz / 2) ? 1 : 0, elem(i,j,k));
        if(k == 0) { bottom += fmt::format("{} 4\n", elem(i,j,k)); nb ++; }
        // not the layers at the bottom and the top, whose faces would share nodes with
        // the fixed and the free surface
        if(i == 0 && (k == 1 || k == 2)) { side_el += fmt::format("{} 0\n", elem(i,j,k)); ns ++; }
        if(k == nz - 1) { top += fmt::format("{} 5\n", elem(i,j,k)); nt ++; }
    }
    write_file("MESH/external_mesh.dat", mesh);
    write_file("MESH/external_material.dat", mat);
    std::string groups = "external_free_surface.dat\n";
    write_file("MESH/external_free_surface.dat", fmt::format("{}\n", nt) + top);
    if(fixed) {
        groups += "external_fixed_surface.dat\nexternal_dirichlet_side_surface.dat\n";
        write_file("MESH/external_fixed_surface.dat", fmt::format("{}\n", nb) + bottom);
        write_file("MESH/external_dirichlet_side_surface.dat", fmt::format("{}\n", ns) + side_el);
    }
    write_file("MESH/external_boundary_groups.dat", groups);

    write_file("DATA/mesh.yaml", "external: true\ngrid:\n  scaling_length: 1.0\n");

    const std::string solid = "      fileorstr: \"1 0 2.0 3.0 1.5\"\n      type: \"str\"\n"
                              "      heat: \"3 0 1.0 1.0 3.0e-3\"\n      heat_type: \"str\"\n";
    const std::string water = "      fileorstr: \"0 0 1.0 2.0\"\n      type: \"str\"\n"
                              "      heat: \"3 0 1.5 0.7 4.0e-3\"\n      heat_type: \"str\"\n";
    write_file("DATA/config.yaml",
        "materials:\n  domain:\n" +
        (fluid ? "    - tag: 0\n" + water + "    - tag: 1\n" + solid : "    - tag: 0\n" + solid) +
        "  heat:\n    T0: 300.\n"
        "  pml: {f0: 2, order: 2, k0: 1.0, k1: 0.0}\n"
        "  sponge: {f0: 0.4, order: 2}\n"
        "heat:\n  materials: " + (fluid ? "[\"solid\", \"fluid\"]" : "[\"solid\"]") + "\n"
        "cube2sph: {enabled: false, central_lat: 0.0, central_lon: 0.0, radius: 6371.0,\n"
        "           rot_angle: 0.0, ellipsoidal_mesh: false}\n"
        "scaling: {density: 1., modulus: 1., force: 1.0, cv: 1., temperature: 1., k: 1.,\n"
        "          G: 6.67430e-11}\n"
        "source: {format: \"ascii\", filename: \"source.in\", use_external_stf: false,\n"
        "         stf_file: \"stf.h5\", nt_chunk: 0}\n"
        "receivers: {format: \"ascii\", filename: \"receivers.in\"}\n"
        "simulation:\n" + fmt::format("  dt: {}\n  nstep: {}\n", DT, NSTEP) +
        "  time_scheme: \"NewmarkImplicit\"\n"
        "  stability_check_interval: 50\n"
        "  print_source_time_func: false\n"
        "  boundary_conditions: {nt_dump: 5, disabled_bcs: []}\n"
        "adjoint:\n"
        "  save_state: {type: \"none\", points_per_period: 8, kernel_f0: 5.0, nt_dump: 10}\n"
        "  adj_sources: {filename: \"adj_sources.h5\"}\n"
        "seismograms:\n  format: \"h5\"\n  nt_chunk: 0\n"
        "  fields: {displacement: true, velocity: false, acceleration: false, strain: false,\n"
        "           pressure: true}\n"
        "snapshots: {enabled: false, save_type: \"h5\", interval: 50, high_resolution: false,\n"
        "            fields: [\"displ_z\"]}\n"
        "green_db: {enabled: false, type: \"strain\"}\n"
        "node_local_io: {enabled: false, path: \"/tmp\"}\n");

    // one source of every type: 1 force, 2 moment, 3 heat (solid and water), 0 pressure
    std::string src = fluid ? "5\n" : "3\n";
    src += "1.3 0.8 0.7\n5.0\n0.0\n1.0\n1\n0.3 -0.8 0.5\n1\n";
    src += "0.6 1.4 1.2\n5.0\n0.0\n1.0\n2\n1.0 0.5 -0.2 0.3 0.1 0.4\n1\n";
    src += "1.2 1.3 1.5\n5.0\n0.0\n1.0\n3\n1.0\n1\n";
    if(fluid) {
        src += "0.7 0.6 2.8\n5.0\n0.0\n1.0\n3\n1.0\n1\n";
        src += "1.4 1.2 2.6\n5.0\n0.0\n1.0\n0\n1.0\n1\n";
    }
    write_file("DATA/source.in", src);
    write_file("DATA/receivers.in", "3\nAA S1 0.7 1.6 1.3\nAA S2 1.5 0.4 0.6\nAA W1 0.8 1.1 2.7\n");
    std::filesystem::create_directories("OUTPUT_FILES");
    std::filesystem::create_directories("BC_FIELD");
}

// ---------------------------------------------------------------------------

// the case in the working directory, as a driver reads it
struct Case {
    Mesh mesh;
    MaterialDatabase matdb;
    SolverConfig param;
    SeisOBS obs;

    Case() {
        libgll::initialize();
        mesh.read(); mesh.to_device();
        matdb.read(); matdb.to_device();
        param.read();
        obs.read();
        obs.locate(mesh, true);
    }

    std::unique_ptr<TASISolver> solver(char simu) {
        auto s = std::make_unique<TASISolver>();
        s->build(&mesh, &matdb, param);
        s->setup_sources_receivers(obs);
        s->SIMU_TYPE = simu;
        if constexpr (std::is_same_v<Real,double>) s->gmres_rtol = 1e-13;
        s->initialize();
        return s;
    }

    // the prescribed u, v, a of the Dirichlet surface at every step, one value per
    // component over the surface (its faces share nodes), times `amp`
    void write_dirichlet(double amp) const {
        const auto it = mesh.boundary_surfaces.find("dirichlet_side");
        if(it == mesh.boundary_surfaces.end()) return;
        const auto &ptr = it->second.face_ptr;
        const int nfl = ptr[1] - ptr[0], nso = ptr[2] - ptr[1];
        auto write = [&](const char *phys, int nfaces, int ncomp, int seed) {
            if(nfaces == 0) return;
            std::mt19937 gen(seed);
            std::uniform_real_distribution<double> d(-1, 1);
            std::ofstream f(std::string("BC_FIELD/dirichlet_side_") + phys + ".bin.rank.00000",
                            std::ios::binary);
            for(int it = 0; it < NSTEP; ++it)
            for(int field = 0; field < 3; ++field) {
                Real v[3];
                for(Real &x : v) x = Real(amp * d(gen));
                for(int i = 0; i < nfaces * NGLLSF; ++i) {
                    f.write(reinterpret_cast<const char*>(v), ncomp * sizeof(Real));
                }
            }
        };
        write("el", nso, 3, 11);
        write("ac", nfl, 1, 12);
        write("heat", nfl + nso, 1, 13);
    }
};

std::vector<Real> to_host(View<const Real,1> v)
{
    std::vector<Real> h(v.size());
    detail::deep_copy(View<Real,1>(h.data(), h.size()), v);
    gpu::sync_compute_stream();
    return h;
}

template<std::size_t rank>
View<Real,1> flat(const View<Real,rank> &v) { return View<Real,1>(v.data_handle(), v.size()); }

void fill_random(View<Real,1> v, int seed, double amp = 1)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> d(-amp, amp);
    std::vector<Real> h(v.size());
    for(Real &x : h) x = Real(d(gen));
    detail::deep_copy(v, View<const Real,1>(h.data(), h.size()));
    gpu::sync_compute_stream();
}

double dot(const std::vector<Real> &a, const std::vector<Real> &b)
{
    double s = 0;
    for(size_t i = 0; i < a.size(); ++i) s += double(a[i]) * double(b[i]);
    return s;
}

// a lumped (diagonal) matrix, sum over the elements of coef w J, ncomp equal components
struct Diagonal : SpMatOpBase {
    View<Real,1> m;
    Diagonal(const Mesh &mesh, View<const int,2> conn, int offset, int nspec, int64_t ndof,
             int ncomp, const std::function<double(int,int)> &coef) {
        nrows = ncols = ndof * ncomp;
        std::vector<Real> h(ncols, Real(0));
        for(int is = 0; is < nspec; ++is)
        for(int q = 0; q < NGLLEM; ++q)
        for(int c = 0; c < ncomp; ++c) {
            h[(size_t)conn(is, q) * ncomp + c] +=
                Real(coef(is, q) * libgll::wgll_elem[q] * mesh.jacodet(is + offset, q));
        }
        m = pool_.addDevice<Real>("diagonal", ncols);
        detail::deep_copy(m, View<const Real,1>(h.data(), h.size()));
    }
    void Adotx(View<const Real,1> x, View<Real,1> y) const override {
        detail::deep_copy(y, x);
        kernels::apply_massinv(y, m, gpu::GPU_MODE);
    }
};

// ---------------------------------------------------------------------------
// the reference: the step for the new displacement, potential and temperature

struct PositionForm {
    TASISolver &s;
    Real a0, a2, a3, b0;
    std::unique_ptr<Diagonal> Ms, Mf, Ch;
    std::unique_ptr<SpMatOpTASI> rhsop;     // [Ms Q -Cs; -Q^T Mf Bf; b0 Hs b0 D b0 C^]
    MemoryPool pool;
    View<Real,1> x, y, rhs, sol, hist, zdot;

    PositionForm(const Case &c, TASISolver &solver) : s(solver) {
        const double dt = s.dt_;
        a0 = Real(4 / (dt * dt)); a2 = Real(4 / dt); a3 = 1; b0 = Real(2 / dt);
        const Mesh &mesh = c.mesh;
        const auto *solid = dynamic_cast<const MaterialSolid*>(c.matdb.get(MaterialType::SOLID));
        const auto *fluid = !s.acsol ? nullptr :
            dynamic_cast<const MaterialFluid*>(c.matdb.get(MaterialType::FLUID));
        const auto *heat = c.matdb.heat();
        const auto &bs = mesh.material_batches[(int)MaterialType::SOLID];
        const auto &bf = mesh.material_batches[(int)MaterialType::FLUID];
        const int ns = bs.cnt_reg_mpi + bs.cnt_reg_inner;
        const int nf = fluid ? bf.cnt_reg_mpi + bf.cnt_reg_inner : 0;

        Ms = std::make_unique<Diagonal>(mesh, s.elsol->h_conn, bs.start_index, ns, s.elsol->ndof,
                                        NDIM, [&](int i, int q) { return solid->xrho(i, q); });
        if(fluid) {
            Mf = std::make_unique<Diagonal>(mesh, s.acsol->h_conn, bf.start_index, nf, s.acsol->ndof,
                                            1, [&](int i, int q) { return 1. / fluid->xkappa(i, q); });
        }
        Ch = std::make_unique<Diagonal>(mesh, mesh.conn, 0, mesh.nelmnts, s.htsol->ndof, 1,
            [&](int i, int q) {
                double h = heat->Cvxrho(i, q);
                const int jf = i - bf.start_index;
                if(fluid && jf >= 0 && jf < nf) {
                    const double al = heat->xalpha_T(i, q);
                    h += 9 * al * al * fluid->xkappa(jf, q) * heat->T0;
                }
                return b0 * h;
            });

        TASICouplingData d;
        d.mesh = &mesh;
        d.alpha_T = heat->d_xalpha_T;
        d.kappa_solid = solid->d_xkappa;
        d.solid_count = ns;
        d.solid_offset = bs.start_index;
        d.conn_el = s.elsol->conn;
        d.conn_theta = s.htsol->conn;
        if(fluid) {
            d.fluid_count = nf;
            d.fluid_offset = bf.start_index;
            d.conn_ac = s.acsol->conn;
        }
        rhsop = std::make_unique<SpMatOpTASI>(Ms.get(), Mf.get(), Ch.get(), d, Real(1), b0,
                                              heat->T0);
        const int64_t n = rhsop->ncols;
        x    = pool.addDevice<Real>("ref/x", n);
        y    = pool.addDevice<Real>("ref/y", n);
        rhs  = pool.addDevice<Real>("ref/rhs", n);
        sol  = pool.addDevice<Real>("ref/sol", n);
        hist = pool.addDevice<Real>("ref/hist", n);
        zdot = pool.addDevice<Real>("ref/zdot", s.htsol->ndof);
        detail::fill(zdot, 0.0);
    }

    View<Real,1> part(View<Real,1> v, int b) const {
        const int64_t off[3] = {0, rhsop->offset_x(), rhsop->offset_t()};
        const int64_t len[3] = {rhsop->size_u(), rhsop->size_x(), rhsop->size_t()};
        return View<Real,1>(v.data_handle() + off[b], len[b]);
    }

    // add row b of rhsop * x to rhs
    void add_row(int b) {
        rhsop->Adotx(x, y);
        kernels::spmat_axpy(1.0, part(y, b), part(rhs, b), gpu::GPU_MODE);
    }

    // state = u, v, a, chi, dchi, ddchi, theta at t_n, replaced by the state at t_{n+1}.
    // The boundary conditions hold the data of t_{n+1}: call it after the solver's step.
    void step(std::vector<View<Real,1>> &st, Real t) {
        const bool gpu = gpu::GPU_MODE, fluid = s.acsol != nullptr;
        const int64_t nu = rhsop->size_u();
        using kernels::spmat_axpy;

        // hist = a0 u + a2 u. + a3 u.., minus which a0 u^{n+1} is the new acceleration
        for(int b = 0; b < (fluid ? 2 : 1); ++b) {
            kernels::spmat_copy_scaled(a0, st[3 * b], part(hist, b), gpu);
            spmat_axpy(a2, st[3 * b + 1], part(hist, b), gpu);
            spmat_axpy(a3, st[3 * b + 2], part(hist, b), gpu);
        }

        detail::fill(rhs, 0.0);
        s.elsol->add_external_loads(t, View<Real,2>(rhs.data_handle(), nu / NDIM, NDIM));
        if(fluid) s.acsol->add_external_loads(t, part(rhs, 1));
        s.htsol->add_external_loads(t, part(rhs, 2));

        // Ms Hu + Q Hx ; Mf Hx ; b0 (C^ Theta + D (Hx + A_chi) + Hs U) + Z.
        detail::fill(x, 0.0);
        detail::deep_copy(part(x, 0), part(hist, 0));
        if(fluid) detail::deep_copy(part(x, 1), part(hist, 1));
        add_row(0);
        detail::fill(part(x, 0), 0.0);
        if(fluid) add_row(1);
        detail::deep_copy(part(x, 0), st[0]);
        if(fluid) spmat_axpy(1.0, st[5], part(x, 1), gpu);
        detail::deep_copy(part(x, 2), st[6]);
        add_row(2);
        spmat_axpy(1.0, zdot, part(rhs, 2), gpu);

        constrain(rhs);
        detail::deep_copy(part(sol, 0), st[0]);
        if(fluid) detail::deep_copy(part(sol, 1), st[3]);
        detail::deep_copy(part(sol, 2), st[6]);
        BlockJacobiPrec prec(s.spmat()->diagonal_blocks(), Real(1e-4), 300);
        gmres_preconditioned(*s.spmat(), prec, rhs, sol, s.gmres_rtol, 500, 40, false);
        constrain(sol);

        // u.. = a0 u - hist, u. += dt/2 (u.._n + u.._{n+1})
        for(int b = 0; b < (fluid ? 2 : 1); ++b) {
            spmat_axpy(1 / double(b0), st[3 * b + 2], st[3 * b + 1], gpu);
            kernels::spmat_copy_scaled(a0, part(sol, b), st[3 * b + 2], gpu);
            spmat_axpy(-1.0, part(hist, b), st[3 * b + 2], gpu);
            spmat_axpy(1 / double(b0), st[3 * b + 2], st[3 * b + 1], gpu);
            detail::deep_copy(st[3 * b], part(sol, b));
        }
        detail::deep_copy(st[6], part(sol, 2));
        for(int o = 0; o < 3; ++o) {
            apply(*s.elsol->bc_ptr, st[o], NDIM, s.elsol->conn, o);
            if(fluid) apply(*s.acsol->bc_ptr, st[3 + o], 1, s.acsol->conn, o);
        }
        if(s.htsol->bc()) apply(*s.htsol->bc(), st[6], 1, s.htsol->conn, 0);

        // Z. = F - K Theta, with K Theta = (b0 C^ + K) Theta - b0 C^ Theta
        detail::fill(zdot, 0.0);
        s.htsol->add_external_loads(t, zdot);
        detail::fill(x, 0.0);
        detail::deep_copy(part(x, 2), st[6]);
        s.spmat()->Adotx(x, y);
        spmat_axpy(-1.0, part(y, 2), zdot, gpu);
        Ch->Adotx(st[6], part(y, 2));
        spmat_axpy(1.0, part(y, 2), zdot, gpu);
    }

    static void apply(BCManager &bc, View<Real,1> v, int ncomp, View<const int,2> conn, int order) {
        View<Real,2> v2(v.data_handle(), v.size() / ncomp, ncomp);
        bc.apply_fixed(v2, conn);
        bc.apply_dirichlet(v2, conn, order);
    }
    void constrain(View<Real,1> v) {
        apply(*s.elsol->bc_ptr, part(v, 0), NDIM, s.elsol->conn, 0);
        if(s.acsol) apply(*s.acsol->bc_ptr, part(v, 1), 1, s.acsol->conn, 0);
        if(s.htsol->bc()) apply(*s.htsol->bc(), part(v, 2), 1, s.htsol->conn, 0);
    }
};

void reproduces_the_position_form()
{
    Case c;
    c.write_dirichlet(0.3);
    auto s = c.solver('F');
    PositionForm ref(c, *s);

    std::vector<View<Real,1>> state = {flat(s->elsol->displ), flat(s->elsol->veloc),
                                       flat(s->elsol->accel)};
    for(int i = 0; i < 3; ++i) state.push_back(s->acsol ? (i == 0 ? s->acsol->chi : i == 1 ?
                                               s->acsol->dchi : s->acsol->ddchi) : View<Real,1>{});
    state.push_back(s->htsol->theta);
    const char *name[7] = {"u", "u.", "u..", "chi", "chi.", "chi..", "theta"};

    std::vector<View<Real,1>> copy(7);
    for(int i = 0; i < 7; ++i) {
        if(state[i].size() == 0) continue;
        // sizes of a wave of unit velocity and a period of some tens of steps
        const double amp = (i % 3 == 0) ? 0.2 : (i % 3 == 1) ? 1 : 5;
        fill_random(state[i], 100 + i, amp);
        copy[i] = ref.pool.addDevice<Real>(std::string("ref/state") + name[i], state[i].size());
        detail::deep_copy(copy[i], state[i]);
    }

    // the reference takes its own path, the first step from Z. = 0 as the solver's
    for(int it = 0; it < 3; ++it) {
        s->iterate_time(it, false);
        ref.step(copy, s->t0_ + it * s->dt_);
        for(int i = 0; i < 7; ++i) {
            if(state[i].size() == 0) continue;
            const auto a = to_host(state[i]), b = to_host(copy[i]);
            double diff = 0, peak = 0;
            for(size_t k = 0; k < a.size(); ++k) {
                diff = std::max(diff, std::fabs(double(a[k]) - double(b[k])));
                peak = std::max(peak, std::fabs(double(b[k])));
            }
            fmt::print("step {} {:6s} difference / peak {:.2e}\n", it, name[i], diff / peak);
            ASSERT_GT(peak, 0);
            // the reference loses a factor 1/dt^2 in the accelerations
            const bool dbl = std::is_same_v<Real,double>;
            const double tol = (i % 3 == 0) ? (dbl ? 1e-10 : 1e-4) : (dbl ? 1e-8 : 1e-2);
            EXPECT_LT(diff / peak, tol) << name[i] << " after step " << it;
        }
    }
    s->finalize();
}

// random adjoint sources for every receiver, in the files an 'A' run reads
void write_adjoint_sources(const Case &c)
{
    std::mt19937 gen(5);
    std::uniform_real_distribution<double> d(-1, 1);
    std::vector<Real> tr(NSTEP);
    auto put = [&](HDF5File &f, const std::string &name, int ncol) {
        for(Real &x : tr) x = Real(d(gen));
        if(ncol == 1) f.put_var(name, tr.data(), {NSTEP, 1});
        else          f.put_var(name, tr.data(), {NSTEP});
    };
    HDF5File el("OUTPUT_FILES/seismograms_adj_el.h5", "w");
    HDF5File ac("OUTPUT_FILES/seismograms_adj_ac.h5", "w");
    HDF5File ht("OUTPUT_FILES/seismograms_adj_heat.h5", "w");
    for(int ir = 0; ir < c.obs.nrecvs; ++ir) {
        const std::string sta = c.obs.network[ir] + "." + c.obs.staname[ir];
        for(HDF5File *f : {&el, &ac}) f->create_group(sta);
        for(const char *comp : {"/BXX", "/BXY", "/BXZ"}) put(el, sta + comp, 1);
        // BXP too: reading it instead of BXR must be noticed
        for(const char *comp : {"/BXP", "/BXR"}) put(ac, sta + comp, 1);
        put(ht, sta + ".T", 0);
    }
    el.close(); ac.close(); ht.close();
}

void adjoint_is_the_transpose()
{
    Case c;
    c.write_dirichlet(0);
    write_adjoint_sources(c);
    auto f = c.solver('F');
    auto a = c.solver('A');
    const bool fluid = f->acsol != nullptr;

    // random source time functions in place of the config's wavelets
    for(auto *t : {&f->elsol->stf_func, &f->htsol->stf_func}) fill_random(flat(*t), 21);
    if(fluid) fill_random(flat(f->acsol->stf_func), 22);

    MemoryPool pool;
    auto lu = pool.addDevice<Real>("load/u", f->elsol->ndof, NDIM);
    auto lt = pool.addDevice<Real>("load/t", f->htsol->ndof);
    auto lx = fluid ? pool.addDevice<Real>("load/x", f->acsol->ndof) : View<Real,1>{};
    // the loads of `s` at step it: solid, thermal, fluid
    auto loads = [&](TASISolver &s, int it) {
        const Real t = s.t0_ + it * s.dt_;
        detail::fill(lu, 0.0); detail::fill(lt, 0.0);
        s.elsol->add_external_loads(t, lu);
        s.htsol->add_external_loads(t, lt);
        if(fluid) { detail::fill(lx, 0.0); s.acsol->add_external_loads(t, lx); }
        return std::vector<std::vector<Real>>{to_host(flat(lu)), to_host(lt),
                                              fluid ? to_host(lx) : std::vector<Real>{}};
    };

    std::vector<std::vector<std::vector<Real>>> F, U, G, P;
    for(int it = 0; it < NSTEP; ++it) {
        F.push_back(loads(*f, it));
        f->iterate_time(it, false);
        U.push_back({to_host(flat(f->elsol->displ)), to_host(f->htsol->theta),
                     fluid ? to_host(f->acsol->ddchi) : std::vector<Real>{}});
    }
    for(int it = 0; it < NSTEP; ++it) {
        G.push_back(loads(*a, it));
        a->iterate_time(it, false);
        P.push_back({to_host(flat(a->elsol->displ)), to_host(a->htsol->theta),
                     fluid ? to_host(a->acsol->chi) : std::vector<Real>{}});
    }

    const char *name[3] = {"solid", "heat", "fluid"};
    double J[3] = {0, 0, 0}, S[3] = {0, 0, 0}, size = 0;
    for(int n = 0; n < NSTEP; ++n) {
        for(int b = 0; b < 3; ++b) {
            // the pressure is -chi..
            J[b] += (b == 2 ? -1 : 1) * dot(G[NSTEP - 1 - n][b], U[n][b]);
            S[b] += dot(F[n][b], P[NSTEP - 1 - n][b]);
        }
    }
    for(int b = 0; b < 3; ++b) {
        size += std::fabs(J[b]);
        fmt::print("{:6s} adjoint source . forward {:+.12e}   load . adjoint {:+.12e}\n",
                   name[b], J[b], S[b]);
    }
    const double lhs = J[0] + J[1] + J[2], rhs = S[0] + S[1] + S[2];
    fmt::print("sums {:+.12e} {:+.12e}, relative difference {:.2e}\n", lhs, rhs,
               std::fabs(lhs - rhs) / size);
    ASSERT_GT(size, 0);
    EXPECT_LT(std::fabs(lhs - rhs) / size, (std::is_same_v<Real,double> ? 1e-9 : 1e-3));
    f->finalize();
    a->finalize();
}

#ifdef WSEM_USE_GPU
struct GpuMode {
    GpuMode()  { gpu::initialize(true); }
    ~GpuMode() { gpu::GPU_MODE = false; }
};
#endif

} // namespace

TEST(TASIStep, ReproducesThePositionForm) { reproduces_the_position_form(); }
TEST(TASIStep, AdjointIsTheTransposeOfTheForward) { adjoint_is_the_transpose(); }

#ifdef WSEM_USE_GPU
TEST(TASIStepDevice, ReproducesThePositionForm)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "TASI is not on the Metal backend";
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    GpuMode on;
    reproduces_the_position_form();
}
TEST(TASIStepDevice, AdjointIsTheTransposeOfTheForward)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "TASI is not on the Metal backend";
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    GpuMode on;
    adjoint_is_the_transpose();
}
#endif

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    int rc = 0;
    if(argc == 5 && std::strcmp(argv[1], "--setup") == 0) {
        std::filesystem::create_directories(argv[4]);
        std::filesystem::current_path(argv[4]);
        setup_case(std::strcmp(argv[2], "fluid") == 0, std::strcmp(argv[3], "fixed") == 0);
    }
    else {
        ::testing::InitGoogleTest(&argc, argv);
        rc = RUN_ALL_TESTS();
    }
    mpi::finalize();
    return rc;
}
