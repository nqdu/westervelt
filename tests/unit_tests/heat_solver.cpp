#include "gtest/gtest.h"

#include "constants.hpp"
#include "database/database.hpp"
#include "kernels/heat_eq.hpp"
#include "mesh/Mesh.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "solver/heat/HeatSolver.hpp"
#include "share/gpu/gpu.hpp"

#include <array>
#include <memory>
#include <vector>

using namespace WaveSem3D;
using namespace constants;

namespace {

void fill_identity_geometry(View<Real,4> jacomat, View<Real,2> jacodet)
{
    for(size_t ispec = 0; ispec < jacodet.extent(0); ++ispec) {
        for(int q = 0; q < NGLLEM; ++q) {
            jacodet(ispec, q) = 1.0;
            for(int i = 0; i < NDIM; ++i) {
                for(int j = 0; j < NDIM; ++j) {
                    jacomat(ispec, i, j, q) = (i == j) ? 1.0 : 0.0;
                }
            }
        }
    }
}

std::unique_ptr<MaterialHeat> make_heat_material(int nelmnts, Real cv)
{
    auto heat = std::make_unique<MaterialHeat>();
    heat->initialize(nelmnts);
    for(int ispec = 0; ispec < nelmnts; ++ispec) {
        for(int q = 0; q < NGLLEM; ++q) {
            heat->Cvxrho(ispec, q) = cv;
            for(int d = 0; d < NDIM; ++d) {
                heat->xkappa_T(ispec, d, q) = 1.0;
            }
        }
    }
    // heat runs over every mechanical region unless a test masks one off
    heat->phys_mask.fill(1);
    heat->to_device();
    return heat;
}

} // namespace

TEST(HeatKernel, ConstantThetaHasZeroForce)
{
    libgll::initialize();

    std::vector<Real> theta_vec(NGLLEM, 3.0);
    std::vector<Real> force_vec(NGLLEM, 0.0);
    std::vector<int> conn_vec(NGLLEM);
    std::vector<Real> jacodet_vec(NGLLEM, 1.0);
    std::vector<Real> jacomat_vec(NDIM * NDIM * NGLLEM, 0.0);
    std::vector<Real> kappa_vec(NDIM * NGLLEM, 1.0);

    for(int q = 0; q < NGLLEM; ++q) {
        conn_vec[q] = q;
        for(int d = 0; d < NDIM; ++d) {
            jacomat_vec[(d * NDIM + d) * NGLLEM + q] = 1.0;
        }
    }

    kernels::compute_forces_heat(
        View<Real,1>(theta_vec.data(), NGLLEM),
        View<int,2>(conn_vec.data(), 1, NGLLEM),
        View<Real,2>(jacodet_vec.data(), 1, NGLLEM),
        View<Real,4>(jacomat_vec.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,3>(kappa_vec.data(), 1, NDIM, NGLLEM),
        View<const Real,3>{},   // no off-diagonal conductivity
        0, 1,
        View<Real,1>(force_vec.data(), NGLLEM),
        false);

    for(int q = 0; q < NGLLEM; ++q) {
        EXPECT_NEAR(force_vec[q], 0.0, 1e-6);
    }
}

TEST(HeatKernel, RecoversTheLaplacianOnAQuadratic)
{
    libgll::initialize();

    // One element with jacomat = I and jacodet = 1, so the physical coordinates
    // are the reference ones and the element is exactly [-1,1]^3.
    std::vector<Real> theta_vec(NGLLEM, 0.0);
    std::vector<Real> force_vec(NGLLEM, 0.0);
    std::vector<int> conn_vec(NGLLEM);
    std::vector<Real> jacodet_vec(NGLLEM, 1.0);
    std::vector<Real> jacomat_vec(NDIM * NDIM * NGLLEM, 0.0);
    std::vector<Real> kappa_vec(NDIM * NGLLEM, 1.0);

    auto idx = [](int iz,int iy,int ix){ return (iz * NGLLY + iy) * NGLLX + ix; };

    for(int q = 0; q < NGLLEM; ++q) {
        conn_vec[q] = q;
        for(int d = 0; d < NDIM; ++d) {
            jacomat_vec[(d * NDIM + d) * NGLLEM + q] = 1.0;
        }
    }

    // theta = x^2 + y^2 + z^2, whose Laplacian is 2*NDIM = 6
    for(int iz = 0; iz < NGLLZ; ++iz) {
    for(int iy = 0; iy < NGLLY; ++iy) {
    for(int ix = 0; ix < NGLLX; ++ix) {
        const Real x = libgll::knots[ix], y = libgll::knots[iy], z = libgll::knots[iz];
        theta_vec[idx(iz,iy,ix)] = x*x + y*y + z*z;
    }}}

    kernels::compute_forces_heat(
        View<Real,1>(theta_vec.data(), NGLLEM),
        View<int,2>(conn_vec.data(), 1, NGLLEM),
        View<Real,2>(jacodet_vec.data(), 1, NGLLEM),
        View<Real,4>(jacomat_vec.data(), 1, NDIM, NDIM, NGLLEM),
        View<Real,3>(kappa_vec.data(), 1, NDIM, NGLLEM),
        View<const Real,3>{},   // no off-diagonal conductivity
        0, 1,
        View<Real,1>(force_vec.data(), NGLLEM),
        false);

    // The kernel returns -K*theta. Dividing by the lumped mass C_i = w_i * J_i
    // must give the strong-form div(k grad theta) at the interior nodes, where no
    // surface term of the integration by parts contributes.
    for(int iz = 1; iz < NGLLZ-1; ++iz) {
    for(int iy = 1; iy < NGLLY-1; ++iy) {
    for(int ix = 1; ix < NGLLX-1; ++ix) {
        const int q = idx(iz,iy,ix);
        const Real lap = force_vec[q] / libgll::wgll_elem[q];
        EXPECT_NEAR(lap, 6.0, 1e-4) << "at GLL node (" << ix << "," << iy << "," << iz << ")";
    }}}
}

#ifdef WSEM_USE_GPU
// The device kernel is a separate implementation with its own shared-memory
// staging, and nothing else in the suite runs it: it once shipped with two
// missing __syncthreads() and a dropped w*J factor, which only showed up as a
// diverging simulation. Compare it against the host kernel on the same input.
TEST(HeatKernelDevice, MatchesHostOnAQuadratic)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "heat is not on the Metal backend (plan 4.1)";
    using gpu::NGLL3PAD;

    // device suites only run under `make test-device`, which expects a GPU
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";

    libgll::initialize();

    // gpu::initialize flips the process-global GPU_MODE and nothing puts it
    // back, so without this guard the host-only HeatSolver tests that run after
    // this one would route their allocations to the device too.
    struct GpuModeGuard {
        bool saved;
        GpuModeGuard() : saved(gpu::GPU_MODE) {}
        ~GpuModeGuard() { gpu::GPU_MODE = saved; }
    } gpu_mode_guard;

    gpu::initialize(true);
    libgll::to_device();

    std::vector<Real> theta_vec(NGLLEM, 0.0);
    std::vector<int> conn_vec(NGLLEM);
    std::vector<Real> jacodet_vec(NGLLEM, 1.0);
    std::vector<Real> jacomat_vec(NDIM * NDIM * NGLLEM, 0.0);
    std::vector<Real> kappa_vec(NDIM * NGLLEM, 1.0);

    auto idx = [](int iz,int iy,int ix){ return (iz * NGLLY + iy) * NGLLX + ix; };
    for(int q = 0; q < NGLLEM; ++q) {
        conn_vec[q] = q;
        for(int d = 0; d < NDIM; ++d) {
            jacomat_vec[(d * NDIM + d) * NGLLEM + q] = 1.0;
        }
    }
    for(int iz = 0; iz < NGLLZ; ++iz) {
    for(int iy = 0; iy < NGLLY; ++iy) {
    for(int ix = 0; ix < NGLLX; ++ix) {
        const Real x = libgll::knots[ix], y = libgll::knots[iy], z = libgll::knots[iz];
        theta_vec[idx(iz,iy,ix)] = x*x + y*y + z*z;
    }}}

    auto h_theta   = View<Real,1>(theta_vec.data(), NGLLEM);
    auto h_conn    = View<int,2>(conn_vec.data(), 1, NGLLEM);
    auto h_jacodet = View<Real,2>(jacodet_vec.data(), 1, NGLLEM);
    auto h_jacomat = View<Real,4>(jacomat_vec.data(), 1, NDIM, NDIM, NGLLEM);
    auto h_kappa   = View<Real,3>(kappa_vec.data(), 1, NDIM, NGLLEM);

    // host reference
    std::vector<Real> force_host(NGLLEM, 0.0);
    kernels::compute_forces_heat(h_theta, h_conn, h_jacodet, h_jacomat, h_kappa,
                                 View<const Real,3>{}, 0, 1, View<Real,1>(force_host.data(), NGLLEM), false);

    // device inputs: element-indexed arrays are padded to NGLL3PAD, nodal ones are not
    MemoryPool pool;
    auto d_theta   = pool.addDevice<Real>("gputest/theta", NGLLEM);
    auto d_force   = pool.addDevice<Real>("gputest/force", NGLLEM);
    auto d_conn    = pool.addDevice<int>("gputest/conn", 1, NGLL3PAD);
    auto d_jacodet = pool.addDevice<Real>("gputest/jacodet", 1, NGLL3PAD);
    auto d_jacomat = pool.addDevice<Real>("gputest/jacomat", 1, NDIM, NDIM, NGLL3PAD);
    auto d_kappa   = pool.addDevice<Real>("gputest/kappa", 1, NDIM, NGLL3PAD);

    detail::fill(d_force, 0.0);
    detail::deep_copy(d_theta, h_theta);
    detail::deep_copy2D(d_conn, h_conn);
    detail::deep_copy2D(d_jacodet, h_jacodet);
    detail::deep_copy2D(d_jacomat, h_jacomat);
    detail::deep_copy2D(d_kappa, h_kappa);

    kernels::compute_forces_heat(d_theta, d_conn, d_jacodet, d_jacomat, d_kappa,
                                 View<const Real,3>{}, 0, 1, d_force, true);
    gpu::sync_compute_stream();

    std::vector<Real> force_gpu(NGLLEM, 0.0);
    detail::deep_copy(View<Real,1>(force_gpu.data(), NGLLEM), d_force);

    for(int q = 0; q < NGLLEM; ++q) {
        EXPECT_NEAR(force_gpu[q], force_host[q], 1e-5 * std::max((Real)1, std::abs(force_host[q])))
            << "at GLL point " << q;
    }
}
#endif // WSEM_USE_GPU

TEST(HeatBoundary, HeatUsesEnabledPhysicalFaceRanges)
{
    BoundaryFaces bdry;
    bdry.initialize(3);
    bdry.face_ptr = {0, 1, 2, 3};

    std::array<uint8_t, static_cast<size_t>(MaterialType::SIZE)> enabled{};
    enabled[static_cast<int>(MaterialType::FLUID)] = 1;
    enabled[static_cast<int>(MaterialType::SOLID)] = 0;
    enabled[static_cast<int>(MaterialType::POROUS)] = 1;

    DirichletBC bc;
    bc.initialize("dirichlet", bdry, PHYSICS_ID_GLOBAL,
                  1, 1, 1, enabled.data());

    ASSERT_TRUE(bc.is_enabled);
    EXPECT_EQ(bc.nfaces, 2);
    ASSERT_EQ(bc.face_ranges.size(), 2u);
    EXPECT_EQ(bc.face_ranges[0].first, 0);
    EXPECT_EQ(bc.face_ranges[0].second, 1);
    EXPECT_EQ(bc.face_ranges[1].first, 2);
    EXPECT_EQ(bc.face_ranges[1].second, 1);
}

TEST(HeatSolver, MassUsesEnabledPhysicalElementsOnly)
{
    libgll::initialize();

    std::vector<MaterialBatch> layout(static_cast<int>(MaterialType::SIZE));
    layout[static_cast<int>(MaterialType::FLUID)] = MaterialBatch{0, 0, 0, 1, 0};
    layout[static_cast<int>(MaterialType::SOLID)] = MaterialBatch{1, 0, 0, 1, 0};

    Mesh mesh;
    mesh.initialize(2, layout);
    mesh.ndof = 2 * NGLLEM;
    mesh.num_nbrs = 0;
    mesh.nbr_ptr = {0};
    for(int e = 0; e < 2; ++e) {
        for(int q = 0; q < NGLLEM; ++q) {
            mesh.conn(e, q) = e * NGLLEM + q;
        }
    }
    fill_identity_geometry(mesh.jacomat, mesh.jacodet);
    mesh.to_device();

    MaterialDatabase db;
    db.set_heat_material(make_heat_material(mesh.nelmnts, 2.0));

    SolverConfig param;
    param.dt = 0.1;
    param.nt = 1;

    HeatSolver solver;
    solver.build(&mesh, &db, param);
    solver.enable_phys[static_cast<int>(MaterialType::SOLID)] = 0;
    solver.initialize();

    std::vector<Real> mass(mesh.ndof, 0.0);
    detail::deep_copy(View<Real,1>(mass.data(), mesh.ndof), solver.mass());

    // C_i = rho*cv * w_i * J_i, with jacodet = 1 from fill_identity_geometry
    for(int q = 0; q < NGLLEM; ++q) {
        EXPECT_DOUBLE_EQ(mass[q], 2.0 * libgll::wgll_elem[q]);
        EXPECT_DOUBLE_EQ(mass[NGLLEM + q], 0.0);
    }

    // and the assembled mass must equal the integral of rho*cv over the element,
    // i.e. rho*cv * |[-1,1]^3| = 2.0 * 8
    Real total = 0;
    for(int q = 0; q < NGLLEM; ++q) total += mass[q];
    EXPECT_NEAR(total, 2.0 * 8.0, 1e-10);
}

TEST(HeatSolver, CrankNicolsonConstantStateIsPreserved)
{
    libgll::initialize();

    std::vector<MaterialBatch> layout(static_cast<int>(MaterialType::SIZE));
    layout[static_cast<int>(MaterialType::FLUID)] = MaterialBatch{0, 0, 0, 1, 0};

    Mesh mesh;
    mesh.initialize(1, layout);
    mesh.ndof = NGLLEM;
    mesh.num_nbrs = 0;
    mesh.nbr_ptr = {0};
    for(int q = 0; q < NGLLEM; ++q) {
        mesh.conn(0, q) = q;
    }
    fill_identity_geometry(mesh.jacomat, mesh.jacodet);
    mesh.to_device();

    MaterialDatabase db;
    db.set_heat_material(make_heat_material(mesh.nelmnts, 1.0));

    SolverConfig param;
    param.dt = 0.1;
    param.nt = 1;

    HeatSolver solver;
    solver.build(&mesh, &db, param);
    solver.initialize();
    detail::fill(solver.theta, 4.0);

    solver.iterate_time_cn(0);

    std::vector<Real> theta(NGLLEM, 0.0);
    detail::deep_copy(View<Real,1>(theta.data(), NGLLEM), solver.theta);
    for(int q = 0; q < NGLLEM; ++q) {
        EXPECT_NEAR(theta[q], 4.0, 1e-8);
    }
}

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
