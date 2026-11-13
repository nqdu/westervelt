#include "gtest/gtest.h"

#include "solver/acoustic/AcousticSolver.hpp"
#include "solver/utils/config.hpp"
#include "database/database.hpp"
#include "mesh/Mesh.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/io/IO.hpp"
#include "numerical.hpp"

#include <cmath>
#include <filesystem>
#include <memory>
#include <vector>

using namespace WaveSem3D;
using namespace constants;

namespace {

// one fluid element on the identity map, enough for AcousticSolver::build()
struct OneFluidElement {
    Mesh mesh;
    MaterialDatabase db;

    explicit OneFluidElement(Real scale_length)
    {
        std::vector<MaterialBatch> layout(static_cast<int>(MaterialType::SIZE));
        layout[static_cast<int>(MaterialType::FLUID)] = MaterialBatch{0, 0, 0, 1, 0};
        mesh.initialize(1, layout);
        mesh.ndof = NGLLEM;
        mesh.num_nbrs = 0;
        mesh.nbr_ptr = {0};
        for(int q = 0; q < NGLLEM; ++q) {
            mesh.conn(0, q) = q;
            mesh.jacodet(0, q) = 1.0;
            for(int i = 0; i < NDIM; ++i)
                for(int j = 0; j < NDIM; ++j) mesh.jacomat(0, i, j, q) = (i == j) ? 1.0 : 0.0;
        }
        mesh.SCALE_LENGTH = scale_length;
        mesh.to_device();

        auto fluid = std::make_unique<MaterialFluid>();
        fluid->initialize(1, false, 0);
        for(int q = 0; q < NGLLEM; ++q) {
            fluid->xrho(0, q) = 1.0;
            fluid->xkappa(0, q) = 2.25;
        }
        fluid->to_device();
        db.add_material(std::move(fluid));
        db.SCALE_RHO = 1000.0;
        db.SCALE_MODULUS = 4.0e9;
    }
};

SolverConfig make_config()
{
    SolverConfig param;
    param.nt = 10;
    param.dt = 0.01;
    return param;
}

// build() keeps a pointer to the caller's config, leaves it in physical units, and
// holds the dimensionless step itself
void expect_build_contract(Real scale_length)
{
    OneFluidElement model(scale_length);
    const SolverConfig param = make_config();

    AcousticSolver solver;
    solver.build(&model.mesh, &model.db, param);

    const Real scale_t = scale_length * std::sqrt(model.db.SCALE_RHO / model.db.SCALE_MODULUS);
    EXPECT_EQ(solver.param_, &param);
    EXPECT_EQ(param.dt, Real(0.01));
    EXPECT_EQ(solver.dt_, param.dt / scale_t);
    EXPECT_EQ(solver.nspec, 1);
}


// AcousticSolver::write_restart()/read_restart() on the one-element solver: job 1
// (it_begin 5, 10 steps) dumps acoustic_it00000014.h5, job 2 (it_begin 15) finds it by
// its own it_begin and gets u/v/a back, from host or device memory alike. Only the
// Newmark state is set up, which is all checkpoint_blocks() lists without PML,
// attenuation or boundary fields.
void expect_restart_round_trip()
{
    namespace fs = std::filesystem;
    const fs::path cwd = fs::current_path();
    const fs::path dir = fs::temp_directory_path() / ("wsem_unit_restart_" + mpi::rankstr());
    fs::remove_all(dir);
    fs::create_directories(dir);
    fs::current_path(dir);

    OneFluidElement model(1.0e3);
    SolverConfig param = make_config();
    param.it_begin = 5;
    AcousticSolver solver;
    solver.build(&model.mesh, &model.db, param);
    solver.nk_ptr = std::make_unique<NewmarkTimeScheme>(NGLLEM);
    auto &nk = *solver.nk_ptr;
    const std::vector<View<Real,1>> fields = {nk.u, nk.v, nk.a};

    auto fill = [&](Real base) {
        for(size_t k = 0; k < fields.size(); ++k) {
            std::vector<Real> h(NGLLEM);
            for(int i = 0; i < NGLLEM; ++i) h[i] = base + Real(1000 * k + i);
            detail::deep_copy(fields[k], View<const Real,1>(h.data(), NGLLEM));
        }
    };
    auto read_back = [&]() {
        std::vector<Real> out;
        for(const auto &v : fields) {
            std::vector<Real> h(NGLLEM);
            detail::deep_copy(View<Real,1>(h.data(), NGLLEM), v);
            out.insert(out.end(), h.begin(), h.end());
        }
        return out;
    };

    fill(1);
    const auto saved = read_back();
    solver.write_restart();
    EXPECT_TRUE(fs::exists(IO::RESTART_DIR + "acoustic_it00000014.h5"));

    // the next job: the config the solver points to moves on by nt
    fill(-50);
    param.it_begin += param.nt;
    solver.read_restart();
    EXPECT_EQ(read_back(), saved);

    fs::current_path(cwd);
    fs::remove_all(dir);
}

} // namespace

TEST(AcousticSolverSmoke, DefaultConstructor)
{
    AcousticSolver solver;
    EXPECT_EQ(solver.nspec, 0);
    EXPECT_EQ(solver.nspec_abs, 0);
    EXPECT_EQ(solver.ndof, 0);
    EXPECT_EQ(solver.nevts, 0);
    EXPECT_EQ(solver.nrecvs, 0);
    EXPECT_EQ(solver.param_, nullptr);
}

TEST(AcousticSolverSmoke, BuildPointsToTheConfigAndRescalesItsOwnStep)
{
    libgll::initialize();
    expect_build_contract(1.0e3);
}

TEST(AcousticSolverSmoke, RestartFileRoundTrip)
{
    expect_restart_round_trip();
}

#ifdef WSEM_USE_GPU
TEST(AcousticSolverSmokeDevice, BuildPointsToTheConfigAndRescalesItsOwnStep)
{
    ASSERT_GT(gpu::device_count(), 0) << "no CUDA-capable device available";

    // gpu::initialize() sets the process-global GPU_MODE; put it back afterwards
    struct GpuModeGuard {
        bool saved;
        GpuModeGuard() : saved(gpu::GPU_MODE) {}
        ~GpuModeGuard() { gpu::GPU_MODE = saved; }
    } gpu_mode_guard;

    gpu::initialize(true);
    libgll::initialize();
    libgll::to_device();
    expect_build_contract(1.0e3);
}

TEST(AcousticSolverSmokeDevice, RestartFileRoundTrip)
{
    ASSERT_GT(gpu::device_count(), 0) << "no CUDA-capable device available";
    struct GpuModeGuard {
        bool saved;
        GpuModeGuard() : saved(gpu::GPU_MODE) {}
        ~GpuModeGuard() { gpu::GPU_MODE = saved; }
    } gpu_mode_guard;

    gpu::initialize(true);
    expect_restart_round_trip();
}
#endif

// own main: gpu::initialize() picks this rank's device
int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
