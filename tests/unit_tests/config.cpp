#include "gtest/gtest.h"

#include "solver/utils/config.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"

#include <filesystem>
#include <fstream>
#include <string>

using namespace WaveSem3D;

namespace {

// a config.yaml with every key read() requires; `state` is the adjoint.save_state block
// and `extra` more keys of the simulation block
std::string config_yaml(const std::string &scheme, const std::string &state,
                        const std::string &extra = "")
{
    return
        "simulation:\n"
        "  dt: 0.25\n"
        "  nstep: 40\n" + extra +
        "  time_scheme: \"" + scheme + "\"\n"
        "  stability_check_interval: 10\n"
        "  print_source_time_func: false\n"
        "seismograms:\n"
        "  format: \"h5\"\n"
        "  fields: {displacement: true, velocity: false, acceleration: false,\n"
        "           strain: false, pressure: false}\n"
        "snapshots:\n"
        "  enabled: false\n"
        "  interval: 10\n"
        "  fields: [\"displ\"]\n"
        "  high_resolution: false\n"
        "  save_type: \"h5\"\n"
        "adjoint:\n"
        "  save_state:\n" + state +
        "scaling:\n"
        "  force: 1.0\n";
}

// run read() on `yaml`, from a scratch directory holding it as DATA/config.yaml
SolverConfig read_config(const std::string &yaml)
{
    namespace fs = std::filesystem;
    const fs::path cwd = fs::current_path();
    const fs::path dir = fs::temp_directory_path() / ("wsem_unit_config_" + mpi::rankstr());
    fs::create_directories(dir / "DATA");
    std::ofstream(dir / "DATA" / "config.yaml") << yaml;

    fs::current_path(dir);
    SolverConfig param;
    param.read();
    fs::current_path(cwd);
    fs::remove_all(dir);
    return param;
}

} // namespace

TEST(SolverConfig, ReadsTheSimulationBlockInPhysicalUnits)
{
    const auto param = read_config(config_yaml("RK", "    type: \"none\"\n"));
    EXPECT_EQ(param.nt, 40);
    EXPECT_EQ(param.dt, Real(0.25));
    EXPECT_EQ(param.TIME_SCHEME, TimeSchemeOption::RK);
    EXPECT_EQ(param.time_scheme_name(), "RK");
    EXPECT_EQ(param.SAVE_STATE, CheckpointOption::NONE);
    EXPECT_TRUE(param.SAVE_SEISMO_DISPL);
    EXPECT_FALSE(param.SAVE_SEISMO_VELOC);
    EXPECT_EQ(param.NT_SEISMO, 40);   // nt_chunk absent: the whole record
    EXPECT_EQ(param.it_begin, 0);     // a run from step 0 unless it_begin says otherwise
    EXPECT_FALSE(param.LONGTIME_CKPT);
}

TEST(SolverConfig, ReadsTheSplitRunKeys)
{
    const auto param = read_config(config_yaml("RK", "    type: \"none\"\n",
        "  it_begin: 1200\n"
        "  longtime_checkpointing: true\n"));
    EXPECT_EQ(param.it_begin, 1200);
    EXPECT_TRUE(param.LONGTIME_CKPT);
}

// NT_SAMP comes from kernel_f0 and points_per_period against the physical dt: a
// period of 8 at 4 points is one sample every 2, i.e. every 8 steps of 0.25
TEST(SolverConfig, SubsampleIntervalUsesThePhysicalTimeStep)
{
    const auto param = read_config(config_yaml("Newmark",
        "    type: \"subsample\"\n"
        "    points_per_period: 4\n"
        "    kernel_f0: 0.125\n"));
    EXPECT_EQ(param.SAVE_STATE, CheckpointOption::SUBSAMPLE);
    EXPECT_EQ(param.NT_SAMP, 8);
}

TEST(SolverConfig, CheckpointingKeepsItsDumpInterval)
{
    const auto param = read_config(config_yaml("Newmark",
        "    type: \"checkpointing\"\n"
        "    nt_dump: 6\n"));
    EXPECT_EQ(param.SAVE_STATE, CheckpointOption::CKPOINTING);
    EXPECT_EQ(param.NT_SAMP, 6);
}

// own main: read() broadcasts from rank 0
int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
