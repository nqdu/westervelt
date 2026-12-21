#include "solver/heat/HeatSolver.hpp"
#include "share/io/IO.hpp"
#include "share/misc/scaling.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/gpu/gpu.hpp"

#include <fmt/base.h>

#include <chrono>
#include <cstring>

int main(int argc, char **argv) {

	namespace wsem = WaveSem3D;
    namespace mpi = wsem::mpi;
    namespace IO = wsem::IO;

    // initialize mpi
    mpi::initialize(&argc,&argv);
    int myrank = mpi::rank();

    // parse input arguments
    bool gpu_mode = false;
    for(int i = 1; i < argc; i++) {
        if(std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            if(myrank == 0) {
                fmt::print("Usage: {} [options]\n", argv[0]);
                fmt::print("Options:\n");
                fmt::print("  --gpu_mode   run the simulation on GPU\n");
                fmt::print("  -h, --help   show this help message and exit\n");
            }
            mpi::finalize();
            return 0;
        }
        else if(std::strcmp(argv[i], "--gpu_mode") == 0) {
            gpu_mode = true;
        }
        else {
            if(myrank == 0) {
                fmt::print("Unknown argument: {}\n", argv[i]);
                fmt::print("Run '{} --help' for usage.\n", argv[0]);
            }
            mpi::finalize();
            return 1;
        }
    }

    {
        // initialize GPU resources
        wsem::gpu::initialize(gpu_mode);

        // create OUTPUT_FILES
        if(myrank == 0) IO::sys_mkdir(IO::OUTPUT_DIR);

        // init global vars
        wsem::libgll::initialize();

        // initialize mesh
        wsem::Mesh mesh;
        wsem::MaterialDatabase matdb;
        mesh.read(); mesh.to_device();
        matdb.read(); matdb.to_device();

        // initialize timer
        auto tstart = std::chrono::steady_clock::now();
        auto tend = std::chrono::steady_clock::now();

        // read config
        wsem::HeatSolver solver;
        wsem::SolverConfig param;
        param.read();
        mpi::barrier_all();

        // here and not in HeatSolver, which xpde_smooth drives in units of its own
        wsem::MaterialScaling units = wsem::read_scaling_from_config();
        units.density = matdb.SCALE_RHO;
        units.modulus = matdb.SCALE_MODULUS;
        wsem::check_heat_units(units, mesh.SCALE_LENGTH, false, "xfwd_heat");

        // copy pointers and build solver. The regions the heat operator runs
        // over come from the database (config.yaml heat.materials), not from here.
        solver.build(&mesh,&matdb,param);

        // setup sources/stations
        wsem::SeisOBS seisobs;
        seisobs.read();
        seisobs.locate(mesh,true);
        solver.setup_sources_receivers(seisobs);

        // initialize solver
        solver.initialize();

        // check simulation parameters
        solver.check_simu_parameters();

        // forward simulation
        if(myrank == 0) printf("\nforward heat simulation ...\n");
        tstart = std::chrono::steady_clock::now();
        solver.run();
        tend = std::chrono::steady_clock::now();
        if(myrank == 0) {
            float t_elapse = std::chrono::duration<float>(tend-tstart).count();
            fmt::print("time elapsed = {}\n", t_elapse);
        }

        // finalize
        solver.finalize();

    }

    // finialize
    mpi::finalize();
    return 0;
}
