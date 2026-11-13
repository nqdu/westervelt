#include "adjoint/AdjointOpt.hpp"
#include "solver/TASI/TASI.hpp"
#include "share/io/IO.hpp"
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
    bool adjoint = false;
    for(int i = 1; i < argc; i++) {
        if(std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            if(myrank == 0) {
                fmt::print("Usage: {} [options]\n", argv[0]);
                fmt::print("Options:\n");
                fmt::print("  --gpu_mode   run the simulation on GPU\n");
                fmt::print("  --adjoint    sensitivity kernels instead of a forward run: needs the forward\n");
                fmt::print("               state (adjoint.save_state subsample or checkpointing) and the\n");
                fmt::print("               adjoint sources in OUTPUT_FILES (see tests/adjoint_fd/misfit.py);\n");
                fmt::print("               writes OUTPUT_FILES/frechet.h5. Holds two solvers, about twice\n");
                fmt::print("               the memory of a forward run\n");
                fmt::print("  -h, --help   show this help message and exit\n");
            }
            mpi::finalize();
            return 0;
        }
        else if(std::strcmp(argv[i], "--gpu_mode") == 0) {
            gpu_mode = true;
        }
        else if(std::strcmp(argv[i], "--adjoint") == 0) {
            adjoint = true;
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
        wsem::SolverConfig param;
        param.read();
        mpi::barrier_all();

        // setup sources/stations
        wsem::SeisOBS seisobs;
        seisobs.read();
        seisobs.locate(mesh,true);

        if(adjoint) {
            // reconstruction + adjoint solvers stepped together, see src/adjoint
            wsem::AdjointOpt<wsem::TASISolver> adj;
            adj.build(&mesh,&matdb,param,seisobs);
            adj.initialize();

            if(myrank == 0) printf("\nadjoint thermo-acoustic-solid simulation ...\n");
            tstart = std::chrono::steady_clock::now();
            adj.run();
            tend = std::chrono::steady_clock::now();
            if(myrank == 0) {
                float t_elapse = std::chrono::duration<float>(tend-tstart).count();
                fmt::print("time elapsed = {}\n", t_elapse);
            }
            adj.finalize();
        }
        else {
            // copy pointers and build solver
            wsem::TASISolver solver;
            solver.build(&mesh,&matdb,param);
            solver.setup_sources_receivers(seisobs);

            // initialize solver
            solver.initialize();

            // check simulation parameters
            solver.check_simu_parameters();

            // forward simulation
            if(myrank == 0) printf("\nforward thermo-acoustic-solid simulation ...\n");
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
    }

    // finialize
    mpi::finalize();
    return 0;
}
