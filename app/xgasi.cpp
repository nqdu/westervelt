#include "solver/GASI/GASI.hpp"
#include "share/io/IO.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/gpu/gpu.hpp"

#include <fmt/base.h>

#include <chrono>
#include <cstring>

int main(int argc, char **argv) {

    namespace wsem = WaveSem3D;
    namespace mpi = wsem::mpi;
    namespace IO = wsem::IO;

    mpi::initialize(&argc,&argv);
    int myrank = mpi::rank();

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
        else if(std::strcmp(argv[i], "--adjoint") == 0) {
            // AdjointOpt has no GASI specialisation: its kernels must be re-derived first
            if(myrank == 0) {
                fmt::print("--adjoint: adjoint kernels are not available for GASI\n");
            }
            mpi::finalize();
            return 1;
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
        wsem::gpu::initialize(gpu_mode);

        if(myrank == 0) IO::sys_mkdir(IO::OUTPUT_DIR);

        wsem::libgll::initialize();
        wsem::libgrl::initialize();

        wsem::Mesh mesh;
        wsem::MaterialDatabase matdb;
        mesh.read(); mesh.to_device();
        matdb.read(); matdb.to_device();

        auto tstart = std::chrono::steady_clock::now();
        auto tend = std::chrono::steady_clock::now();

        wsem::GASISolver solver;
        wsem::SolverConfig param;
        param.read();
        mpi::barrier_all();

        solver.build(&mesh,&matdb,param);

        wsem::SeisOBS seisobs;
        seisobs.read();
        seisobs.locate(mesh,true);
        solver.setup_sources_receivers(seisobs);

        solver.initialize();
        solver.check_simu_parameters();

        if(myrank == 0) printf("\nforward simulation ...\n");
        tstart = std::chrono::steady_clock::now();
        solver.run();
        tend = std::chrono::steady_clock::now();
        if(myrank == 0) {
            float t_elapse = std::chrono::duration<float>(tend-tstart).count();
            fmt::print("time elapsed = {}\n", t_elapse);
        }

        solver.finalize();
    }

    mpi::finalize();
    return 0;
}
