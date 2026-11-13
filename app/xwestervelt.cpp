// xwestervelt: the Westervelt equation in pressure form with power-law (or
// constant-Q) attenuation, docs/theory/Westervelt.pdf. Forward only for now.
#include "solver/westervelt/WesterveltSolver.hpp"
#include "adjoint/AdjointOpt.hpp"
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

    mpi::initialize(&argc,&argv);
    int myrank = mpi::rank();

    bool gpu_mode = false;
    bool adjoint = false;
    for(int i = 1; i < argc; i++) {
        if(std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            if(myrank == 0) {
                fmt::print("Usage: {} [options]\n", argv[0]);
                fmt::print("Westervelt equation (pressure form, nonlinear, power-law or constant-Q\n");
                fmt::print("attenuation) in a fluid-only mesh; see docs/example.md.\n");
                fmt::print("Writes OUTPUT_FILES/seismograms_{}.(h5|bin): p and, optionally, d^2p/dt^2.\n",
                           IO::WESTERVELT_SUFFIX);
                fmt::print("Options:\n");
                fmt::print("  --gpu_mode   run the simulation on GPU\n");
                fmt::print("  --adjoint    kernels (ln rho, ln kappa0, beta) instead of a forward run: needs the\n");
                fmt::print("               forward state (adjoint.save_state, checkpointing for a nonlinear fluid)\n");
                fmt::print("               and OUTPUT_FILES/seismograms_adj_{}.h5 (tests/adjoint_fd/misfit.py);\n",
                           IO::WESTERVELT_SUFFIX);
                fmt::print("               writes OUTPUT_FILES/frechet.h5. See docs/adjoint.md\n");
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
        wsem::gpu::initialize(gpu_mode);
        if(myrank == 0) IO::sys_mkdir(IO::OUTPUT_DIR);
        wsem::libgll::initialize();

        wsem::Mesh mesh;
        wsem::MaterialDatabase matdb;
        mesh.read(); mesh.to_device();
        matdb.read(); matdb.to_device();

        wsem::SolverConfig param;
        param.read();
        mpi::barrier_all();

        wsem::SeisOBS seisobs;
        seisobs.read();
        seisobs.locate(mesh,true);

        auto tstart = std::chrono::steady_clock::now();
        if(adjoint) {
            // reconstruction + adjoint solvers stepped together, see src/adjoint
            wsem::AdjointOpt<wsem::WesterveltSolver> adj;
            adj.build(&mesh,&matdb,param,seisobs);
            adj.initialize();
            if(myrank == 0) printf("\nadjoint simulation (Westervelt) ...\n");
            tstart = std::chrono::steady_clock::now();
            adj.run();
            adj.finalize();
        }
        else {
            wsem::WesterveltSolver solver;
            solver.build(&mesh,&matdb,param);
            solver.setup_sources_receivers(seisobs);
            solver.initialize();
            solver.check_simu_parameters();

            if(myrank == 0) printf("\nforward simulation (Westervelt) ...\n");
            tstart = std::chrono::steady_clock::now();
            solver.run();
            solver.finalize();
        }
        auto tend = std::chrono::steady_clock::now();
        if(myrank == 0) {
            float t_elapse = std::chrono::duration<float>(tend-tstart).count();
            fmt::print("time elapsed = {}\n", t_elapse);
        }
    }

    mpi::finalize();
    return 0;
}
