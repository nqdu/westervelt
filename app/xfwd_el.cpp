#include "solver/elastic/ElasticSolver.hpp"
#include "share/io/IO.hpp"
#include "share/gll/libgll.hpp"

#include <fmt/core.h>

#include <chrono>

int main(int argc, char **argv) {

	namespace wsem = WaveSem3D;
    namespace mpi = wsem::mpi;
    namespace IO = wsem::IO;

    // initialize mpi
    mpi::initialize(&argc,&argv);
    Kokkos::initialize(argc, argv);
    {
        int myrank = mpi::rank();
        // create OUTPUT_FILES
        if(myrank == 0) IO::sys_mkdir(IO::OUTPUT_DIR);

        // init global vars
        wsem::libgll::initialize();
        wsem::libgll::to_device();

        // initialize mesh
        wsem::Mesh mesh;
        wsem::MaterialDatabase matdb;
        mesh.read(); mesh.to_device();
        matdb.read(); matdb.to_device();

        // initialize timer
        auto tstart = std::chrono::steady_clock::now();
        auto tend = std::chrono::steady_clock::now();

        // read config
        wsem::ElasticSolver solver;
        wsem::SolverConfig param;
        param.read();
        mpi::barrier_all();

        // copy pointers and build solver
        param.SIMU_TYPE = 'F'; // forward simulation
        solver.build(&mesh,&matdb,param);

        // setup sources and receivers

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
        if(myrank == 0) printf("\nforward simulation ...\n");
        tstart = std::chrono::steady_clock::now();
        solver.forward_simulation();
        tend = std::chrono::steady_clock::now();
        if(myrank == 0) {
            float t_elapse = std::chrono::duration<float>(tend-tstart).count();
            fmt::print("time elapsed = {}\n", t_elapse);       
        }

        // finalize
        solver.finalize();
    }

    // Kokkos
    Kokkos::finalize();

    // finialize
    mpi::finalize();
    return 0;
}
