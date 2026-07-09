#include "material/database.hpp"    
#include "share/mpi/mpi.hpp"
#include "share/gll/libgll.hpp"
#include "share/io/IO.hpp"

int main (int argc, char** argv) {
    namespace wsem = WaveSem3D;
    namespace IO = wsem::IO;
    namespace mpi = wsem::mpi;

    // Initialize MPI
    mpi::initialize(&argc, &argv);
    Kokkos::initialize(argc, argv);
    {
        // Initialize global vars
        wsem::libgll::initialize();

        // read mesh 
        wsem::Mesh mesh;
        mesh.read();

        // interpolate database 
        wsem:: MaterialDatabase matdb;
        matdb.build(mesh);

        // write to database 
        matdb.write();

        // write vtk
        std::string vtkfile = IO::OUTPUT_DIR + "/material.vtkhdf";
        matdb.write_vtk(
            mesh,
            vtkfile,
            {"rho","vp","vs"},
            false
        );
    }

    Kokkos::finalize();

    // finalize MPI
    mpi::finalize();

    return 0;
}