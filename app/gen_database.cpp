#include "database/database.hpp"    
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/io/IO.hpp"
#include "share/gpu/gpu.hpp"

int main (int argc, char** argv) {
    namespace wsem = WaveSem3D;
    namespace IO = wsem::IO;
    namespace mpi = wsem::mpi;

    // Initialize MPI
    mpi::initialize(&argc, &argv);
    wsem::gpu::initialize(false); // initialize GPU resources, but don't use GPU for mesh generation
    
    // Initialize global vars
    wsem::libgll::initialize();

    // read mesh 
    wsem::Mesh mesh;
    mesh.read();

    // interpolate database 
    wsem:: MaterialDatabase matdb;
    matdb.build(mesh);

    // check database
    matdb.check(mesh);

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

    // finalize MPI
    mpi::finalize();

    return 0;
}