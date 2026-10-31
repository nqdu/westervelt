#include "cube2sph/cube2sph.hpp"
#include "constants.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/io/IO.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"

int main(int argc,char *argv[]){
    namespace wsem = WaveSem3D;
    namespace IO = wsem::IO;
    namespace mpi = wsem::mpi;
    namespace constants = wsem::constants;

    // Initialize MPI
    mpi::initialize(&argc, &argv);
    int myrank = mpi::rank();
    wsem::gpu::initialize(false); // initialize GPU resources, but don't use GPU for mesh generation
    
    // Initialize global vars
    wsem::libgll::initialize();


    if(argc != 1){
        if(myrank == 0){
            printf("Usage: ./xcube2sph \n");
        }
        mpi::abort();
    }
    mpi::barrier_all();

#ifndef WSEM_USE_CURVSYS
    // do nothing and exit
    if(myrank == 0){
        printf("Warning: cube2sph transformation requires curvilinear coordinates!\n");
        printf("No curvilinear coordinates found, exiting ...\n");
    }
    mpi::abort();
#else 
    // check if NCTRL == 3
    if(constants::NCTRLEM != 27){
        if(myrank == 0){
            printf("Error: cube2sph transformation requires NCTRLEM = 27!\n");
            printf("Current NCTRLEM = %d, exiting ...\n",constants::NCTRLEM);
            printf("Please recompile WaveSem3D with -DWSEM_USE_LINEAR_ELEMENT=OFF during CMake builds\n");
        }
        mpi::abort();
    }
#endif

    // read mesh
    wsem::Mesh mesh; mesh.read();
    wsem::MaterialDatabase matdb;
    matdb.read();

    // transform mesh
    wsem::Cube2SphTransformer transformer(mesh,matdb);
    transformer.read_parameters();
    transformer.transform_mesh();
    transformer.transform_materials();
    transformer.transform_pml();

    // check quality
    mesh.check_quality();

    // write vtk 
    matdb.write_vtk(
        mesh,
        IO::OUTPUT_DIR + "/material_cube2sph.vtkhdf",
        {"vp","vs","rho"},
        false
    );

    // check database
    matdb.check(mesh);

    // write surfaces to vtk file
    mesh.write_surfaces_vtk(IO::OUTPUT_DIR + "/boundaries.vtkhdf");

    // write out mesh
    mesh.write();

    // write out database
    matdb.write();

    mpi::finalize();
    
    return 0;
}