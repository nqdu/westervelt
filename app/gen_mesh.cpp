#include "generate_mesh/MeshParams.hpp"

#include <iostream>
#include <memory>
#include <fmt/base.h>

#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/io/IO.hpp"
#include "share/gpu/gpu.hpp"


int main(int argc, char **argv){
    // initialize
    namespace wsem = WaveSem3D;
    namespace mpi = WaveSem3D::mpi;
    namespace IO = wsem::IO;
    mpi::initialize(&argc,&argv);
    wsem::gpu::initialize(false); // initialize GPU resources, but don't use GPU for mesh generation
    wsem::libgll::initialize();
    wsem::libgrl::initialize();

    int myrank = mpi::rank();

    if(myrank == 0){
        fmt::print("generating mesh ...\n");
    }

    // mesh class
    wsem::Mesh mesh;
    auto param = std::make_unique<wsem::MeshParams>();

    // construct mesh skeleton
    param -> read_mesh_file();

    // partitioning by metis 
    param -> partition();

    // get mesh structure 
    param -> get_mesh_structrue(mesh);

    // get coupling surfaces for elastic/elastic and acoustic/elastic
    param -> get_coupling_surfaces(mesh);

    // get surfaces
    param -> get_boundary_surfaces(mesh);

    // create MPI communication boundaries
    param -> get_MPI_boundaries(mesh);

    // create absorbing layers
    param -> set_abs_parameters(mesh);

    // CREATE output dir
    IO::sys_mkdir(IO::OUTPUT_DIR);

    // check mesh quality
    mesh.check_quality();

    // the halo lists must line up with the neighbours', see
    // Mesh::check_halo_consistency; a permutation there is silent everywhere
    // else and shows up only as a wrong answer on a thin set of shared nodes
    mesh.check_halo_consistency();

    // save mesh to hdf5 file
    mesh.write();

    // write surfaces to vtk file
    mesh.write_surfaces_vtk(IO::OUTPUT_DIR + "/boundaries.vtkhdf");

    mpi::finalize();

    return 0;
}
