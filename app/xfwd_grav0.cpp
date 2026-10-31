#include "solver/gravity/GravitySolver.hpp"
#include "share/io/IO.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/base.h>

#include <cstdio>
#include <cstring>
#include <string>

/**
 * @brief Reference ("0-th order") gravity field solver, the gravity analogue of
 *        xfwd_el / xfwd_ac.
 *
 * Reads mesh.h5 + database.h5 + config.yaml, solves the reference Poisson
 * problem K phi0 = -4 pi G int rho psi once with GravitySolver, and writes the
 * resulting potential and gravity to
 *
 *     OUTPUT_FILES/grav0.rank<N>.txt
 *         ielem igll x y z gx gy gz phi0 Htrace p0
 *
 * g is the NODAL gravity field (gathered through mesh.conn here) and p0 the
 * reference pressure; the trailing p0 column keeps the original column order so
 * existing post-processing keeps working. Ready for an analytic comparison (the
 * companion benchmark integrates the same 1-D model radially and checks g
 * against M(<r)/r^2).
 */
int main(int argc, char **argv)
{
    namespace wsem = WaveSem3D;
    namespace mpi = wsem::mpi;
    namespace IO = wsem::IO;

    mpi::initialize(&argc, &argv);
    const int myrank = mpi::rank();

    bool gpu_mode = false;
    for(int i = 1; i < argc; i++) {
        if(std::strcmp(argv[i], "--gpu_mode") == 0) gpu_mode = true;
        else if(std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            if(myrank == 0) fmt::print("Usage: {} [--gpu_mode]\n", argv[0]);
            mpi::finalize();
            return 0;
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

        wsem::SolverConfig param;
        param.read();
        mpi::barrier_all();

        wsem::GravitySolver grav;
        grav.build(&mesh, &matdb, param);
        grav.initialize();

        // reference stage: solve the Poisson problem and save the field for the
        // coupled run (xgasi) to read back
        grav.solve_reference();
        grav.write_reference(param.GRAVITY_REFERENCE_FILE);

        // the reference field is a single state, so it gets one snapshot at
        // step 0 if [snapshots] asks for any gravity field
        if(param.SAVE_SNAPSHOT) {
            grav.write_snapshot(0);
        }

        // the text dump below runs on the host, so it reads the h_ mirrors:
        // the solver's own arrays are device memory under --gpu_mode
        grav.sync_reference_host();
        auto g = grav.h_g_node;     // NODAL (ndof,NDIM)
        auto H = grav.h_H;          // (nspec,NDIM,NDIM,NGLLEM)
        auto phi0 = grav.h_phi0;    // (ndof)
        auto p0 = grav.h_p0;        // (ndof)
        const int nspec = mesh.nelmnts;

        const std::string fname = IO::OUTPUT_DIR + "grav0.rank" +
                                  std::to_string(myrank) + ".txt";
        FILE *fp = std::fopen(fname.c_str(), "w");
        if(fp == nullptr) mpi::abort("xfwd_grav0: cannot open " + fname + "\n");

        for(int ielem = 0; ielem < nspec; ielem ++) {
            for(int q = 0; q < wsem::constants::NGLLEM; q ++) {
                const int inode = mesh.conn(ielem, q);
                const double x = mesh.globcoord(inode,0);
                const double y = mesh.globcoord(inode,1);
                const double z = mesh.globcoord(inode,2);
                const double Htr = H(ielem,0,0,q) + H(ielem,1,1,q) + H(ielem,2,2,q);
                std::fprintf(fp, "%d %d %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e %.16e\n",
                             ielem, q, x, y, z,
                             (double)g(inode,0), (double)g(inode,1), (double)g(inode,2),
                             (double)phi0(inode), Htr, (double)p0(inode));
            }
        }
        std::fclose(fp);

        if(myrank == 0) {
            fmt::print("xfwd_grav0: wrote {} ({} elements)\n", fname, nspec);
        }
    }

    mpi::finalize();
    return 0;
}
