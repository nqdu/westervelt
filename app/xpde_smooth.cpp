// xpde_smooth: PDE (diffusion) smoothing of sensitivity kernels with the heat
// solver, each material domain on its own. The work is in solver/heat/smooth.cpp;
// this file only parses the command line. See docs/adjoint.md.
#include "solver/heat/smooth.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "mesh/Mesh.hpp"

#include <fmt/base.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

void usage(const char *prog)
{
    fmt::print(
        "Usage: mpirun -np NPROC {} SIGMA_1 SIGMA_2 SIGMA_3 KERNEL_NAMES INPUT_H5 OUTPUT_H5\n"
        "                          [--spherical] [--gpu_mode] [--keep_abs]\n"
        "\n"
        "Smooths sensitivity kernels by diffusion (heat solver, forward Euler, natural\n"
        "boundaries), each material domain (fluid/solid/porous) independently. The\n"
        "sigmas are Gaussian standard deviations, sigma^2 = 2 c T, in the mesh's physical\n"
        "length unit.\n"
        "\n"
        "  SIGMA_1 SIGMA_2 SIGMA_3  without --spherical: SIGMA_X SIGMA_Y SIGMA_Z\n"
        "                           with    --spherical: SIGMA_R SIGMA_THETA SIGMA_PHI\n"
        "                           (radial, north-south, east-west; lengths, not angles)\n"
        "  KERNEL_NAMES             comma-separated dataset names, e.g. kappa,mu,rho\n"
        "  INPUT_H5                 kernel file in the frechet.h5 layout (groups fluid/,\n"
        "                           solid/, porous/), written for the same mesh and NPROC\n"
        "  OUTPUT_H5                smoothed kernels, same layout\n"
        "  --spherical              (r, theta, phi) frame from the geocentric node position;\n"
        "                           required in a WSEM_USE_CURVSYS build\n"
        "  --gpu_mode               run on the GPU\n"
        "  --keep_abs               do not zero the absorbing-layer nodes after each step\n"
        "\n"
        "The mesh is read from OUTPUT_FILES/mesh.h5 in the current directory.\n", prog);
}

} // namespace

int main(int argc, char **argv)
{
    namespace wsem = WaveSem3D;
    namespace mpi = wsem::mpi;
    namespace ps = wsem::pde_smooth;

    mpi::initialize(&argc, &argv);
    const int myrank = mpi::rank();

    ps::Options opt;
    bool gpu_mode = false;
    std::vector<std::string> pos;
    for(int i = 1; i < argc; i ++) {
        const char *a = argv[i];
        if(std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            if(myrank == 0) usage(argv[0]);
            mpi::finalize();
            return 0;
        }
        else if(std::strcmp(a, "--spherical") == 0) opt.spherical = true;
        else if(std::strcmp(a, "--gpu_mode") == 0) gpu_mode = true;
        else if(std::strcmp(a, "--keep_abs") == 0) opt.keep_abs = true;
        else if(std::strncmp(a, "--", 2) == 0) {
            if(myrank == 0) {
                fmt::print("Unknown option: {}\n\n", a);
                usage(argv[0]);
            }
            mpi::finalize();
            return 1;
        }
        else pos.emplace_back(a);
    }
    if(pos.size() != 6) {
        if(myrank == 0) usage(argv[0]);
        mpi::finalize();
        return 1;
    }

    // sigmas
    for(int k = 0; k < 3; k ++) {
        char *end = nullptr;
        const double v = std::strtod(pos[k].c_str(), &end);
        if(end == pos[k].c_str() || *end != '\0' || !std::isfinite(v) || v < 0) {
            if(myrank == 0) {
                fmt::print("SIGMA_{} = '{}' is not a number >= 0\n\n", k + 1, pos[k]);
                usage(argv[0]);
            }
            mpi::finalize();
            return 1;
        }
        opt.sigma[k] = v;
    }

    // comma-separated kernel names, empty entries and repeats dropped
    std::vector<std::string> names;
    {
        const std::string &s = pos[3];
        size_t b = 0;
        while(b <= s.size()) {
            size_t e = s.find(',', b);
            if(e == std::string::npos) e = s.size();
            std::string n = s.substr(b, e - b);
            if(!n.empty() && std::find(names.begin(), names.end(), n) == names.end()) {
                names.push_back(n);
            }
            b = e + 1;
        }
    }
    if(names.empty()) {
        if(myrank == 0) {
            fmt::print("KERNEL_NAMES is empty\n\n");
            usage(argv[0]);
        }
        mpi::finalize();
        return 1;
    }

    // --spherical is mandatory in a WSEM_USE_CURVSYS build
    {
        const std::string err = ps::check_options(opt);
        if(!err.empty()) mpi::abort(err + "\n");
    }

    {
        wsem::gpu::initialize(gpu_mode);
        wsem::libgll::initialize();

        const auto tstart = std::chrono::steady_clock::now();
        wsem::Mesh mesh;
        mesh.read();
        mesh.to_device();

        ps::run(mesh, opt, names, pos[4], pos[5]);

        if(myrank == 0) {
            const float t = std::chrono::duration<float>(std::chrono::steady_clock::now() - tstart).count();
            fmt::print("time elapsed = {}\n", t);
        }
    }

    mpi::finalize();
    return 0;
}
