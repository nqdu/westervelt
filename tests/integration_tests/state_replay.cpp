// Compares a reconstruction run (SIMU_TYPE 'C') with the forward field it rebuilds.
// Needs a meshed model in the working directory, so it is not registered with ctest.
//
//   state_replay --solver el|ac|asi|gasi|tasi --simu F [--gpu_mode]   records the field of every step
//   state_replay --solver el|ac|asi|gasi|tasi --simu C [--gpu_mode]   compares with that record
//   state_replay --solver ... --simu F --last_only    records the last step only
//   state_replay --solver ... --simu C --trace        also prints where each step differs
//
// adjoint.save_state in config.yaml picks the mode. Only dofs of elements outside the
// PML are compared, since a backward replay does not run the PML at all: neither the
// bulk PML elements nor (asi) the fluid-solid coupling memory on PML faces. gasi also
// compares the auxiliary fluid field w (gravity enabled), tasi the temperature theta.

#include "solver/ASI/ASI.hpp"
#include "solver/GASI/GASI.hpp"
#include "solver/TASI/TASI.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/io/IO.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/gpu/gpu.hpp"

#include <fmt/base.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace wsem = WaveSem3D;
namespace mpi = wsem::mpi;
using wsem::Real;

namespace {

// one field of one physics, and the dofs of it that have to match
struct Field {
    std::string name;
    Real *host = nullptr;
    size_t n = 0;
    std::vector<size_t> mask;
    std::function<void()> to_host;
    FILE *fp = nullptr;
    std::vector<Real> ref;
    double peak = 0, worst = 0;
    int worst_f = -1;
    std::vector<uint8_t> inner;   // per value: on abs_inner
    std::vector<Real> xyz;        // per value: coordinates, for --trace
    int ncomp = 1;
};

std::vector<size_t> physical_dofs(const wsem::Mesh &mesh, wsem::View<const int,2> h_conn,
                                  int nspec, int offset, int ncomp, size_t ndof)
{
    std::vector<uint8_t> mark(ndof, 0);
    for(int ispec = 0; ispec < nspec; ++ispec) {
        if(mesh.is_abs[ispec + offset]) continue;
        for(int k = 0; k < wsem::constants::NGLLEM; ++k) {
            mark[h_conn(ispec, k)] = 1;
        }
    }
    std::vector<size_t> dofs;
    for(size_t i = 0; i < ndof; ++i) {
        if(!mark[i]) continue;
        for(int c = 0; c < ncomp; ++c) dofs.push_back(i * ncomp + c);
    }
    return dofs;
}

void locate(Field &f, const wsem::Mesh &mesh, wsem::View<const int,2> h_conn,
            int nspec, int offset, int ncomp, size_t ndof)
{
    f.ncomp = ncomp;
    f.inner.assign(ndof, 0);
    f.xyz.assign(ndof * 3, 0);
    for(int ispec = 0; ispec < nspec; ++ispec) {
        for(int k = 0; k < wsem::constants::NGLLEM; ++k) {
            const int ig = mesh.conn(ispec + offset, k);
            for(int d = 0; d < 3; ++d) f.xyz[h_conn(ispec, k) * 3 + d] = mesh.globcoord(ig, d);
        }
    }
    if(!mesh.ENABLE_PML) return;
    const auto &bdry = mesh.boundary_nodes.at("abs_inner");
    for(int i = 0; i < bdry.npts; ++i) {
        const int ispec = bdry.nodes_id(i, 0) - offset;
        if(ispec >= 0 && ispec < nspec) f.inner[h_conn(ispec, bdry.nodes_id(i, 1))] = 1;
    }
}

Field elastic_field(const wsem::Mesh &mesh, wsem::ElasticSolver &el)
{
    Field f;
    f.name = "displ";
    f.host = el.h_displ.data_handle();
    f.n = el.displ.size();
    const int offset = mesh.elem_offset[static_cast<int>(wsem::MaterialType::SOLID)];
    f.mask = physical_dofs(mesh, el.h_conn, el.nspec, offset, wsem::constants::NDIM, el.ndof);
    f.to_host = [&el]() { wsem::detail::deep_copy(el.h_displ, el.displ); };
    locate(f, mesh, el.h_conn, el.nspec, offset, wsem::constants::NDIM, el.ndof);
    return f;
}

Field acoustic_field(const wsem::Mesh &mesh, wsem::AcousticSolver &ac)
{
    Field f;
    f.name = "chi";
    f.host = ac.h_chi.data_handle();
    f.n = ac.chi.size();
    const int offset = mesh.elem_offset[static_cast<int>(wsem::MaterialType::FLUID)];
    f.mask = physical_dofs(mesh, ac.h_conn, ac.nspec, offset, 1, ac.ndof);
    f.to_host = [&ac]() { wsem::detail::deep_copy(ac.h_chi, ac.chi); };
    locate(f, mesh, ac.h_conn, ac.nspec, offset, 1, ac.ndof);
    return f;
}

// a device field with no host mirror of its own: the Field keeps one
Field mirrored_field(const std::string &name, Real *device, size_t n, std::vector<size_t> mask)
{
    Field f;
    auto host = std::make_shared<std::vector<Real>>(n);
    f.name = name;
    f.host = host->data();
    f.n = n;
    f.mask = std::move(mask);
    f.to_host = [host, device, n]() {
        wsem::detail::deep_copy(wsem::View<Real,1>(host->data(), n), wsem::View<const Real,1>(device, n));
    };
    f.inner.assign(n, 0);
    f.xyz.assign(n * 3, 0);
    return f;
}

// GASI's auxiliary fluid field w, shape(ndof_ac, NDIM), outside the PML
Field gasi_w_field(const wsem::Mesh &mesh, wsem::GASISolver &s)
{
    auto &ac = *s.acsol;
    const int offset = mesh.elem_offset[static_cast<int>(wsem::MaterialType::FLUID)];
    return mirrored_field("w", s.w.data_handle(), s.w.size(),
                          physical_dofs(mesh, ac.h_conn, ac.nspec, offset, wsem::constants::NDIM, ac.ndof));
}

// the temperature, every dof: TASI runs without a PML
Field theta_field(wsem::HeatSolver &ht)
{
    std::vector<size_t> all(ht.theta.size());
    for(size_t i = 0; i < all.size(); ++i) all[i] = i;
    return mirrored_field("theta", ht.theta.data_handle(), ht.theta.size(), std::move(all));
}

void open_record(Field &f, char simu)
{
    const std::string file = "OUTPUT_FILES/replay_" + f.name + ".rank." + mpi::rankstr();
    f.fp = std::fopen(file.c_str(), simu == 'F' ? "wb" : "rb");
    if(f.fp == nullptr) mpi::abort("state_replay: cannot open " + file + "\n");
    f.ref.resize(f.n);
}

// the record of forward step f, -1 being the state at rest before the first step
void compare(Field &f, int fstep, bool trace)
{
    if(fstep < 0) {
        std::fill(f.ref.begin(), f.ref.end(), Real(0));
    }
    else {
        std::fseek(f.fp, static_cast<long>(fstep) * f.n * sizeof(Real), SEEK_SET);
        if(std::fread(f.ref.data(), sizeof(Real), f.n, f.fp) != f.n) {
            mpi::abort("state_replay: short record for " + f.name + "\n");
        }
    }

    f.to_host();
    double step_worst = 0, step_peak = 0, inner_peak = 0;
    size_t step_i = 0;
    for(size_t i : f.mask) {
        const double diff_i = std::fabs(f.host[i] - f.ref[i]);
        step_peak = std::max(step_peak, static_cast<double>(std::fabs(f.ref[i])));
        if(f.inner[i / f.ncomp]) inner_peak = std::max(inner_peak, static_cast<double>(std::fabs(f.ref[i])));
        if(diff_i > step_worst) { step_worst = diff_i; step_i = i; }
    }
    if(trace && mpi::rank() == 0 && fstep % 25 == 0) {
        const size_t node = step_i / f.ncomp;
        fmt::print("TRACE {} f={} worst {:.3e} of step peak {:.3e}, abs_inner peak {:.3e}, at ({:.3f},{:.3f},{:.3f}) comp {} inner {}\n",
                   f.name, fstep, step_worst, step_peak, inner_peak, f.xyz[node*3], f.xyz[node*3+1], f.xyz[node*3+2],
                   step_i % f.ncomp, static_cast<int>(f.inner[node]));
    }
    for(size_t i : f.mask) {
        f.peak = std::max(f.peak, static_cast<double>(std::fabs(f.ref[i])));
        const double diff = std::fabs(f.host[i] - f.ref[i]);
        if(diff > f.worst) {
            f.worst = diff;
            f.worst_f = fstep;
        }
    }
}

void report(Field &f, const char *mode)
{
    double peak = 0, worst = 0;
    mpi::allreduce(&f.peak, &peak, 1, MPI_MAX);
    mpi::allreduce(&f.worst, &worst, 1, MPI_MAX);
    if(mpi::rank() == 0) {
        fmt::print("REPLAY {} {}: peak {:.6e}, worst difference {:.6e} of peak (at forward step {} on rank 0)\n",
                   mode, f.name, peak, peak > 0 ? worst / peak : 0.0, f.worst_f);
    }
}

// drive a solver through nt steps and record or compare after each of them
template<class Solver>
void run(Solver &solver, char simu, bool last_only, bool trace, std::vector<Field> &fields)
{
    const wsem::SolverConfig &param = *solver.param_;
    for(auto &f : fields) open_record(f, simu);

    const char *mode = "none";
    if(param.SAVE_STATE == wsem::CheckpointOption::SUBSAMPLE) mode = "subsample";
    if(param.SAVE_STATE == wsem::CheckpointOption::BACKWARD) mode = "backward";
    if(param.SAVE_STATE == wsem::CheckpointOption::CKPOINTING) mode = "checkpointing";

    for(int it = 0; it < param.nt; ++it) {
        solver.iterate_time(it, false);

        if(simu == 'F') {
            if(last_only && it != param.nt - 1) continue;
            for(auto &f : fields) {
                f.to_host();
                std::fwrite(f.host, sizeof(Real), f.n, f.fp);
            }
            continue;
        }

        const int fstep = param.nt - 1 - it;
        if(param.SAVE_STATE == wsem::CheckpointOption::BACKWARD) {
            // a backward step arrives at the state before forward step f
            for(auto &f : fields) compare(f, fstep - 1, trace);
        }
        else if(param.SAVE_STATE != wsem::CheckpointOption::SUBSAMPLE ||
                (fstep + 1) % param.NT_SAMP == 0) {
            // the step restores the forward field: every step, or a SUBSAMPLE sample
            for(auto &f : fields) compare(f, fstep, trace);
        }
    }

    for(auto &f : fields) {
        if(simu == 'C') report(f, mode);
        std::fclose(f.fp);
    }
}

} // namespace

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);

    bool gpu_mode = false;
    char simu = 'F';
    bool last_only = false;
    bool trace = false;
    std::string kind = "el";
    for(int i = 1; i < argc; ++i) {
        if(std::strcmp(argv[i], "--gpu_mode") == 0) gpu_mode = true;
        else if(std::strcmp(argv[i], "--last_only") == 0) last_only = true;
        else if(std::strcmp(argv[i], "--trace") == 0) trace = true;
        else if(std::strcmp(argv[i], "--simu") == 0 && i + 1 < argc) simu = argv[++i][0];
        else if(std::strcmp(argv[i], "--solver") == 0 && i + 1 < argc) kind = argv[++i];
    }

    {
        wsem::gpu::initialize(gpu_mode);
        if(mpi::rank() == 0) wsem::IO::sys_mkdir(wsem::IO::OUTPUT_DIR);
        wsem::libgll::initialize();
        if(kind == "gasi") wsem::libgrl::initialize();

        wsem::Mesh mesh;
        wsem::MaterialDatabase matdb;
        mesh.read(); mesh.to_device();
        matdb.read(); matdb.to_device();

        wsem::SolverConfig param;
        param.read();
        mpi::barrier_all();

        wsem::SeisOBS seisobs;
        seisobs.read();
        seisobs.locate(mesh, true);

        if(kind == "el") {
            wsem::ElasticSolver solver;
            solver.build(&mesh, &matdb, param);
            solver.setup_sources_receivers(seisobs);
            solver.SIMU_TYPE = simu;
            solver.initialize();
            solver.check_simu_parameters();
            std::vector<Field> fields;
            fields.push_back(elastic_field(mesh, solver));
            run(solver, simu, last_only, trace, fields);
            solver.finalize();
        }
        else if(kind == "ac") {
            wsem::AcousticSolver solver;
            solver.build(&mesh, &matdb, param);
            solver.setup_sources_receivers(seisobs);
            solver.SIMU_TYPE = simu;
            solver.initialize();
            solver.check_simu_parameters();
            std::vector<Field> fields;
            fields.push_back(acoustic_field(mesh, solver));
            run(solver, simu, last_only, trace, fields);
            solver.finalize();
        }
        else if(kind == "gasi") {
            wsem::GASISolver solver;
            solver.build(&mesh, &matdb, param);
            solver.setup_sources_receivers(seisobs);
            solver.SIMU_TYPE = simu;
            solver.initialize();
            solver.check_simu_parameters();
            std::vector<Field> fields;
            fields.reserve(3);
            fields.push_back(acoustic_field(mesh, *solver.acsol));
            fields.push_back(elastic_field(mesh, *solver.elsol));
            if(solver.w_wfio_) fields.push_back(gasi_w_field(mesh, solver));
            run(solver, simu, last_only, trace, fields);
            solver.finalize();
        }
        else if(kind == "tasi") {
            wsem::TASISolver solver;
            solver.build(&mesh, &matdb, param);
            solver.setup_sources_receivers(seisobs);
            solver.SIMU_TYPE = simu;
            solver.initialize();
            solver.check_simu_parameters();
            std::vector<Field> fields;
            fields.reserve(3);
            if(solver.acsol) fields.push_back(acoustic_field(mesh, *solver.acsol));
            fields.push_back(elastic_field(mesh, *solver.elsol));
            fields.push_back(theta_field(*solver.htsol));
            run(solver, simu, last_only, trace, fields);
            solver.finalize();
        }
        else {
            wsem::ASISolver solver;
            solver.build(&mesh, &matdb, param);
            solver.setup_sources_receivers(seisobs);
            solver.SIMU_TYPE = simu;
            solver.initialize();
            solver.check_simu_parameters();
            std::vector<Field> fields;
            fields.push_back(acoustic_field(mesh, *solver.acsol));
            fields.push_back(elastic_field(mesh, *solver.elsol));
            run(solver, simu, last_only, trace, fields);
            solver.finalize();
        }
    }

    mpi::finalize();
    return 0;
}
