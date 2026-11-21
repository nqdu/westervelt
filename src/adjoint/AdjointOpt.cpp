#include "adjoint/AdjointOpt.hpp"
#include "adjoint/AcousticKernel.hpp"
#include "adjoint/BoundaryKernel.hpp"
#include "adjoint/ElasticKernel.hpp"
#include "adjoint/GASIKernel.hpp"
#include "adjoint/ThermalKernel.hpp"
#include "adjoint/WesterveltKernel.hpp"
#include "solver/ASI/ASI.hpp"
#include "solver/GASI/GASI.hpp"
#include "solver/TASI/TASI.hpp"
#include "solver/westervelt/WesterveltSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/base.h>

#include <chrono>

namespace WaveSem3D
{

namespace {

const MaterialSolid &solid_of(const MaterialDatabase &matdb)
{
    return *static_cast<const MaterialSolid*>(matdb.get(MaterialType::SOLID));
}

const MaterialFluid &fluid_of(const MaterialDatabase &matdb)
{
    return *static_cast<const MaterialFluid*>(matdb.get(MaterialType::FLUID));
}

// the coupling surface `name`, or nullptr when the mesh has none
const CouplingFaces *surface(const Mesh &mesh, const std::string &name)
{
    auto it = mesh.coupling_surfaces.find(name);
    return it == mesh.coupling_surfaces.end() ? nullptr : &it->second;
}

} // namespace

void AdjointTraits<ElasticSolver>::collect(
    ElasticSolver &b, ElasticSolver &a, const Mesh &mesh, const MaterialDatabase &matdb,
    const SolverConfig &param, std::vector<std::unique_ptr<PhysicsKernel>> &out)
{
    auto el = std::make_unique<ElasticKernel>(b, a, mesh, solid_of(matdb));
    ElasticKernel &el_ref = *el;
    out.push_back(std::move(el));

    if(param.BOUNDARY_KERNELS) {
        if(const auto *faces = surface(mesh, IO::SOLID_SOLID)) {
            out.push_back(std::make_unique<SolidSolidBoundaryKernel>(el_ref, *faces, mesh));
        }
    }
}

void AdjointTraits<AcousticSolver>::collect(
    AcousticSolver &b, AcousticSolver &a, const Mesh &mesh, const MaterialDatabase &matdb,
    const SolverConfig &param, std::vector<std::unique_ptr<PhysicsKernel>> &out)
{
    // a fluid-fluid interface has no kernel formula yet, so there is no boundary
    // kernel for a fluid-only run
    out.push_back(std::make_unique<AcousticKernel>(b, a, mesh, fluid_of(matdb)));
    if(param.BOUNDARY_KERNELS && mpi::rank() == 0) {
        fmt::print("\nadjoint.boundary_kernels: the acoustic solver has no interface kernel, skipped\n");
    }
}

void AdjointTraits<ASISolver>::collect(
    ASISolver &b, ASISolver &a, const Mesh &mesh, const MaterialDatabase &matdb,
    const SolverConfig &param, std::vector<std::unique_ptr<PhysicsKernel>> &out)
{
    auto ac = std::make_unique<AcousticKernel>(*b.acsol, *a.acsol, mesh, fluid_of(matdb));
    auto el = std::make_unique<ElasticKernel>(*b.elsol, *a.elsol, mesh, solid_of(matdb));
    AcousticKernel &ac_ref = *ac;
    ElasticKernel &el_ref = *el;
    out.push_back(std::move(ac));
    out.push_back(std::move(el));

    if(param.BOUNDARY_KERNELS) {
        if(const auto *faces = surface(mesh, IO::FLUID_SOLID)) {
            out.push_back(std::make_unique<FluidSolidBoundaryKernel>(ac_ref, el_ref, *faces, mesh));
        }
        if(const auto *faces = surface(mesh, IO::SOLID_SOLID)) {
            out.push_back(std::make_unique<SolidSolidBoundaryKernel>(el_ref, *faces, mesh));
        }
    }
}

void AdjointTraits<TASISolver>::collect(
    TASISolver &b, TASISolver &a, const Mesh &mesh, const MaterialDatabase &matdb,
    const SolverConfig &param, std::vector<std::unique_ptr<PhysicsKernel>> &out)
{
    // gamma = 3 kappa alpha is formed from the isotropic bulk modulus, so the thermal
    // part of the kappa kernel has nowhere to go in a cij parameterization
    if(solid_of(matdb).ANISOTROPY) {
        mpi::abort("TASI adjoint: an anisotropic solid is not supported, the thermal "
                   "kernels are derived for gamma = 3*kappa*alpha with an isotropic kappa\n");
    }

    // the ThermalKernel adds to the kappa kernels of the other two, so they come first
    auto el = std::make_unique<ElasticKernel>(*b.elsol, *a.elsol, mesh, solid_of(matdb));
    ElasticKernel &el_ref = *el;
    out.push_back(std::move(el));
    AcousticKernel *ac_ptr = nullptr;
    if(b.acsol) {
        auto ac = std::make_unique<AcousticKernel>(*b.acsol, *a.acsol, mesh, fluid_of(matdb));
        ac_ptr = ac.get();
        out.push_back(std::move(ac));
    }
    out.push_back(std::make_unique<ThermalKernel>(b, a, mesh, matdb, el_ref, ac_ptr));

    if(param.BOUNDARY_KERNELS && mpi::rank() == 0) {
        fmt::print("\nadjoint.boundary_kernels: no interface kernel is derived for TASI, skipped\n");
    }
}

void AdjointTraits<GASISolver>::collect(
    GASISolver &b, GASISolver &a, const Mesh &mesh, const MaterialDatabase &matdb,
    const SolverConfig &param, std::vector<std::unique_ptr<PhysicsKernel>> &out)
{
    // the density kernels need the gravity terms of Elasto_Gravity.pdf Eq. (131), so
    // GASIKernel writes both (frozen reference fields) and comes after the
    // ElasticKernel whose solid group it writes into
    auto el = std::make_unique<ElasticKernel>(*b.elsol, *a.elsol, mesh, solid_of(matdb));
    el->omit_rho();
    out.push_back(std::move(el));
    out.push_back(std::make_unique<GASIKernel>(b, a, mesh, fluid_of(matdb), solid_of(matdb),
                                                  !param.REFERENCE_FROZEN));

    if(mpi::rank() == 0) {
        fmt::print("\nGASI adjoint: density kernels {}\n", param.REFERENCE_FROZEN
                   ? "at frozen reference fields (g, H, p0)"
                   : "with the reference fields' change (g, H, p0)");
        if(param.BOUNDARY_KERNELS) {
            fmt::print("adjoint.boundary_kernels: no interface kernel is derived for GASI, skipped\n");
        }
    }
}

void AdjointTraits<WesterveltSolver>::collect(
    WesterveltSolver &b, WesterveltSolver &a, const Mesh &mesh, const MaterialDatabase &matdb,
    const SolverConfig &param, std::vector<std::unique_ptr<PhysicsKernel>> &out)
{
    // the 'A' run's mass (60) is formed from the reconstruction's pressure
    a.set_forward(&b);
    out.push_back(std::make_unique<WesterveltKernel>(b, a, mesh, fluid_of(matdb)));
    if(param.BOUNDARY_KERNELS && mpi::rank() == 0) {
        fmt::print("\nadjoint.boundary_kernels: the Westervelt solver has no interface kernel, skipped\n");
    }
}

template<class Solver>
AdjointOpt<Solver>::AdjointOpt() = default;

template<class Solver>
AdjointOpt<Solver>::~AdjointOpt() = default;

template<class Solver>
void AdjointOpt<Solver>::build(const Mesh *mesh_in, const MaterialDatabase *matdb_in,
                               const SolverConfig &param_in, const SeisOBS &seisobs)
{
    mesh_ = mesh_in;
    matdb_ = matdb_in;
    param_ = &param_in;

    sol_b = std::make_unique<Solver>();
    sol_a = std::make_unique<Solver>();
    sol_b->build(mesh_in, matdb_in, param_in);
    sol_a->build(mesh_in, matdb_in, param_in);
    sol_b->setup_sources_receivers(seisobs);
    sol_a->setup_sources_receivers(seisobs);
}

template<class Solver>
void AdjointOpt<Solver>::initialize()
{
    if(gpu::GPU_MODE && gpu::backend() == gpu::Backend::Metal) {
        mpi::abort("AdjointOpt: --adjoint is not supported on the Metal GPU backend "
                   "(forward runs only); run it without --gpu_mode\n");
    }

    // the reconstruction checks adjoint.save_state itself, see check_simu_type()
    sol_b->SIMU_TYPE = 'C';
    sol_a->SIMU_TYPE = 'A';
    sol_b->initialize();
    sol_a->initialize();
    sol_b->check_simu_parameters();
    sol_a->check_simu_parameters();

    AdjointTraits<Solver>::collect(*sol_b, *sol_a, *mesh_, *matdb_, *param_, kernels_);
    for(auto &k : kernels_) k->allocate();
}

/**
 * @brief step both solvers and accumulate the kernels
 *
 * Forward sample f = nt-1-it pairs with the adjoint field after its step it. Where the
 * reconstruction holds f (state_replay.cpp checks these): after its own step it for
 * subsample and checkpointing, BEFORE it for backward, which starts from the final
 * state f = nt-1 and steps back. Subsample restores only every NT_SAMP-th sample, and
 * each one then stands for NT_SAMP steps of the time integral.
 */
template<class Solver>
void AdjointOpt<Solver>::run()
{
    const SolverConfig &param = *param_;
    const int nt = param.nt;
    const bool backward = param.SAVE_STATE == CheckpointOption::BACKWARD;
    const bool subsample = param.SAVE_STATE == CheckpointOption::SUBSAMPLE;
    const Real dt = sol_a->dt_;   // the solver's units; finalize() converts the kernels
    const int myrank = mpi::rank();

    if(myrank == 0) {
        fmt::print("\nadjoint run: time scheme {}, nt = {}, dt = {}, {} kernel group(s)\n",
                   param.time_scheme_name(), nt, param.dt, kernels_.size());
    }
    auto start = std::chrono::steady_clock::now();

    for(int it = 0; it < nt; it ++) {
        if constexpr (AdjointStepOrder<Solver>::reconstruction_first) {
            sol_b->iterate_time(it, false);
            sol_a->iterate_time(it, false);
        }
        else {
            sol_a->iterate_time(it, false);
            if(!backward) sol_b->iterate_time(it, false);
        }

        for(auto &k : kernels_) k->observe_step();

        const int f = nt - 1 - it;
        if(!subsample || (f + 1) % param.NT_SAMP == 0) {
            const Real w = subsample ? dt * param.NT_SAMP : dt;
            for(auto &k : kernels_) k->prepare_step();
            for(auto &k : kernels_) k->accumulate(w);
        }

        // the step after f = 0 would go to the state before the forward run
        if(backward && it < nt - 1) sol_b->iterate_time(it, false);

        if(myrank == 0 && (it == 4 || (it + 1) % param.NT_CHECK == 0 || it == nt - 1)) {
            const float elapsed = std::chrono::duration<float>(
                std::chrono::steady_clock::now() - start).count();
            fmt::print("finished {} out of {}, {:.3g} s per step\n", it + 1, nt, elapsed / (it + 1));
        }
    }
}

template<class Solver>
void AdjointOpt<Solver>::finalize()
{
    // the kernels are densities in the solver's units: with lengths in units of
    // SCALE_LENGTH, dchi = sum K dlnm dV' needs K / L^3 per physical m^3. The adjoint
    // sources were brought to the solver's units on reading (adj_window_), and the
    // kernels are with respect to dimensionless ln(m), Q^-1 or a boundary
    // displacement over its area, so this is the only factor left.
    const Real L = mesh_->SCALE_LENGTH;
    const Real scale = Real(1) / (L * L * L);

    HDF5File fs;
    fs.open(IO::KERNEL_FILE, "w");
    bool has_boundary = false;
    for(auto &k : kernels_) {
        if(dynamic_cast<BoundaryKernelBase*>(k.get()) != nullptr) has_boundary = true;
    }
    if(has_boundary) fs.create_group("boundary");
    for(auto &k : kernels_) {
        k->finalize(*mesh_, scale);
        k->write(fs);
    }
    fs.close();
    if(mpi::rank() == 0) {
        fmt::print("\nkernels written to {}\n", IO::KERNEL_FILE);
    }

    sol_b->finalize();
    sol_a->finalize();
}

template class AdjointOpt<ElasticSolver>;
template class AdjointOpt<AcousticSolver>;
template class AdjointOpt<ASISolver>;
template class AdjointOpt<TASISolver>;
template class AdjointOpt<GASISolver>;
template class AdjointOpt<WesterveltSolver>;

} // namespace WaveSem3D
