#include "solver/TASI/TASI.hpp"

#include "kernels/spmat_blas.hpp"
#include "share/gpu/gpu.hpp"
#include "share/misc/scaling.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"

#include <fmt/base.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace WaveSem3D
{

namespace {

/**
 * @brief lumped mass sum_q w_q J_q density_q, in the sub-solver's own numbering
 *
 * Assembled through the solver's connectivity, then summed across ranks through
 * its halo -- the same two steps its force kernels take.
 *
 * The quadrature is done on the HOST -- mesh.jacodet and the material arrays are
 * host arrays -- so it takes the solver's HOST connectivity and accumulates into
 * a host scratch vector, then copies the result into `out`. `out` comes from
 * pool_.addDevice, so under gpu_mode it is device memory: writing it directly
 * from this loop segfaults, and so does reading the device `conn`. The halo
 * exchange runs afterwards, on `out` itself, because PhysicsHalo packs on
 * whichever side the field lives.
 *
 * @param density  material array, shape(nspec, NGLLEM), material-local ispec
 * @param h_conn   the solver's HOST connectivity, shape(nspec, NGLLEM)
 * @param istart   mesh element the region starts at
 * @param halo     the solver's halo; may be null
 * @param out      shape(ndof_local * ncomp), zeroed here; device under gpu_mode
 */
void lumped_mass(const Mesh &mesh, View<const Real,2> density, View<const int,2> h_conn,
                 int istart, int nspec, PhysicsHalo *halo, int ncomp, View<Real,1> out)
{
    using namespace constants;

    const int64_t nout = (int64_t)out.extent(0);
    const int64_t ndof = nout / ncomp;
    std::vector<Real> acc((size_t)nout, Real(0));
    for(int ispec = 0; ispec < nspec; ++ispec) {
        const int ielem = ispec + istart;
        for(int q = 0; q < NGLLEM; ++q) {
            const int64_t id = h_conn(ispec, q);
            const Real v = mesh.jacodet(ielem, q) * libgll::wgll_elem[q] * density(ispec, q);
            for(int c = 0; c < ncomp; ++c) acc[(size_t)(id * ncomp + c)] += v;
        }
    }
    detail::deep_copy(out, View<const Real,1>(acc.data(), nout));
    if(halo != nullptr) halo->sync_data(View<Real,2>(out.data_handle(), ndof, ncomp));
}

} // namespace


void TASISolver::build(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in)
{
    mesh_ = mesh_in;
    mat_db_ = matdb_in;

    // ---- the restrictions, all up front ------------------------------------
    // Each of these would otherwise show up much later as a wrong answer rather
    // than as a failure: an operator that quietly drops the PML elements, a
    // Krylov solve that marches attenuation memory variables on its own search
    // directions, or an explicit scheme's dt used for an implicit step.
    if(param_in.TIME_SCHEME != TimeSchemeOption::NEWMARK_IMPLICIT) {
        throw std::runtime_error(
            "TASISolver error: simulation.time_scheme is \"" +
            param_in.time_scheme_name() + "\", but the TASI system of heat.pdf (43) "
            "is solved implicitly. Set time_scheme: \"NewmarkImplicit\".");
    }
    if(mesh_->ENABLE_PML || mesh_->ENABLE_SPONGE) {
        throw std::runtime_error(
            "TASISolver error: the mesh has an absorbing layer. The PML force kernels "
            "advance memory variables as they form the stress, so they cannot be "
            "applied from inside a Krylov solve. Re-mesh with abc_type \"None\".");
    }

    if(!mat_db_->check_material_exists(MaterialType::SOLID)) {
        throw std::runtime_error(
            "TASISolver error: no solid region. The thermoelastic coupling of "
            "heat.pdf (32) lives in the solid; check materials.domain in config.yaml.");
    }
    mat_solid_ = dynamic_cast<const MaterialSolid*>(mat_db_->get(MaterialType::SOLID));
    mat_heat_  = mat_db_->heat();
    if(mat_heat_ == nullptr) {
        throw std::runtime_error(
            "TASISolver error: the database carries no heat model. Give every region "
            "heat.materials selects a `heat` entry in config.yaml, and rebuild the "
            "database.");
    }
    if(mat_solid_->ATTENUATION) {
        throw std::runtime_error(
            "TASISolver error: the solid attenuates. The viscoelastic law advances its "
            "memory variables while forming the stress, so it cannot be applied from "
            "inside a Krylov solve. See SpMatOpElasticBlock.");
    }

    const bool has_fluid = mat_db_->check_material_exists(MaterialType::FLUID);
    if(has_fluid) {
        mat_fluid_ = dynamic_cast<const MaterialFluid*>(mat_db_->get(MaterialType::FLUID));
        if(mat_fluid_->ATTENUATION) {
            throw std::runtime_error(
                "TASISolver error: the fluid attenuates; same restriction as the solid.");
        }
    }

    MaterialScaling units = read_scaling_from_config();
    units.density = mat_db_->SCALE_RHO;
    units.modulus = mat_db_->SCALE_MODULUS;
    units.force = param_in.SCALE_FORCE;
    check_heat_units(units, mesh_->SCALE_LENGTH, true, "TASISolver");

    // ---- sub-solvers --------------------------------------------------------
    elsol = std::make_unique<ElasticSolver>();
    elsol->build(mesh_, mat_db_, param_in);

    htsol = std::make_unique<HeatSolver>();
    htsol->build(mesh_, mat_db_, param_in);

    if(has_fluid) {
        acsol = std::make_unique<AcousticSolver>();
        acsol->build(mesh_, mat_db_, param_in);
    }
    param_ = &param_in;
    dt_ = elsol->dt_;

    // ---- element ranges -----------------------------------------------------
    // Only the REGULAR elements, and with no absorbing layer they are all of
    // them and they are contiguous -- which is what the diagonal blocks assume
    // when they split [0, nspec_mpi) from [nspec_mpi, nspec).
    const auto &bs = mesh_->material_batches[(int)MaterialType::SOLID];
    offset_el_    = bs.start_index;
    nspec_el_mpi_ = bs.cnt_reg_mpi;
    nspec_el_     = bs.cnt_reg_mpi + bs.cnt_reg_inner;

    if(has_fluid) {
        const auto &bf = mesh_->material_batches[(int)MaterialType::FLUID];
        offset_ac_    = bf.start_index;
        nspec_ac_mpi_ = bf.cnt_reg_mpi;
        nspec_ac_     = bf.cnt_reg_mpi + bf.cnt_reg_inner;
    }
}

TASISolver::TASISolver(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in)
{
    this->build(mesh_in, matdb_in, param_in);
}


void TASISolver::build_masses_()
{
    using namespace constants;

    mass_u_ = pool_.addDevice<Real>("TASISolver/mass_u", elsol->ndof, NDIM);
    lumped_mass(*mesh_, mat_solid_->xrho, elsol->h_conn, offset_el_, nspec_el_,
                elsol->halo_ptr.get(), NDIM,
                View<Real,1>(mass_u_.data_handle(), (int64_t)elsol->ndof * NDIM));

    if(acsol) {
        // M_chichi is the kappa^-1-weighted mass of heat.pdf (31), not the
        // rho-weighted one -- the fluid unknown is the potential, not a
        // displacement.
        std::vector<Real> inv_kappa((size_t)nspec_ac_ * NGLLEM);
        for(int i = 0; i < nspec_ac_; ++i) {
            for(int q = 0; q < NGLLEM; ++q) {
                inv_kappa[(size_t)i * NGLLEM + q] = Real(1) / mat_fluid_->xkappa(i, q);
            }
        }
        mass_x_ = pool_.addDevice<Real>("TASISolver/mass_x", acsol->ndof);
        lumped_mass(*mesh_, View<const Real,2>(inv_kappa.data(), nspec_ac_, NGLLEM),
                    acsol->h_conn, offset_ac_, nspec_ac_, acsol->halo_ptr.get(), 1, mass_x_);
    }
}


/**
 * @brief the heat capacity C^ of heat.pdf (34)
 *
 * The heat solver's lumped capacity int h N dV plus, over the fluid elements,
 * int (gamma_f^2 T0 / kappa_f) N dV, which with gamma_f = 3 kappa_f alpha is
 * 9 alpha^2 kappa_f T0 at each point. The fluid term is accumulated element by
 * element and summed across ranks like the heat solver's own mass, so at a node
 * shared by fluid elements of different coefficients it is the assembled moment
 * of the elementwise coefficient, not a nodal value.
 */
void TASISolver::build_capacity_()
{
    using namespace constants;

    const int64_t nth = htsol->ndof;
    chat_ = pool_.addDevice<Real>("TASISolver/chat", nth);
    detail::deep_copy(chat_, htsol->mass());
    if(!acsol) return;

    std::vector<Real> acc((size_t)nth, Real(0));
    for(int ispec = 0; ispec < nspec_ac_; ++ispec) {
        const int ielem = ispec + offset_ac_;
        for(int q = 0; q < NGLLEM; ++q) {
            const Real alpha = mat_heat_->xalpha_T(ielem, q);
            const Real kappa = mat_fluid_->xkappa(ispec, q);
            // the host connectivity: htsol->conn is the device one under gpu_mode
            acc[(size_t)mesh_->conn(ielem, q)] += mesh_->jacodet(ielem, q) *
                libgll::wgll_elem[q] * 9 * alpha * alpha * kappa * T0_;
        }
    }
    mesh_->synchronize(acc.data(), 1);

    auto extra = pool_.addDevice<Real>("TASISolver/chat_fluid", nth);
    detail::deep_copy(extra, View<const Real,1>(acc.data(), nth));
    kernels::spmat_axpy(Real(1), extra, chat_, gpu::GPU_MODE);
}


void TASISolver::build_operator_()
{
    using namespace constants;

    block_u_ = std::make_unique<SpMatOpElasticBlock>(
        mesh_, mat_solid_, elsol->conn,
        mass_u_,
        offset_el_, nspec_el_mpi_, nspec_el_ - nspec_el_mpi_, nk_.a0,
        elsol->halo_ptr.get());

    if(acsol) {
        block_x_ = std::make_unique<SpMatOpAcousticBlock>(
            mesh_, mat_fluid_, acsol->conn,
            mass_x_,
            offset_ac_, nspec_ac_mpi_, nspec_ac_ - nspec_ac_mpi_, nk_.a0,
            acsol->halo_ptr.get());
    }

    block_t_ = std::make_unique<SpMatOpHeatBlock>(
        mesh_, mat_db_, htsol->enable_phys.data(), chat_, cn_.b0,
        htsol->halo());

    TASICouplingData cdata;
    cdata.mesh = mesh_;

    // The material arrays as they are: the kernels form gamma = 3*kappa*alpha
    // of heat.pdf (5) at each point. alpha_T is mesh-indexed, kappa and rho are
    // indexed by each region's own ispec. The device mirrors, like every other
    // array the kernels read.
    cdata.alpha_T      = mat_heat_->d_xalpha_T;
    cdata.kappa_solid  = mat_solid_->d_xkappa;
    cdata.solid_start     = 0;
    cdata.solid_count     = nspec_el_;
    cdata.solid_count_mpi = nspec_el_mpi_;
    cdata.solid_offset    = offset_el_;

    if(acsol) {
        cdata.fluid_start     = 0;
        cdata.fluid_count     = nspec_ac_;
        cdata.fluid_count_mpi = nspec_ac_mpi_;
        cdata.fluid_offset    = offset_ac_;
    }

    // each field's own connectivity; conn_ac stays empty without a fluid
    cdata.conn_el    = elsol->conn;
    cdata.conn_theta = htsol->conn;
    if(acsol) cdata.conn_ac = acsol->conn;

    cdata.halo_el    = elsol->halo_ptr.get();
    cdata.halo_ac    = acsol ? acsol->halo_ptr.get() : nullptr;
    cdata.halo_theta = htsol->halo();

    cdata.bc_el    = elsol->bc_ptr.get();
    cdata.bc_ac    = acsol ? acsol->bc_ptr.get() : nullptr;
    cdata.bc_theta = htsol->bc();

    // the adjoint run steps the transposed system, heat.pdf (91)-(92)
    spmat_ptr_ = std::make_unique<SpMatOpTASI>(
        block_u_.get(), block_x_.get(), block_t_.get(), cdata, nk_.a0, cn_.b0, T0_,
        SIMU_TYPE == 'A');

    prec_ptr_ = std::make_unique<BlockJacobiPrec>(
        spmat_ptr_->diagonal_blocks(), prec_rtol, prec_maxiter);
}

void TASISolver::initialize()
{
    using namespace constants;

    if(gpu::GPU_MODE && gpu::backend() == gpu::Backend::Metal) {
        mpi::abort("TASISolver: not supported on the Metal GPU backend (implicit, "
                   "double-precision Krylov step); run without --gpu_mode\n");
    }

    // the implicit step and conduction cannot be run backward in time, so a
    // reconstruction either reads the saved fields or replays from a checkpoint
    if(SIMU_TYPE == 'C' && param_->SAVE_STATE == CheckpointOption::BACKWARD) {
        mpi::abort("TASISolver: SIMU_TYPE = C with adjoint.save_state.type = backward "
                   "is not supported, use subsample or checkpointing!\n");
    }
    // its own time loop and state, no restart files yet
    if(param_->it_begin > 0 || param_->SAVE_RESTART) {
        mpi::abort("TASISolver: simulation.it_begin and save_restart are not supported.\n");
    }
    // the TASI adjoint (frechet_heat) knows the three diagonal conductivities only
    if(SIMU_TYPE == 'A' && mat_db_ != nullptr && mat_db_->has_heat_material() &&
       mat_db_->heat()->has_offdiag()) {
        mpi::abort("TASISolver: the adjoint does not support an off-diagonal "
                   "conductivity (xkappa_T_off)\n");
    }

    // the sub-solvers read their own copy
    elsol->SIMU_TYPE = SIMU_TYPE;
    htsol->SIMU_TYPE = SIMU_TYPE;
    if(acsol) {
        acsol->SIMU_TYPE = SIMU_TYPE;
        // the pressure residual itself, not its second derivative: Z carries it (85)
        acsol->adj_component = "BXR";
        acsol->adj_scale_t_power = 1;
    }
    elsol->initialize();
    htsol->initialize();
    if(acsol) acsol->initialize();

    // ---- integration constants -----------------------------------------------
    // set_params() allocates nothing: the state lives in the sub-solvers, and
    // these objects supply only the constants and the update rules.
    const Real dt = dt_;
    nk_.set_params(newmark_beta, newmark_gamma, dt);
    cn_.set_params(dt);
    T0_ = mat_heat_->T0;

    this->build_masses_();
    this->build_capacity_();
    this->build_operator_();

    // ---- work vectors -------------------------------------------------------
    const int64_t n = spmat_ptr_->ncols;
    rhs_  = pool_.addDevice<Real>("TASISolver/rhs", n);
    sol_  = pool_.addDevice<Real>("TASISolver/sol", n);
    bar_  = pool_.addDevice<Real>("TASISolver/bar", n);
    hat_  = pool_.addDevice<Real>("TASISolver/hat", n);
    detail::fill(rhs_, 0.0);
    detail::fill(sol_, 0.0);

    // Every run starts from rest at the step before sample 0, where no load acts
    // yet (the stf tables start at sample 0), so the consistent initial
    // accelerations (39) and the rate Z. = F - K Theta are all zero. The adjoint
    // starts from rest too: that is the exact transpose of a forward run from rest,
    // whatever the adjoint source's value at the end of the record.
    if(SIMU_TYPE != 'A') {
        zdot_ = pool_.addDevice<Real>("TASISolver/zdot", htsol->ndof);
        detail::fill(zdot_, 0.0);
    }
    else {
        eta_dot_ = pool_.addDevice<Real>("TASISolver/eta_dot", htsol->ndof);
        detail::fill(eta_dot_, 0.0);
        if(acsol) {
            z_      = pool_.addDevice<Real>("TASISolver/z", acsol->ndof);
            z_dot_  = pool_.addDevice<Real>("TASISolver/z_dot", acsol->ndof);
            z_ddot_ = pool_.addDevice<Real>("TASISolver/z_ddot", acsol->ndof);
            detail::fill(z_, 0.0);
            detail::fill(z_dot_, 0.0);
            detail::fill(z_ddot_, 0.0);
        }
    }

    this->open_state_();
}


/**
 * @brief report the resolution of the coupled problem
 *
 * Unlike the explicit solvers there is no stability limit to check -- the
 * average-acceleration Newmark step and Crank-Nicolson are both unconditionally
 * stable -- so everything here is about ACCURACY: dt against the wave period the
 * mesh can resolve, and dt against the diffusion time of one GLL cell. The heat
 * solver already reports the second, so this adds the first and then defers.
 */
void TASISolver::check_simu_parameters()
{
    Real dmax, dmin, elsize_min, elsize_max;
    mesh_->check_distance(dmin, dmax);
    mesh_->check_elemsize(elsize_min, elsize_max);

    Real vmin = std::numeric_limits<Real>::max(), vmax = 0;
    {
        auto info = mat_solid_->get_info(false);
        vmin = std::min<Real>(vmin, info["min_vs"]);
        vmax = std::max<Real>(vmax, info["max_vp"]);
    }
    if(mat_fluid_ != nullptr) {
        auto info = mat_fluid_->get_info(false);
        vmin = std::min<Real>(vmin, info["min_vp"]);
        vmax = std::max<Real>(vmax, info["max_vp"]);
    }

    const SolverConfig &param = *param_;
    if(mpi::rank() == 0) {
        const double scale_t = mesh_->SCALE_LENGTH *
                               std::sqrt(mat_db_->SCALE_RHO / mat_db_->SCALE_MODULUS);

        fmt::print("\nThermo-Acoustic-Solid (TASI) Simulation Parameters Check:\n");
        fmt::print("----------------------------\n");
        fmt::print("Time step dt = {:g}\n", dt_ * scale_t);
        fmt::print("No. of time steps nt = {}\n", param.nt);
        fmt::print("Start time t0 = {:g}\n", t0_ * scale_t);

        // Newmark here is IMPLICIT and unconditionally stable, so this number does
        // not have to be below 1 -- it is reported because a CFL far above 1 means
        // the step is no longer resolving the elastic wave, whatever the solver
        // does with it.
        fmt::print("CFL  = {:g}   (accuracy only: the implicit step is "
                   "unconditionally stable)\n", vmax * dt_ / dmin);

        using constants::NGLLX;
        const double avg_size = elsize_max / (NGLLX - 1);
        const double maxf = 1.0 / (avg_size / vmin * 5) / scale_t;
        fmt::print("Maximum Frequency Resolved {:g}\n", maxf);
        const auto it = mesh_->coupling_surfaces.find(TASICouplingData::coupling_surface());
        const bool interface = acsol && it != mesh_->coupling_surfaces.end() &&
                               it->second.nfaces > 0;
        fmt::print("Coupling: solid elements {}, fluid elements {}, "
                   "interface {}\n", nspec_el_, nspec_ac_, interface ? "on" : "off");
    }

    mpi::barrier_all();

    // the diffusion number, and whether dt resolves conduction at all
    htsol->check_simu_parameters();
}

} // namespace WaveSem3D
