#include "solver/westervelt/WesterveltSolver.hpp"
#include "share/io/IO.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace WaveSem3D
{

void WesterveltSolver::build(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in)
{
    mesh_ = mesh_in;
    mat_db_ = matdb_in;
    param_ = &param_in;

    // no solid, nothing but the fluid: refused before the wrapped solver is built,
    // whose own build() would otherwise run happily on the fluid part
    for(int t = 0; t < static_cast<int>(MaterialType::SIZE); t ++) {
        if(t == static_cast<int>(MaterialType::FLUID)) continue;
        if(mat_db_->check_material_exists(static_cast<MaterialType>(t))) {
            mpi::abort(fmt::format(
                "xwestervelt: the mesh has {} elements. The Westervelt solver is fluid-only "
                "(no fluid-solid coupling in the pressure form); use a mesh of fluid "
                "elements alone.\n", IO::material_name(t)));
        }
    }
    if(!mat_db_->check_material_exists(MaterialType::FLUID)) {
        mpi::abort("xwestervelt: the mesh has no fluid elements\n");
    }
    mat_fluid_ = dynamic_cast<const MaterialFluid*>(mat_db_->get(MaterialType::FLUID));

    acsol = std::make_unique<AcousticSolver>();
    acsol->build(mesh_, mat_db_, param_in);
    dt_ = acsol->dt_;

    scale_pressure_ = param_->SCALE_FORCE * mesh_->SCALE_LENGTH;
    scale_t_ = mesh_->SCALE_LENGTH * std::sqrt(mat_db_->SCALE_RHO / mat_db_->SCALE_MODULUS);
}

/**
 * @brief sources and receivers of the wrapped solver, with the source made plain
 *
 * f of (5) is the load itself. The acoustic solver filters a pressure source by the
 * compliance (its potential form divides the equation by M, CPML.pdf 7.4), selected
 * per event by evts_is_force == 0 in add_forward_source_visco_ac(). Marking every
 * event as unfiltered keeps its load evts_terms * S(t) -- which is what a force
 * source gets anyway, attenuating or not -- without touching the acoustic solver.
 * Nothing else reads evts_is_force: stf_window() then simply skips the G_p rows.
 */
void WesterveltSolver::setup_sources_receivers(const SeisOBS &system)
{
    acsol->setup_sources_receivers(system);
    if(acsol->nevts > 0) {
        detail::fill(acsol->evts_is_force, (uint8_t)1);
    }
    t0_ = acsol->t0_;
}

/**
 * @brief everything the meaning change (chi = p) breaks, refused up front
 */
void WesterveltSolver::check_supported_() const
{
    const SolverConfig &param = *param_;

    // The adjoint's mass (60) needs the forward pressure at EVERY adjoint step:
    // checkpointing replays it, subsample has it only every nt_dump steps, and an RK
    // stage would need it between the samples. A linear fluid needs none of it.
    if(SIMU_TYPE != 'F' && mat_fluid_->NONLINEAR) {
        if(param.SAVE_STATE == CheckpointOption::SUBSAMPLE) {
            mpi::abort("xwestervelt --adjoint: a nonlinear fluid needs the forward pressure at "
                       "every adjoint step (the mass of Westervelt.pdf (60)); "
                       "adjoint.save_state.type subsample keeps it only every nt_dump steps. "
                       "Use checkpointing\n");
        }
        if(param.TIME_SCHEME == TimeSchemeOption::RK) {
            mpi::abort("xwestervelt --adjoint: a nonlinear fluid needs time_scheme Newmark (the "
                       "mass (60) is known at the samples, not at the RK stage nodes)\n");
        }
    }
    if(param.TIME_SCHEME == TimeSchemeOption::NEWMARK_IMPLICIT) {
        mpi::abort("xwestervelt: simulation.time_scheme NewmarkImplicit is not supported; "
                   "use Newmark (explicit, the nodal solve of Westervelt.pdf (47)-(50)) or RK\n");
    }
    if(param.SAVE_STATE == CheckpointOption::BACKWARD) {
        mpi::abort("xwestervelt: adjoint.save_state.type backward cannot reconstruct a "
                   "nonlinear (or attenuating) field; use subsample or checkpointing\n");
    }

    // a wavefield-injection surface (CPML.pdf 8.17) injects a jump in the potential
    // and in its acceleration; with chi = p that would be a pressure jump, with no
    // nonlinear counterpart. Reduced: a rank owning none of its faces still aborts.
    int wd_local = acsol->bc_ptr->discontinuity_bc.is_enabled ? 1 : 0, wd = 0;
    mpi::allreduce(&wd_local, &wd, 1, MPI_MAX);
    if(wd != 0) {
        mpi::abort("xwestervelt: the mesh has a discontinuity (wavefield injection) "
                   "surface, which the Westervelt solver does not support\n");
    }

    // receivers: grad(p)/rho is not a displacement, -ddchi is not the pressure
    if(param.SAVE_SEISMO_DISPL || param.SAVE_SEISMO_VELOC || param.SAVE_SEISMO_STRAIN) {
        mpi::abort("xwestervelt: seismograms.fields may only ask for pressure (p) and "
                   "acceleration (its second time derivative, d^2p/dt^2); displacement, "
                   "velocity and strain do not exist in the pressure form\n");
    }
    if(param.SAVE_SNAPSHOT) {
        for(const auto &name : param.SNAPSHOT_FIELDS) {
            if(name != "pressure") {
                mpi::abort(fmt::format("xwestervelt: snapshot field '{}' is not available; "
                                       "only \"pressure\" (p itself) is\n", name));
            }
        }
    }
}

/**
 * @brief D_beta of Westervelt.pdf (29), with the U4 and D4 decisions of the plan
 *
 *     (D_beta)_ii = sum_e sum_q jw_q (beta / kappa0^2)(x_q) phi_i(x_q),
 *
 * lumped like the mass matrix (GLL quadrature), summed over the elements sharing a
 * node and across ranks (mesh_->synchronize, as compute_mass_matrix()). In the
 * solver's units the coefficient is beta * scale_pressure / SCALE_MODULUS / kappa0'^2
 * (plan D4): the physical term beta p^2/kappa0^2 over the pressure unit of the
 * equation, scale_pressure / SCALE_MODULUS. Absorbing elements (PML or sponge)
 * contribute nothing (D5), so the layers stay linear.
 */
void WesterveltSolver::assemble_nonlinear_mass_()
{
    using constants::NGLLEM;
    using libgll::wgll_elem;

    const int ifl = static_cast<int>(MaterialType::FLUID);
    const int nspec = acsol->nspec;
    const int offset = mesh_->elem_offset[ifl];
    const double fac = static_cast<double>(scale_pressure_) /
                       static_cast<double>(mat_db_->SCALE_MODULUS);

    std::vector<Real> temp(mesh_->ndof, (Real)0.);
    if(mat_fluid_->NONLINEAR) {
        for(int ispec = 0; ispec < nspec; ispec ++) {
            const int ielem = ispec + offset;
            if(mesh_->is_abs[ielem]) continue;
            for(int q = 0; q < NGLLEM; q ++) {
                const double beta = mat_fluid_->xbeta(ispec, q);
                if(beta == 0.) continue;
                const double kappa = mat_fluid_->xkappa(ispec, q);
                const double jw = mesh_->jacodet(ielem, q) * wgll_elem[q];
                temp[mesh_->conn(ielem, q)] += (Real)(jw * beta * fac / (kappa * kappa));
            }
        }
    }
    mesh_->synchronize(temp.data(), 1);

    const int ndof = acsol->ndof;
    std::vector<Real> h_vec(ndof, (Real)0.);
    for(int inode = 0; inode < mesh_->ndof; inode ++) {
        const int iloc = acsol->h_dof_lookup(inode);
        if(iloc >= 0) h_vec[iloc] = temp[inode];
    }
    d_nl_ = pool_.addDevice<Real>("WesterveltSolver/d_nl", ndof);
    detail::deep_copy(d_nl_, View<const Real,1>(h_vec.data(), ndof));
}

void WesterveltSolver::initialize()
{
    using namespace constants;

    if(mpi::rank() == 0) {
        fmt::print("\ninitialize Westervelt solver (pressure form, Westervelt.pdf), "
                   "nonlinear = {}, attenuation = {}{}\n",
                   mat_fluid_->NONLINEAR, mat_fluid_->ATTENUATION,
                   mat_fluid_->ATTENUATION
                       ? (mat_fluid_->att_model == FluidAttModel::POWER_LAW ? " (power law)"
                                                                           : " (constant Q)")
                       : "");
    }

    acsol->SIMU_TYPE = SIMU_TYPE;
    // the 'A' run reads the residual itself, seismograms_adj_wv.h5 (misfit.py), in
    // physical pressure per unit time; times scale_pressure * scale_t is dJ/dp per
    // unit nondimensional time, the source of the nondimensional adjoint equation
    acsol->adj_tag = IO::WESTERVELT_SUFFIX;
    acsol->adj_scale_t_power = 1;
    acsol->initialize();
    this -> check_supported_();

    this -> assemble_nonlinear_mass_();
    nfail_ = pool_.addDevice<int>("WesterveltSolver/nfail", 1);
    if(SIMU_TYPE == 'A') {
        zero_ = pool_.addDevice<Real>("WesterveltSolver/zero", acsol->ndof);
        detail::fill(zero_, 0);
    }

    // receivers of p (and Pddot), in the wrapped solver's receiver layout
    const SolverConfig &param = *param_;
    save_ptt_ = param.SAVE_SEISMO_ACCEL;
    const int nt_seismo = std::max(param.NT_SEISMO, 0);
    const int nrecvs = acsol->nrecvs;
    auto add_seismo = [&](const char *name, View<Real,3> &dev, View<Real,3> &host) {
        dev = pool_.addDevice<Real>(name, nt_seismo, nrecvs, 1);
        detail::fill(dev, 0);
        host = gpu::GPU_MODE ? pool_.addHost<Real>(std::string(name) + "_h", nt_seismo, nrecvs, 1)
                             : dev;
    };
    if(param.SAVE_SEISMO_PRESSURE) add_seismo("WesterveltSolver/seismo_p", seismo_p_, h_seismo_p_);
    if(save_ptt_) add_seismo("WesterveltSolver/seismo_ptt", seismo_ptt_, h_seismo_ptt_);

    mpi::barrier_all();
}

void WesterveltSolver::check_simu_parameters() const
{
    acsol->check_simu_parameters();

    // the largest |beta|, for the record; and the margin (26) a pressure p leaves:
    // kappa_U^-1 - 2 beta p / kappa0^2 > 0 <=> p < kappa0 / (2 beta) roughly
    double bmax = 0., kmin = std::numeric_limits<double>::max();
    for(size_t i = 0; i < mat_fluid_->xbeta.size(); i ++) {
        bmax = std::max(bmax, std::abs((double)mat_fluid_->xbeta.data_handle()[i]));
    }
    for(size_t i = 0; i < mat_fluid_->xkappa.size(); i ++) {
        kmin = std::min(kmin, (double)mat_fluid_->xkappa.data_handle()[i]);
    }
    double bmax_g = 0., kmin_g = 0.;
    mpi::allreduce(&bmax, &bmax_g, 1, MPI_MAX);
    mpi::allreduce(&kmin, &kmin_g, 1, MPI_MIN);
    if(mpi::rank() == 0) {
        fmt::print("\nWestervelt: max |beta| = {:g}", bmax_g);
        if(bmax_g > 0.) {
            fmt::print(", so the nonlinear mass stays positive up to |p| ~ "
                       "kappa0_min / (2 beta_max) = {:g} (physical units)",
                       kmin_g * mat_db_->SCALE_MODULUS / (2. * bmax_g));
        }
        fmt::print("\n");
    }
}

} // namespace WaveSem3D
