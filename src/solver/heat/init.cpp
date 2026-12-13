#include "solver/heat/HeatSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/IO.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"

#include <filesystem>
#include <stdexcept>
#include <vector>

namespace WaveSem3D
{

void HeatSolver::build(const Mesh *mesh_in, const MaterialDatabase *matdb_in,
                       const SolverConfig &param_in)
{
    mesh_ = mesh_in;
    mat_db_ = matdb_in;
    param_ = &param_in;
    dt_ = param_->dt;
    nstep = param_->nt;

    // copy variables from mesh
    nelmnts = mesh_->nelmnts;
    ndof = mesh_->ndof;
    conn = mesh_->d_conn.extent(0) > 0 ? mesh_->d_conn : mesh_->conn;

    // build halo for heat equation
    halo_ptr_ = std::make_unique<PhysicsHalo>();
    halo_ptr_->build(
        1, // ndim
        mesh_->num_nbrs,
        nullptr, // ig2local is not needed for heat equation
        mesh_->nbr_ranks.data(),
        mesh_->nbr_ptr.data(),
        mesh_->nbr_indices.data()
    );

    // Which regions the heat operator runs over. The mask is carried on the heat
    // material rather than re-read from config, so the solver cannot disagree
    // with the regions the database was actually interpolated for; a region the
    // local mesh does not have is masked off too.
    if(!mat_db_->has_heat_material()) {
        throw std::runtime_error("HeatSolver::build: MaterialHeat is required, "
                                 "set heat.materials in config.yaml");
    }
    const auto &phys_mask = mat_db_->heat()->phys_mask;
    int nphys = static_cast<int>(MaterialType::SIZE);
    for(int iph=0;iph<nphys;iph++) {
        enable_phys[iph] = phys_mask[iph] && mesh_->has_material[iph];
    }


    // build sparse matrix operator for heat equation
    spmat_ptr_ = std::make_unique<SpMatOpHeat>(*mesh_, *mat_db_);
}


void HeatSolver::initialize()
{
    if(gpu::GPU_MODE && gpu::backend() == gpu::Backend::Metal) {
        mpi::abort("HeatSolver: not supported on the Metal GPU backend (implicit, "
                   "double-precision Krylov step); run without --gpu_mode\n");
    }
    if(mesh_ == nullptr || mat_db_ == nullptr) {
        throw std::runtime_error("HeatSolver::initialize: build() must be called first");
    }
    if(!mat_db_->has_heat_material()) {
        throw std::runtime_error("HeatSolver::initialize: MaterialHeat is required");
    }
    // SIMU_TYPE 'C' only as part of TASISolver, which saves and restores theta
    // itself: this solver keeps no state file of its own
    // its own time loop and state, no restart files yet
    if(param_->it_begin > 0 || param_->SAVE_RESTART) {
        throw std::runtime_error("HeatSolver::initialize: simulation.it_begin and "
                                 "save_restart are not supported");
    }

    if(theta.extent(0) != static_cast<size_t>(ndof)) {
        theta = pool_.addDevice<Real>("HeatSolver/theta", ndof);
        detail::fill(theta, 0.0);
    }
    if(force_.extent(0) != static_cast<size_t>(ndof)) {
        force_ = pool_.addDevice<Real>("HeatSolver/force", ndof);
    }
    if(rhs_.extent(0) != static_cast<size_t>(ndof)) {
        rhs_ = pool_.addDevice<Real>("HeatSolver/rhs", ndof);
    }

    if(use_boundary_conditions && std::filesystem::exists(IO::CONFIG_PAR_FILE)) {
        bc_ptr_ = std::make_unique<BCManager>();
        // 'C' replays forward in time (TASISolver), so it reads its boundary data
        // like a forward run; 'A' drops the Dirichlet values and the Neumann flux
        bc_ptr_->initialize(*mesh_, *param_, PHYSICS_ID_GLOBAL,
                            SIMU_TYPE == 'A' ? 'A' : 'F', 1, enable_phys.data());
        bc_ptr_->prepare_arrays(mesh_->conn);
    }

    if(SIMU_TYPE == 'A') this->read_adjoint_sources_();

    initialize_mass_matrix_();
    spmat_ptr_->initialize(dt_, rmass_, enable_phys.data(), halo_ptr_.get(),
                           conn, bc_ptr_.get());
}

void HeatSolver::
initialize_mass_matrix_() {
    // initialize the mass matrix for heat equation
    if(pool_.containsDevice("HeatSolver/rmass") == false) {
        rmass_ = pool_.addDevice<Real>("HeatSolver/rmass", ndof);
    } else {
        rmass_ = pool_.getDevice<Real>("HeatSolver/rmass", ndof);
    }

    // compute mass matrix
    std::vector<Real> h_rmass_vec(ndof, 0);
    auto h_rmass = View(h_rmass_vec.data(), ndof);
    auto db_heat_ = mat_db_->heat();
    const int nphys = static_cast<int>(MaterialType::SIZE);
    for(int iph = 0; iph < nphys; iph++) {
        if(enable_phys[iph] == 0) {
            continue;
        }
        const auto &batch = mesh_->material_batches[iph];
        const int istart = batch.start_index;
        const int nspec_used = batch.cnt_reg_mpi + batch.cnt_pml_mpi +
                               batch.cnt_reg_inner + batch.cnt_pml_inner;
        // C_i = int rho*cv N_i dV = sum_q rho*cv(q) * w_q * J_q, the same
        // quadrature the wave solvers use in compute_mass_matrix().
        //
        // NOTE mesh_->conn, not the member conn: in GPU mode the latter is
        // mesh_->d_conn, a device pointer with a different (padded) stride, and
        // this assembly runs on the host.
        for(int ispec = istart; ispec < istart + nspec_used; ispec++) {
            for(int igll=0;igll<constants::NGLLEM;igll++) {
                int inode = mesh_->conn(ispec,igll);
                const Real jw = mesh_->jacodet(ispec,igll) * libgll::wgll_elem[igll];
                h_rmass[inode] += jw * db_heat_->Cvxrho(ispec,igll);
            }
        }
    }

    // sync across MPI ranks
    mesh_->synchronize(h_rmass.data_handle(),1);

    // copy to device if needed
    detail::deep_copy(rmass_, h_rmass);

    // compute inverse mass matrix
    for(int i=0;i<ndof;i++) {
        h_rmass(i) = h_rmass(i) > 0.0 ? 1.0 / h_rmass(i) : 0.0;
    }
    if(pool_.containsDevice("HeatSolver/rmassinv") == false) {
        rmassinv_ = pool_.addDevice<Real>("HeatSolver/rmassinv", ndof);
    } else {
        rmassinv_ = pool_.getDevice<Real>("HeatSolver/rmassinv", ndof);
    }
    detail::deep_copy(rmassinv_, h_rmass);
}

} // namespace WaveSem3D
namespace WaveSem3D
{

void HeatSolver::setup_sources_receivers(const SeisOBS &system)
{
    using namespace constants;

    if(mesh_ == nullptr) {
        throw std::runtime_error("HeatSolver::setup_sources_receivers requires build() first");
    }

    const int nphys = static_cast<int>(MaterialType::SIZE);
    int total_nevts = 0;
    for(int iph = 0; iph < nphys; ++iph) {
        if(enable_phys[iph] == 0) continue;
        total_nevts += system.get_local_evts_count(*mesh_, iph, true);
    }

    nevts = total_nevts;

    std::vector<int> h_evts_elemnts_vec(nevts);
    std::vector<Real> h_evts_terms_vec(static_cast<size_t>(nevts) * NGLLEM, 0.0);
    std::vector<Real> h_stf_func_vec(static_cast<size_t>(nevts) * nstep, 0.0);
    auto h_evts_elemnts = View(h_evts_elemnts_vec.data(), nevts);
    auto h_evts_terms = View(h_evts_terms_vec.data(), nevts, 1, NGLLEM);
    auto h_stf_func = View(h_stf_func_vec.data(), nevts, 1, nstep);

    // the reference time over every source of the run, the same on every rank
    t0_ = system.get_stf_t0();
    if(system.use_external_stf() && system.get_external_stf_nt() < nstep - 1) {
        throw std::runtime_error("HeatSolver::setup_sources_receivers: source.stf_file is "
                                 "shorter than the run");
    }

    int iev_offset = 0;
    for(int iph = 0; iph < nphys; ++iph) {
        if(enable_phys[iph] == 0) continue;

        // NOT skipped when nmat == 0. locate_sources_in_material() is COLLECTIVE
        // -- it reduces the used-source count and serializes its per-rank report
        // behind one barrier per rank -- and so is get_stf_window() for an external
        // stf file. A rank that owns no source in this region must still enter all
        // of that, or the ranks desynchronize and the run deadlocks.
        // (Elastic/AcousticSolver call it unconditionally for the same reason.)
        // With nmat == 0 every view below is zero-length and the routines simply
        // contribute nothing but their collectives.
        const int nmat = system.get_local_evts_count(*mesh_, iph, true);

        std::vector<int> mat_elem_vec(nmat);
        std::vector<Real> mat_terms_vec(static_cast<size_t>(nmat) * NDIM * NGLLEM, 0.0);
        std::vector<Real> mat_stf_vec(static_cast<size_t>(nmat) * NDIM * nstep, 0.0);
        auto mat_elem = View(mat_elem_vec.data(), nmat);
        auto mat_terms = View(mat_terms_vec.data(), nmat, NDIM, NGLLEM);
        auto mat_stf = View(mat_stf_vec.data(), nmat, NDIM, nstep);

        int found = system.locate_sources_in_material(
            *mesh_, iph, mat_elem, mat_terms, true);
        if(found != nmat) {
            throw std::runtime_error("HeatSolver::setup_sources_receivers: source count mismatch");
        }
        // the heat solver keeps the whole run's table, samples 0 .. nstep-1
        system.get_stf_window(*mesh_, iph, dt_, t0_, 0, nstep, mat_stf, true);

        const int elem_offset = mesh_->elem_offset[iph];
        for(int iev = 0; iev < nmat; ++iev) {
            const int out = iev_offset + iev;
            h_evts_elemnts(out) = mat_elem(iev) + elem_offset;
            for(int it = 0; it < nstep; ++it) {
                h_stf_func(out, 0, it) = mat_stf(iev, 0, it);
            }
            for(int igll = 0; igll < NGLLEM; ++igll) {
                h_evts_terms(out, 0, igll) = mat_terms(iev, 0, igll);
            }
        }
        iev_offset += nmat;
    }

    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }
    evts_elemnts = pool_.addDevice<int>("HeatSolver/evts_elemnts", nevts);
    evts_terms = pool_.addDevice<Real>("HeatSolver/evts_terms", nevts, 1, N);
    stf_func = pool_.addDevice<Real>("HeatSolver/stf_func", nevts, 1, nstep);
    detail::fill(evts_terms, 0.0);
    detail::deep_copy(evts_elemnts, h_evts_elemnts);
    detail::deep_copy2D(evts_terms, h_evts_terms);
    detail::deep_copy(stf_func, h_stf_func);

    nrecvs = 0;
    for(int iph = 0; iph < nphys; ++iph) {
        if(enable_phys[iph] == 0) continue;
        nrecvs += system.get_local_recvs_count(*mesh_, iph);
    }

    recv_names.resize(nrecvs);
    std::vector<int> h_recv_elemnts_vec(nrecvs);
    std::vector<Real> h_recv_terms_vec(static_cast<size_t>(nrecvs) * NGLLEM, 0.0);
    auto h_recv_elemnts = View(h_recv_elemnts_vec.data(), nrecvs);
    auto h_recv_terms = View(h_recv_terms_vec.data(), nrecvs, NGLLEM);

    int irecv_offset = 0;
    for(int iph = 0; iph < nphys; ++iph) {
        if(enable_phys[iph] == 0) continue;

        // unconditional for the same reason as the source loop above:
        // locate_receivers_in_material() is collective
        const int nmat = system.get_local_recvs_count(*mesh_, iph);

        std::vector<int> mat_recv_elem_vec(nmat);
        std::vector<double> mat_recv_locs_vec(static_cast<size_t>(nmat) * NDIM, 0.0);
        std::vector<Real> mat_recv_terms_vec(static_cast<size_t>(nmat) * NGLLEM, 0.0);
        std::vector<std::string> mat_recv_names(nmat);
        auto mat_recv_elem = View(mat_recv_elem_vec.data(), nmat);
        auto mat_recv_locs = View(mat_recv_locs_vec.data(), nmat, NDIM);
        auto mat_recv_terms = View(mat_recv_terms_vec.data(), nmat, NGLLEM);

        int found = system.locate_receivers_in_material(
            *mesh_, iph, mat_recv_elem, mat_recv_names, mat_recv_locs, mat_recv_terms);
        if(found != nmat) {
            throw std::runtime_error("HeatSolver::setup_sources_receivers: receiver count mismatch");
        }

        const int elem_offset = mesh_->elem_offset[iph];
        for(int ir = 0; ir < nmat; ++ir) {
            const int out = irecv_offset + ir;
            h_recv_elemnts(out) = mat_recv_elem(ir) + elem_offset;
            recv_names[out] = mat_recv_names[ir];
            for(int igll = 0; igll < NGLLEM; ++igll) {
                h_recv_terms(out, igll) = mat_recv_terms(ir, igll);
            }
        }
        irecv_offset += nmat;
    }

    recv_elemnts = pool_.addDevice<int>("HeatSolver/recv_elemnts", nrecvs);
    recv_terms = pool_.addDevice<Real>("HeatSolver/recv_terms", nrecvs, N);
    seismo_theta = pool_.addDevice<Real>("HeatSolver/seismo_theta", nstep, nrecvs, 1);
    detail::fill(recv_terms, 0.0);
    detail::fill(seismo_theta, 0.0);
    detail::deep_copy(recv_elemnts, h_recv_elemnts);
    detail::deep_copy2D(recv_terms, h_recv_terms);
}

} // namespace WaveSem3D
