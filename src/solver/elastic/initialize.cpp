#include "solver/elastic/ElasticSolver.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "mesh/SeisOBS.hpp"
#include "mesh/MaterialType.hpp"
#include "share/gpu/gpu.hpp"

#include "solver/utils/memory_variables.hpp"

#include <fmt/format.h>
#include <cmath>

namespace WaveSem3D {

/**
 * @brief  build ElasticSolver class, assign pointers and copy mesh info
 * @param mesh_in Mesh class
 * @param matdb_in MaterialDatabase class
 * @param param_in Config Parameters
 */
void ElasticSolver::build(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in
)
{
    // assign pointers
    int mat_type = static_cast<int>(MaterialType::SOLID);
    mesh_ = mesh_in;
    mat_db_ = matdb_in;
    mat_solid_ = dynamic_cast<const MaterialSolid*>(matdb_in->get(MaterialType::SOLID));
    param_ = &param_in;

    // get gpu mode
    gpu_mode_ = gpu::GPU_MODE;

    // check if gpu_mode

    // copy mesh info to this class
    nspec = mesh_->elem_counts[mat_type]; // elastic elements
    auto layout = mesh_->material_batches[mat_type];
    elem_offset_ = layout.start_index;
    cnt_reg_mpi_ = layout.cnt_reg_mpi;
    cnt_pml_mpi_ = layout.cnt_pml_mpi;
    cnt_reg_inner_ = layout.cnt_reg_inner;
    cnt_pml_inner_ = layout.cnt_pml_inner;
    nspec_abs = cnt_pml_mpi_ + cnt_pml_inner_;

    // allocate space for dof_lookup and conn 
    int N = constants::NGLLEM;
    if(gpu_mode_) {
        N = gpu::NGLL3PAD;
    }
    dof_lookup = pool_.addDevice<int>("ElasticSolver/dof_lookup", mesh_->ndof);
    conn = pool_.addDevice<int>("ElasticSolver/conn", nspec, N);
    detail::fill(conn,0);
    if(gpu_mode_) {
        h_dof_lookup = pool_.addHost<int>("ElasticSolver/h_dof_lookup", mesh_->ndof);
        h_conn = pool_.addHost<int>("ElasticSolver/h_conn", nspec, constants::NGLLEM);
    }
    else {
        // do not allocate host mirror if not using GPU
        h_dof_lookup = dof_lookup;
        h_conn = conn;
    }

    // build global to local dof mapping
    ndof = mesh_->build_material_dof_table(
        mat_type,
        h_dof_lookup.data_handle()
    );
    detail::deep_copy(dof_lookup, h_dof_lookup);

    // build local connectivity
    std::vector<int> tmp;
    mesh_->build_material_connectivity(
        mat_type,
        h_dof_lookup.data_handle(),
        tmp
    );
    std::copy(tmp.begin(), tmp.end(), h_conn.data_handle());
    detail::deep_copy2D(conn, h_conn);

    // get scale factors
    SCALE_MODULUS = mat_db_->SCALE_MODULUS;
    SCALE_RHO = mat_db_->SCALE_RHO;
    
    // scale dt to dimensionless
    Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
    dt_ = param_->dt / scale_t;
}

ElasticSolver:: ElasticSolver(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in
)
{
    this->build(mesh_in, matdb_in, param_in);
}

/**
 * @brief check input parameters, including CFL and maximum frequencies
 * 
 */
void ElasticSolver::
check_simu_parameters() const
{
    // first get mesh resolution
    Real dmax,dmin;
    Real elsize_min,elsize_max;
    mesh_->check_distance(dmin,dmax);
    mesh_->check_elemsize(elsize_min,elsize_max);

    // get min velocity in the mesh
    auto info = mat_solid_->get_info(false);
    Real vmin,vmax;
    vmax = info["max_vp"];
    vmin = info["min_vs"];

    int myrank = mpi::rank();
    if(myrank == 0){
        // print simulation informations (CFL, max frequency)
        printf("\nSolid Simulation Parameters Check:\n");
        printf("----------------------------\n");

        // print dt/nt/t0 in physical unit
        double scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
        printf("Time step dt = %g\n",dt_ * scale_t);
        printf("No. of time steps nt = %d\n",param_->nt);
        printf("Start time t0 = %g\n",t0_ * scale_t);

        // compute CFL
        double cflcoef = vmax * dt_ / dmin;
        printf("CFL  = %g\n", cflcoef);

        // compute the minimum period resolved
        using constants::NGLLX;
        double avg_size = elsize_max / (NGLLX - 1);
        double pmax = avg_size / vmin * 5;
        double maxf = 1. / pmax;
        maxf /= scale_t;
        printf("Maximum Frequency Resolved %g\n",maxf);
    }

    mpi::barrier_all();
}

/**
 * @brief locate source/receivers in elastic domain and map to SEM mesh
 * 
 * @param system seismic source/receiver container
 */
void ElasticSolver:: 
setup_sources_receivers(const SeisOBS &system)
{
    if(mpi::rank() == 0) {
        fmt::print("\n");
    }
    Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
    const int mat_type = static_cast<int>(MaterialType::SOLID);

    // get local source count for the solid material
    nevts = system.get_local_evts_count(*mesh_, mat_type);

    // subslice source terms for the solid material
    std::vector<Real> h_evts_terms_vec(nevts * constants::NDIM * constants::NGLLEM);
    std::vector<int> h_evts_elemnts_vec(nevts);
    auto h_evts_terms = View(h_evts_terms_vec.data(), nevts, constants::NDIM, constants::NGLLEM);
    auto h_evts_elemnts = View(h_evts_elemnts_vec.data(), nevts);
    int nevts_bak = system.locate_sources_in_material(
        *mesh_,
        mat_type,
        h_evts_elemnts,
        h_evts_terms
    );

    // The source time functions live on the global axis of a split run, sample g at
    // t0 + g*dt from step 0, so a job with it_begin > 0 sees the same samples as one
    // straight run. The device holds one window of them, a fixed NT_STF + 2 samples
    // that system computes when the run reaches it, stf_window()
    seis_ = &system;
    t0_ = system.get_stf_t0() / scale_t;
    stf_func = pool_.addDevice<Real>("ElasticSolver/stf_func", nevts, constants::NDIM, param_->NT_STF + 2);
    h_stf_func_ = gpu_mode_ ? pool_.addHost<Real>("ElasticSolver/h_stf_func", nevts, constants::NDIM,
                                                  param_->NT_STF + 2)
                            : stf_func;

    // an external file has to cover the job, up to sample it_begin + nt (collective)
    if(system.use_external_stf() && system.get_external_stf_nt() < param_->it_begin + param_->nt) {
        mpi::abort(fmt::format("source.stf_file: {} samples, but this job runs to global step {} "
                               "and needs at least {}", system.get_external_stf_nt(),
                               param_->it_begin + param_->nt - 1, param_->it_begin + param_->nt));
    }

    // sync
    mpi::barrier_all();

    // check if (nevts_bak != nevts) {
    if(nevts_bak != nevts) {
        throw std::runtime_error("Error: nevts_bak != nevts");
    }

    // get padded size
    int N = constants::NGLLEM;
    if(gpu_mode_) {
        N = gpu::NGLL3PAD;
    }

    // copy to device
    evts_terms = pool_.addDevice<Real>("ElasticSolver/evts_terms", nevts, constants::NDIM, N);
    evts_elemnts = pool_.addDevice<int>("ElasticSolver/evts_elemnts", nevts);
    detail::fill(evts_terms, 0);
    detail::deep_copy2D(evts_terms, h_evts_terms);
    detail::deep_copy(evts_elemnts, h_evts_elemnts);

    // subslice receiver terms for the solid material
    nrecvs = system.get_local_recvs_count(*mesh_, mat_type);
    recv_names.resize(nrecvs);
    std::vector<int> h_recv_elemnts_vec(nrecvs);
    std::vector<double> h_recv_locs_vec(nrecvs * constants::NDIM);
    std::vector<Real> h_recv_terms_vec(nrecvs * constants::NGLLEM);
    auto recv_locs = View(h_recv_locs_vec.data(), nrecvs, constants::NDIM);
    auto h_recv_elemnts = View(h_recv_elemnts_vec.data(), nrecvs);
    auto h_recv_terms = View(h_recv_terms_vec.data(), nrecvs, constants::NGLLEM);
    int nrecvs_bak = system.locate_receivers_in_material(
        *mesh_,
        mat_type,
        h_recv_elemnts,
        recv_names,
        recv_locs,
        h_recv_terms
    );

    if(nrecvs_bak != nrecvs) {
        throw std::runtime_error("Error: nrecvs_bak != nrecvs");
    }
    
    // copy to device
    recv_terms = pool_.addDevice<Real>("ElasticSolver/recv_terms", nrecvs, N);
    detail::fill(recv_terms, 0);
    // recv_terms uses the padded row length N (NGLL3PAD) on device; copy as a
    // padded 2-D transfer like evts_terms above (plain deep_copy would demand
    // matching extents and fail against the packed host NGLLEM rows).
    detail::deep_copy2D(recv_terms, h_recv_terms);
    recv_elemnts = pool_.addDevice<int>("ElasticSolver/recv_elemnts", nrecvs);
    detail::deep_copy(recv_elemnts, h_recv_elemnts);


    // sync
    mpi::barrier_all();
}

/**
 * @brief Prepare checkpoint for forward/backward simulation, including creating the directory and opening the files
 */
void ElasticSolver::
prepare_checkpointing()
{
    // do nothing if no forward state is saved
    if(param_->SAVE_STATE == CheckpointOption::NONE) {
        return;
    }

    // skip for adjoint simulations, as we do not need to save wavefield
    if(SIMU_TYPE == 'A')  return;

    using namespace constants;

    // create tmp directory. The wavefield is cached on node-local disks, so
    // each node's leader must create the directory on its own local storage.
    if (mpi::rank(mpi::NODE_COMM) == 0) IO::sys_mkdir(param_->FWD_TMP_DIR);
    mpi::barrier_all();

    // create a unique ptr to WavefieldIO
    wfio_ptr = std::make_unique<WavefieldIO>();

    // open mode
    char mode = 'r';
    if(SIMU_TYPE == 'F') { // write for forward, read to reconstruct
        mode = 'w';
    }
    // `order` is the READ direction (see WavefieldIO::open); it is ignored on
    // write, and the decimated layout only accepts 'B'. Deriving it from the
    // open mode made every forward run with a decimated checkpoint abort in
    // open() with "decimated layout supports backward ('B') read only", i.e.
    // save_state subsample/checkpointing never worked at all.
    char order = 'B';

    // get no. of time steps to save
    int nstage = 1;
    if(param_->TIME_SCHEME == TimeSchemeOption::RK) { // RK scheme, we need to save 4 times more steps
        nstage = rk_ptr->nstages;
    }

    // when caching ABS field, we need to create the files
    int phys_id = static_cast<int>(MaterialType::SOLID);
    if(param_->SAVE_STATE == CheckpointOption::BACKWARD) {

        // create interfaces
        auto &bdry_inner = mesh_->boundary_nodes.at("abs_inner");
        int npts_abs_inner = 0;
        for(int ipt = 0; ipt < bdry_inner.npts; ipt ++) {
            int ielem = bdry_inner.nodes_id(ipt,0);
            int ispec = ielem - elem_offset_;
            if(ispec < 0 || ispec >= nspec) {
                continue; // not in this slice
            }
            npts_abs_inner += 1;
        }
        
        // check if npts_abs_inner is correct
        int npts_I_should = bdry_inner.node_ptr[phys_id+1] - bdry_inner.node_ptr[phys_id];
        if(npts_abs_inner != npts_I_should) {
            throw std::runtime_error(fmt::format(
                "Error: npts_abs_inner = {}, but should be {}",
                npts_abs_inner, npts_I_should
            ));
        }

        // filename. Collated layout: every step saved, read back to front.
        std::string file = param_->FWD_TMP_DIR + "abs_" + IO::PHYSICS_NAMES[phys_id] + ".bin";
        int64_t item = npts_abs_inner * 3 * constants::NDIM; // per step: displ,veloc,accel
        // forward run writes it in time order; backward run reads it back to front
        
        wfio_ptr -> open(
            item,
            file.data(),
            param_->nt * nstage,
            param_->NT_SAMP * nstage, // steps per block
            mode,
            0,   // collated
            order
        );
    }
    else if(param_->SAVE_STATE == CheckpointOption::SUBSAMPLE) {
        // initialize
        std::string file = param_->FWD_TMP_DIR + "forward_" + IO::PHYSICS_NAMES[phys_id] + ".bin";
        wfio_ptr-> open(
            ndof * NDIM,
            file.data(),
            param_->nt,
            param_->NT_SAMP,
            mode,
            1,   // decimated
            order
        );
    }
    else if(param_->SAVE_STATE == CheckpointOption::CKPOINTING) {
        // write the whole state once per segment. The buffer has to hold exactly what
        // write_checkpoint/read_checkpoint move, so take the size from the same block
        // list they walk rather than re-deriving it here.
        size_t item = 0;
        for(const auto &[ptr, len] : this->checkpoint_blocks()) item += len;
        std::string file = param_->FWD_TMP_DIR + "forward_" + IO::PHYSICS_NAMES[phys_id] + ".bin";
        // one row per segment, rounded up: WavefieldIO keeps floor(nstep/NT_SAMP)
        // records and a short last segment still needs one
        const int nstep_ckpt = (param_->nt + param_->NT_SAMP - 1) / param_->NT_SAMP * param_->NT_SAMP;
        wfio_ptr-> open(
            (int64_t)item,
            file.data(),
            nstep_ckpt,
            param_->NT_SAMP,
            mode,
            1,   // decimated
            order
        );

        // the replay of one segment
        if(SIMU_TYPE == 'C') {
            buf_ckpt = pool_.addDevice<Real>("ElasticSolver/buf_ckpt", param_->NT_SAMP, ndof * NDIM);
        }
    }
    else {
        throw std::runtime_error("Error: Unknown SAVE_STATE option");
    }
}

/**
 * @brief initialize simulation parameters, including zero out displ/veloc/accel/stress,
 *         also compute the smoothed source term, add mass matrix
 * @param mesh Mesh class
 * @param param Solver Config parameters
 */
void ElasticSolver::
initialize()
{
    // init constants
    using namespace constants;

    // hint for initialize
    if(mpi::rank() == 0){
        fmt::print("\ninitialize elastic solver, Simulation type = {}\n", SIMU_TYPE);
    }

    param_->check_simu_type(SIMU_TYPE);
    const bool backward = SIMU_TYPE == 'C' && param_->SAVE_STATE == CheckpointOption::BACKWARD;

    // the final slice holds no memory variables, and they decay in the forward run
    if(backward && mat_solid_->ATTENUATION) {
        mpi::abort("SIMU_TYPE = C with adjoint.save_state.type = backward cannot "
                   "reconstruct attenuation, use subsample or checkpointing!\n");
    }

    // prepare simulation arrays
    this -> prepare_arrays();

    // create checkpoint files if required
    this -> prepare_checkpointing();

    // the source window of the first NT_STF steps (adjoint sources for 'A')
    this -> stf_window(0);

    // read final slice if backward simulation reconstructs from the abs field
    if(backward) {
        this -> read_final_slice();
    }

    // init device data
    // this -> to_device();

    // make sure all procs get here.
    mpi::barrier_all();
}

} // namespace WaveSem3D
