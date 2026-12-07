#include "solver/acoustic/AcousticSolver.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "mesh/SeisOBS.hpp"

#include "share/gpu/gpu.hpp"

#include "solver/utils/memory_variables.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>

namespace WaveSem3D {

/**
 * @brief  build AcousticSolver class, assign pointers and copy mesh info
 * @param mesh_in Mesh class
 * @param matdb_in MaterialDatabase class
 * @param param_in Config Parameters
 */
void AcousticSolver::build(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in
)
{
    if(mesh_in == nullptr) {
        throw std::invalid_argument("AcousticSolver::build received null mesh");
    }
    if(matdb_in == nullptr) {
        throw std::invalid_argument("AcousticSolver::build received null material database");
    }

    // assign pointers
    int mat_type = static_cast<int>(MaterialType::FLUID);
    mesh_ = mesh_in;
    mat_db_ = matdb_in;
    mat_fluid_ = dynamic_cast<const MaterialFluid*>(matdb_in->get(MaterialType::FLUID));
    if(mat_fluid_ == nullptr) {
        throw std::runtime_error("AcousticSolver::build could not access fluid material properties");
    }
    param_ = &param_in;

    // copy mesh info to this class
    nspec = mesh_->elem_counts[mat_type]; // fluid elements
    auto layout = mesh_->material_batches[mat_type];
    elem_offset_ = layout.start_index;
    cnt_reg_mpi_ = layout.cnt_reg_mpi;
    cnt_pml_mpi_ = layout.cnt_pml_mpi;
    cnt_reg_inner_ = layout.cnt_reg_inner;
    cnt_pml_inner_ = layout.cnt_pml_inner;
    nspec_abs = cnt_pml_mpi_ + cnt_pml_inner_;

    // allocate space for dof_lookup and conn
    int N = constants::NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }
    dof_lookup = pool_.addDevice<int>("AcousticSolver/dof_lookup", mesh_->ndof);
    conn = pool_.addDevice<int>("AcousticSolver/conn", nspec, N);
    detail::fill(conn,0);
    if(gpu::GPU_MODE) {
        h_dof_lookup = pool_.addHost<int>("AcousticSolver/h_dof_lookup", mesh_->ndof);
        h_conn = pool_.addHost<int>("AcousticSolver/h_conn", nspec, constants::NGLLEM);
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

AcousticSolver:: AcousticSolver(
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
void AcousticSolver::
check_simu_parameters() const
{
    // first get mesh resolution
    Real dmax,dmin;
    Real elsize_min,elsize_max;
    mesh_->check_distance(dmin,dmax);
    mesh_->check_elemsize(elsize_min,elsize_max);

    // get min velocity in the mesh
    auto info = mat_fluid_->get_info(false);
    Real vmin,vmax;
    vmax = info["max_vp"];
    vmin = info["min_vp"];

    int myrank = mpi::rank();
    if(myrank == 0){
        // print simulation informations (CFL, max frequency)
        printf("\nFluid Simulation Parameters Check:\n");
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

namespace {

/**
 * @brief load vector of a single force in the fluid, the weak form of div(f delta).
 *
 * NOT a point delta -- that is the pressure source, which scatters the interpolant
 * itself. A force enters the potential formulation inside the divergence, as the F of
 * CPML.pdf (7.4): div(rho^-1 grad chi + F) with F = f delta(x - x_s). So what is
 * assembled here is
 *
 *     (div(f delta), phi_i) = -(f delta, grad phi_i) = -f . grad(phi_i)(x_s),
 *
 * one integration by parts, with the surface term dropped because the source is
 * interior. The routine evaluates that as sum_q w_q grad(l_i)(x_q) . delta(q) with
 * delta(q) = -f l_q(x_s)/w_q: the quadrature weights cancel exactly (a delta
 * integrates in physical space, so no jacobian appears either), and the GLL sum
 * reproduces -f . grad(l_i)(x_s) EXACTLY, since grad(l_i) is degree N-1 and therefore
 * lives in the interpolation space.
 *
 * The amplitude is already inside evts_terms_all: SeisOBS::add_single_force stores
 * f_idim * l_igll(x_s), so fx/fy/fz must NOT be applied again here.
 *
 * @param ispec source element (material-local), offset to convert it to a global one
 * @param ie local event index
 * @param evts_terms_all f_idim * l_igll(x_s), shape (nevts,NDIM,NGLLEM)
 * @param evts_terms output load vector, row ie written (not accumulated)
 */
void add_single_force_ac(
    int ispec, int offset, int ie,
    View<const Real,3> evts_terms_all,
    const Mesh &mesh,
    View<Real,2> evts_terms
)
{
    using libgll::wgll, libgll::hprime_wgllT;
    using namespace constants;

    // interpolated at this point
    int ielem = ispec + offset;
    double delta[NDIM][NGLLEM];

    // mapping mesh derivatives (host jacomat is packed NGLLEM in the last dim)
    const Real *xix = &mesh.jacomat(ielem,0,0,0);
    const Real *xiy = &mesh.jacomat(ielem,0,1,0);
    const Real *xiz = &mesh.jacomat(ielem,0,2,0);
    const Real *etax = &mesh.jacomat(ielem,1,0,0);
    const Real *etay = &mesh.jacomat(ielem,1,1,0);
    const Real *etaz = &mesh.jacomat(ielem,1,2,0);
    const Real *gamax = &mesh.jacomat(ielem,2,0,0);
    const Real *gamay = &mesh.jacomat(ielem,2,1,0);
    const Real *gamaz = &mesh.jacomat(ielem,2,2,0);

    // get delta function
    for(int id = 0; id < NDIM; id++) {
    for(int iz = 0; iz < NGLLZ; iz++) {
    for(int iy = 0; iy < NGLLY; iy++) {
    for(int ix = 0; ix < NGLLX; ix++) {
        const int idx = iz * NGLLSF + iy * NGLLX + ix;
        double tmp = 1. /(wgll[ix] * wgll[iy] * wgll[iz]);
        delta[id][idx] = -tmp * evts_terms_all(ie,id,idx);
    }}}}

    // compute all terms
    for(int iz = 0; iz < NGLLZ; iz++){
    for(int iy = 0; iy < NGLLY; iy++){
    for(int ix = 0; ix < NGLLX; ix++){
        int igll3 = iz * NGLLSF + iy * NGLLX + ix;
        double tempx{},tempy{},tempz{};
        double wgllxy = wgll[ix] * wgll[iy];
        double wgllxz = wgll[ix] * wgll[iz];
        double wgllyz = wgll[iy] * wgll[iz];
        for(int p = 0; p < NGLLX; p++) { // utilize NGLLX=NGLLY=NGLLZ
            int idx = iz * NGLLSF + iy * NGLLX + p;
            int idy = iz * NGLLSF + p * NGLLX + ix;
            int idz = p * NGLLSF + iy * NGLLX + ix;
            double tx = delta[0][idx] * xix[idx] + delta[1][idx] * xiy[idx]
                       + delta[2][idx] * xiz[idx];
            double ty = delta[0][idy] * etax[idy] + delta[1][idy] * etay[idy]
                       + delta[2][idy] * etaz[idy];
            double tz = delta[0][idz] * gamax[idz] + delta[1][idz] * gamay[idz]
                       + delta[2][idz] * gamaz[idz];
            tempx += tx * hprime_wgllT[ix * NGLL + p] * wgllyz;
            tempy += ty * hprime_wgllT[iy * NGLL + p] * wgllxz;
            tempz += tz * hprime_wgllT[iz * NGLL + p] * wgllxy;
        }

        // store the results
        evts_terms(ie,igll3) = tempx + tempy + tempz;
    }}}
}

} // namespace

/**
 * @brief locate source/receivers in fluid domain and map to SEM mesh
 *
 * @param system seismic source/receiver container
 */
void AcousticSolver::
setup_sources_receivers(const SeisOBS &system)
{
    using namespace constants;

    // get dt in physical unit
    Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
    Real dt = dt_ * scale_t;
    const int mat_type = static_cast<int>(MaterialType::FLUID);

    // get padded row length for device event/receiver terms
    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    // local source count for the fluid material
    nevts = system.get_local_evts_count(*mesh_, mat_type);

    // subslice source terms for the fluid material (all components)
    std::vector<Real> h_evts_terms_all_vec(nevts * NDIM * NGLLEM);
    std::vector<int> h_evts_elemnts_vec(nevts);
    auto h_evts_terms_all = View(h_evts_terms_all_vec.data(), nevts, NDIM, NGLLEM);
    auto h_evts_elemnts = View(h_evts_elemnts_vec.data(), nevts);
    system.locate_sources_in_material(
        *mesh_,
        mat_type,
        h_evts_elemnts,
        h_evts_terms_all
    );

    // the global indices of the events located in this slice, in the same order
    std::vector<int> evts_index_glob;
    const int myrank = mpi::rank();
    for(int ie = 0; ie < system.nevts; ie ++) {
        if(system.evts_ranks[ie] != myrank || system.seisrcs[ie].type == 3) continue;
        const int ielem = system.evts_map[ie];
        if(ielem < elem_offset_ || ielem >= elem_offset_ + nspec) continue;
        evts_index_glob.push_back(ie);
    }

    seis_ = &system;
    t0_ = system.get_stf_t0() / scale_t;

    // build per-source terms (pressure/force + optional displacement source)
    std::vector<Real> h_evts_terms_vec(nevts * NGLLEM, (Real)0.0);
    std::vector<uint8_t> h_evts_is_force_vec(nevts, 0);
    // The displacement source is a SPATIAL term, one value per (component,GLL point),
    // so its last extent is NGLLEM -- not nt, which would both stride it wrongly and
    // overflow the buffer whenever nt < NGLLEM.
    std::vector<Real> h_evts_displ_terms_vec((size_t)nevts * NDIM * NGLLEM, (Real)0.0);
    auto h_evts_terms = View(h_evts_terms_vec.data(), nevts, NGLLEM);
    auto h_evts_is_force = View(h_evts_is_force_vec.data(), nevts);
    auto h_evts_displ_terms = View(h_evts_displ_terms_vec.data(), nevts, NDIM, NGLLEM);
    for(int ie = 0; ie < nevts; ie ++) {
        int ispec = h_evts_elemnts(ie);
        int ie_glob = evts_index_glob[ie];
        if(system.seisrcs[ie_glob].type == 0) { // pressure
            auto xkappa = mat_fluid_->xkappa;
            for(int igll = 0; igll < NGLLEM; igll ++) {
                h_evts_terms(ie,igll) = -h_evts_terms_all(ie,0,igll) / xkappa(ispec,igll);
            }
            h_evts_is_force(ie) = 0; // pressure source, gets the compliance filter
        }
        else { // single force
            // back up the element index for the displacement source
            h_evts_is_force(ie) = 1;

            // F enters inside the divergence, u = u_0 + F, so what is stored has to
            // be a DISPLACEMENT field sampled at the GLL points. For the point source
            // F = f delta(x - x_s) the collocated field is f l_q(x_s)/(w_q J_q): the
            // weight and jacobian then cancel against the w_q J_q that
            // compute_internal_force_from_displ_ac applies, leaving exactly f . grad(phi_i)(x_s)
            // by polynomial exactness -- the same value add_single_force_ac scatters
            // straight into the load vector.
            const int ielem = ispec + elem_offset_;
            for(int igll = 0; igll < NGLLEM; igll ++) {
                const double wj = libgll::wgll_elem[igll] * mesh_->jacodet(ielem,igll);
                for(int idim = 0; idim < NDIM; idim ++) {
                    h_evts_displ_terms(ie,idim,igll) =
                        (Real)(h_evts_terms_all(ie,idim,igll) / wj);
                }
            }

            add_single_force_ac(
                ispec, elem_offset_, ie,
                h_evts_terms_all, *mesh_, h_evts_terms
            );
        }
    }

    // ------------------------------------------------------------------
    // Filter the pressure source with the compliance, CPML.pdf sec. 7.4:
    // dividing (7.2) by M carries the source with it, s -> J*s.
    //
    // WHICH sources. Writing (3.17) as
    //     chi_tt = M div(rho^-1 grad chi) + M div(F) - Q,
    // the source of (7.2) is s = M div(F) - Q, so J*s = div(F) - J*Q. The M and
    // the J cancel on the FORCE source; only the pressure/airgun source Q is
    // filtered. That mirrors how the two spatial terms are built above -- type 0
    // carries the 1/kappa factor, the force type does not.
    //
    // WHAT is applied. The spatial term already carries 1/kappa, and
    // J_U = scale_kappa/kappa, J_R a_p w_p = Dfactor_k(p)/kappa, so at GLL
    // point j what multiplies the weight w_j is
    //     S'_j(t) = scale_kappa(j) S(t) + sum_p Dfactor_k(p,j) G_p(t),
    //     G_p     = exp(-w_p t) H * S,
    // which collapses to S(t) in the elastic limit. J varies within the source
    // element, so S'_j genuinely depends on j and a single series per event
    // would force J to be constant over the source's support.
    //
    // WHAT IS STORED. Only the NSLS+1 scalar time series S and G_p, one set per
    // event: the relaxation frequencies are global, so the G_p do not depend on
    // j and the j-dependence of S'_j is rebuilt at every call by
    // add_forward_source_visco_ac() from scale_kappa/Dfactor_k. The spatial array
    // therefore keeps ONE row per event, holding the bare weight w_j.
    //
    // WHY NOT the g^p recurrence itself on the fly. Advancing g^p inside
    // add_source_terms would need a stateful, causal, once-per-step update, and
    // this loop is none of those: rk calls it nstages times per step at fractional
    // and even repeated stage nodes, and a backward run (dt < 0) would have to run
    // the recurrence in reverse, where the e^{-w_p dt} factor becomes e^{+w_p dt}
    // and diverges. Tabulating G_p keeps the source a pure function of t, which is
    // also what lets read_state() jump to an arbitrary step.
    //
    // Coefficients are recomputed here rather than taken from h_mem_coef because
    // setup_sources_receivers() runs BEFORE initialize() -> prepare_arrays() ->
    // prepare_att_arrays(). w_sls is paired with the non-dimensional dt_
    // exactly as it is there, NOT with the physical dt used to sample the source.
    //
    // Without attenuation nstf_src is 1 and the layout is exactly as it was.
    // ------------------------------------------------------------------
    const bool filter_src = mat_fluid_->ATTENUATION && mat_db_ != nullptr
                         && mat_db_->HAS_ATT;

    const int NSLS = filter_src ? mat_fluid_->nsls_att : 0;
    nstf_src = NSLS + 1;

    // The source time functions live on the global axis of a split run, sample g at
    // t0 + g*dt from step 0, so a job with it_begin > 0 sees the same samples as one
    // straight run. The device holds one window of them, a fixed NT_STF + 2 samples
    // computed when the run reaches it, stf_window(): row 0 the raw stf S, rows
    // 1..NSLS the G_p of a pressure source. G_p is a recurrence over every sample from
    // 0, which a window can not see, so one pass here over the job's axis records its
    // state at each chunk's first sample, and a window restarts it from there (the
    // same arithmetic, so the same bits). Collective for an external stf file.
    stf_func = pool_.addDevice<Real>("AcousticSolver/stf_func", nevts, nstf_src, param_->NT_STF + 2);
    h_stf_func_ = gpu::GPU_MODE ? pool_.addHost<Real>("AcousticSolver/h_stf_func", nevts, nstf_src,
                                                      param_->NT_STF + 2)
                                : stf_func;

    // an external file has to cover the job, up to sample it_begin + nt (collective)
    if(system.use_external_stf() && system.get_external_stf_nt() < param_->it_begin + param_->nt) {
        mpi::abort(fmt::format("source.stf_file: {} samples, but this job runs to global step {} "
                               "and needs at least {}", system.get_external_stf_nt(),
                               param_->it_begin + param_->nt - 1, param_->it_begin + param_->nt));
    }

    gp_state_.clear();
    if(filter_src) {
        std::vector<Real> coef((size_t)NSLS * 3, (Real)0.0);
        compute_visco_conv_coefs(NSLS, mat_fluid_->w_sls.data(), dt_, coef.data());

        // window c, loaded at step c*NT_STF, starts at the sample stf_window() gives it;
        // before sample 0 the state is 0, so a window starting there takes that of 0
        const int NT = param_->NT_STF, nchunks = (param_->nt + NT - 1) / NT;
        const bool backward = SIMU_TYPE == 'C' && param_->SAVE_STATE == CheckpointOption::BACKWARD;
        std::vector<std::pair<int,int>> starts(nchunks);     // (start sample, c), ascending
        for(int c = 0; c < nchunks; c ++) {
            const int g0 = backward ? param_->it_begin + param_->nt - 2 - c * NT - NT
                                    : param_->it_begin + c * NT - 1;
            starts[c] = {std::max(g0, 0), c};
        }
        std::sort(starts.begin(), starts.end());
        const int g_last = param_->it_begin + param_->nt;
        gp_state_.assign((size_t)nchunks * nevts * nstf_src, 0.);

        // state of each event: S of the previous sample, then G_1..G_NSLS
        std::vector<double> st((size_t)nevts * nstf_src, 0.);
        const int block = 1 << 16;
        std::vector<Real> s_vec;
        int k = 0;
        for(int b0 = 0; b0 <= g_last && k < nchunks; b0 += block) {
            const int len = std::min(block, g_last - b0 + 1);
            s_vec.assign((size_t)nevts * NDIM * len, 0);
            auto s = View(s_vec.data(), nevts, NDIM, len);
            system.get_stf_window(*mesh_, mat_type, dt, t0_ * scale_t, b0, len, s);
            for(int j = 0; j < len && k < nchunks; j ++) {
                while(k < nchunks && b0 + j == starts[k].first) {
                    std::copy(st.begin(), st.end(), gp_state_.begin() + (size_t)starts[k].second * nevts * nstf_src);
                    k ++;
                }
                for(int ie = 0; ie < nevts; ie ++) {
                    if(h_evts_is_force(ie)) continue;     // only pressure sources, see above
                    double *e = st.data() + (size_t)ie * nstf_src;
                    const double s_cur = s(ie,0,j);
                    for(int p = 0; p < NSLS; p ++) {
                        e[1+p] = coef[p*3+0] * e[1+p] + coef[p*3+1] * e[0] + coef[p*3+2] * s_cur;
                    }
                    e[0] = s_cur;
                }
            }
        }
    }

    // copy to device
    evts_terms = pool_.addDevice<Real>("AcousticSolver/evts_terms", nevts, N);
    evts_elemnts = pool_.addDevice<int>("AcousticSolver/evts_elemnts", nevts);
    evts_is_force = pool_.addDevice<uint8_t>("AcousticSolver/evts_is_force", nevts);
    evts_displ_terms = pool_.addDevice<Real>("AcousticSolver/evts_displ_terms", nevts, NDIM, N);
    detail::fill(evts_terms, 0);
    detail::fill(evts_displ_terms, 0);
    detail::deep_copy2D(evts_terms, h_evts_terms);
    detail::deep_copy(evts_elemnts, h_evts_elemnts);
    detail::deep_copy(evts_is_force, h_evts_is_force);
    detail::deep_copy2D(evts_displ_terms, h_evts_displ_terms);

    // subslice receiver terms for the fluid material
    nrecvs = system.get_local_recvs_count(*mesh_, mat_type);
    recv_names.resize(nrecvs);
    std::vector<int> h_recv_elemnts_vec(nrecvs);
    std::vector<double> h_recv_locs_vec(nrecvs * NDIM);
    std::vector<Real> h_recv_terms_vec(nrecvs * NGLLEM);
    auto recv_locs = View(h_recv_locs_vec.data(), nrecvs, NDIM);
    auto h_recv_elemnts = View(h_recv_elemnts_vec.data(), nrecvs);
    auto h_recv_terms = View(h_recv_terms_vec.data(), nrecvs, NGLLEM);
    nrecvs = system.locate_receivers_in_material(
        *mesh_,
        mat_type,
        h_recv_elemnts,
        recv_names,
        recv_locs,
        h_recv_terms
    );

    // copy to device
    recv_terms = pool_.addDevice<Real>("AcousticSolver/recv_terms", nrecvs, N);
    detail::fill(recv_terms, 0);
    detail::deep_copy2D(recv_terms, h_recv_terms);
    recv_elemnts = pool_.addDevice<int>("AcousticSolver/recv_elemnts", nrecvs);
    detail::deep_copy(recv_elemnts, h_recv_elemnts);

    // sync
    mpi::barrier_all();
}

void AcousticSolver::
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
    int phyid = static_cast<int>(MaterialType::FLUID);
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
        int npts_I_should = bdry_inner.node_ptr[phyid+1] - bdry_inner.node_ptr[phyid];
        if(npts_abs_inner != npts_I_should) {
            throw std::runtime_error(fmt::format(
                "Error: npts_abs_inner = {}, but should be {}",
                npts_abs_inner, npts_I_should
            ));
        }

        // filename (rank-free: open() opens one file per node collectively).
        // Collated layout: every step saved, read back to front.
        std::string file = param_->FWD_TMP_DIR + "abs_" + IO::PHYSICS_NAMES[phyid] + ".bin";
        int64_t item = npts_abs_inner * 3; // per step: chi,dchi,ddchi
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
        // decimated: one snapshot [chi, chi..] per NT_SAMP steps; chi.. is what the
        // kappa kernel pairs with the adjoint potential (AcousticKernel)
        std::string file = param_->FWD_TMP_DIR + "forward_" + IO::PHYSICS_NAMES[phyid] + ".bin";
        wfio_ptr->open(
            2 * (int64_t)ndof,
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
        std::string file = param_->FWD_TMP_DIR + "forward_" + IO::PHYSICS_NAMES[phyid] + ".bin";
        // one row per segment, rounded up: WavefieldIO keeps floor(nstep/NT_SAMP)
        // records and a short last segment still needs one
        const int nstep_ckpt = (param_->nt + param_->NT_SAMP - 1) / param_->NT_SAMP * param_->NT_SAMP;
        wfio_ptr->open(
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
            buf_ckpt = pool_.addDevice<Real>("AcousticSolver/buf_ckpt", param_->NT_SAMP, 2 * ndof);
        }
    }
    else {
        throw std::runtime_error("Error: Unknown SAVE_STATE option");
    }
}

/**
 * @brief initialize simulation parameters, including zero out chi/dchi/ddchi,
 *         also compute the smoothed source term, add mass matrix
 */
void AcousticSolver::
initialize()
{
    // init constants
    using namespace constants;

    // hint for initialize
    if(mpi::rank() == 0){
        fmt::print("\ninitialize acoustic solver, Simulation type = {}\n", SIMU_TYPE);
    }

    param_->check_simu_type(SIMU_TYPE);
    const bool backward = SIMU_TYPE == 'C' && param_->SAVE_STATE == CheckpointOption::BACKWARD;

    // the final slice holds no memory variables, and they decay in the forward run
    if(backward && mat_fluid_->ATTENUATION) {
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

    // make sure all procs get here.
    mpi::barrier_all();
}

} // namespace WaveSem3D
