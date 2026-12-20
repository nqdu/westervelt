#include "solver/GASI/GASI.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"
#include "kernels/gravity.hpp"
#include "kernels/seismograms.hpp"
#include "kernels/spmat_blas.hpp"

#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>

namespace WaveSem3D
{

void GASISolver::sync_snapshot()
{
    acsol->sync_snapshot();
    elsol->sync_snapshot();
    gravsol->sync_snapshot();
}

void GASISolver::write_snapshot(int it)
{
    acsol->write_snapshot(it);
    elsol->write_snapshot(it);
    // writes its own file, and only if [snapshots].fields names a gravity field
    gravsol->write_snapshot(it);
}

void GASISolver::write_seismograms(int it) const
{
    acsol->write_seismograms(it);
    elsol->write_seismograms(it);
}

/**
 * @brief sample the receivers at step `it`
 *
 * With the Eulerian-pressure potential (Elasto_Gravity.pdf Eq. 80) the acoustic
 * receivers, left unchanged, record -chi_ddot = p_E and rho^-1 grad(chi). The
 * fluid seismograms are the Lagrangian pressure p = p_E + q.g and the fluid
 * displacement s = rho^-1 (grad(chi) + u), so q.g and u/rho are sampled with the
 * same interpolation and added. seismo_p holds chi_ddot (the writer negates
 * it), so q.g is SUBTRACTED there.
 */
void GASISolver::compute_seismograms(int it)
{
    acsol->compute_seismograms(it);
    elsol->compute_seismograms(it);

    if(!gravsol->enabled() || acsol->nrecvs == 0 || param_->NT_SEISMO <= 0) return;

    const int fo = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)].start_index;
    const int it1 = it % param_->NT_SEISMO;
    const int nrecvs = acsol->nrecvs;

    kernels::gasi_fluid_observables(fluid_q_, w, gravsol->rho_elements(),
                                    gravsol->gravity(), mesh_->d_conn,
                                    obs_qg_, obs_urho_, fo, acsol->nspec,
                                    gpu::GPU_MODE);

    if(param_->SAVE_SEISMO_PRESSURE) {
        kernels::compute_seismogram_elemwise(it1, obs_qg_, acsol->recv_elemnts,
                                             acsol->recv_terms, seis_qg_, gpu::GPU_MODE);
        kernels::spmat_axpy(-1.0,
            View<const Real,1>(seis_qg_.data_handle() + (size_t)it1 * nrecvs, nrecvs),
            View<Real,1>(acsol->seismo_p.data_handle() + (size_t)it1 * nrecvs, nrecvs),
            gpu::GPU_MODE);
    }
    if(param_->SAVE_SEISMO_DISPL) {
        const size_t n = (size_t)nrecvs * constants::NDIM;
        kernels::compute_seismogram_elemwise(it1, obs_urho_, acsol->recv_elemnts,
                                             acsol->recv_terms, seis_u_, gpu::GPU_MODE);
        kernels::spmat_axpy(1.0,
            View<const Real,1>(seis_u_.data_handle() + (size_t)it1 * n, n),
            View<Real,1>(acsol->seismo_d.data_handle() + (size_t)it1 * n, n),
            gpu::GPU_MODE);
    }
}

/**
 * @brief open the checkpoint for the auxiliary fluid field w
 *
 * `w` is a state variable of this solver: acsol and elsol know nothing about it,
 * so their checkpoints do not carry it and a backward run would restore chi and
 * s but restart w from whatever happened to be in memory. This mirrors
 * AcousticSolver's own WavefieldIO setup, with the same decimation and the same
 * forward-write / backward-read ordering.
 *
 * Called from initialize(), after w has been allocated. Does nothing when
 * gravity is off (w is then identically zero and never used) or when no state is
 * being saved.
 */
void GASISolver::open_state_()
{
    const SolverConfig &param = *param_;

    if(!gravsol->enabled() || param.SAVE_STATE == CheckpointOption::NONE) {
        return;
    }

    if(param.SAVE_STATE == CheckpointOption::BACKWARD) {
        // That mode caches only the field at the inner edge of the absorbing
        // layer and replays everything else. w has no absorbing-layer analogue
        // (the globe meshes carry no PML at all), so there is nothing to cache
        // and the replay would silently use a wrong w.
        mpi::abort("GASISolver: SAVE_STATE 'backward' is not supported with "
                   "gravity enabled; the auxiliary fluid field w has no "
                   "absorbing-layer cache. Use 'subsample' or 'ckpointing'.\n");
    }

    const char mode  = (SIMU_TYPE == 'F') ? 'w' : 'r';
    // `order` is the READ direction (see WavefieldIO::open); it is ignored on
    // write, and the decimated layout only accepts 'B'. Deriving it from the
    // open mode made every forward run with a decimated checkpoint abort in
    // open() with "decimated layout supports backward ('B') read only", i.e.
    // save_state subsample/checkpointing never worked at all.
    const char order = 'B';

    const bool ckpt = param.SAVE_STATE == CheckpointOption::CKPOINTING;

    // SUBSAMPLE stores the field itself, CKPOINTING the full state, matching
    // what AcousticSolver stores in each mode
    int64_t item = static_cast<int64_t>(w.size());
    if(ckpt) {
        item = 0;
        for(const auto &[ptr, len] : this->checkpoint_blocks_()) item += len;
    }

    const std::string file = param.FWD_TMP_DIR + "forward_gasi_w.bin";
    w_wfio_ = std::make_unique<WavefieldIO>();
    // WavefieldIO keeps floor(nstep/NT_SAMP) records and a short last segment still needs one
    const int nstep_ckpt = (param.nt + param.NT_SAMP - 1) / param.NT_SAMP * param.NT_SAMP;
    w_wfio_->open(item, file.data(), ckpt ? nstep_ckpt : param.nt, param.NT_SAMP, mode,
                  1,   // decimated: one record per NT_SAMP steps
                  order);

    // the replay of one segment
    if(ckpt && SIMU_TYPE == 'C') {
        w_ckpt_ = pool_.addDevice<Real>("GASISolver/w_ckpt", param.NT_SAMP, (int64_t)w.size());
    }
}

/**
 * @brief the contiguous blocks of this solver's restart state, in a fixed order
 *
 * phi is the warm start of the Poisson solve. Leaving it out would still converge, but
 * to a slightly different solution than the forward run got.
 */
std::vector<std::pair<Real*,size_t>> GASISolver::checkpoint_blocks_() const
{
    return {
        {w.data_handle(), w.size()},
        {w_dot.data_handle(), w_dot.size()},
        {w_ddot.data_handle(), w_ddot.size()},
        {gravsol->phi.data_handle(), gravsol->phi.size()}
    };
}

/**
 * @brief save w at step `it`, in step with AcousticSolver::write_state
 */
void GASISolver::write_state(int it)
{
    if(w_wfio_ == nullptr || param_->SAVE_STATE == CheckpointOption::CKPOINTING) return;
    const SolverConfig &param = *param_;
    if((it + 1) % param.NT_SAMP != 0) return;

    detail::deep_copy(w_wfio_->buffer(), View(w.data_handle(), w.size()));
    w_wfio_->write();
}

/**
 * @brief restore w at step `it`, in step with AcousticSolver::read_state
 */
void GASISolver::read_state(int it)
{
    if(w_wfio_ == nullptr || param_->SAVE_STATE == CheckpointOption::CKPOINTING) return;
    const SolverConfig &param = *param_;
    if((param.nt - it) % param.NT_SAMP != 0) return;   // forward step nt-1-it is no sample

    w_wfio_->read();
    detail::deep_copy(View(w.data_handle(), w.size()), w_wfio_->buffer());
}

/**
 * @brief save w's part of f_{-1}, in step with AcousticSolver::write_checkpoint
 */
void GASISolver::write_checkpoint_()
{
    if(w_wfio_ == nullptr) return;

    size_t offset = 0;
    Real *buf = w_wfio_->buffer().data_handle();
    for(const auto &[ptr, len] : this->checkpoint_blocks_()) {
        detail::deep_copy(View(buf + offset, len), View(ptr, len));
        offset += len;
    }
    w_wfio_->write();
}

/**
 * @brief restore w's part of f_{-1}, in step with AcousticSolver::read_checkpoint
 */
void GASISolver::read_checkpoint_()
{
    if(w_wfio_ == nullptr) return;

    w_wfio_->read();
    size_t offset = 0;
    Real *buf = w_wfio_->buffer().data_handle();
    for(const auto &[ptr, len] : this->checkpoint_blocks_()) {
        detail::deep_copy(View(ptr, len), View(buf + offset, len));
        offset += len;
    }
}

/**
 * @brief dump the coupled state (fluid, solid and interface) after this job's last step, global step it_begin + nt - 1
 *
 * To OUTPUT_FILES/RESTART/gasi_it<step>.h5, the step padded to
 * IO::FORMATTED_SNAPSHOT_BASE digits, with root attributes
 * it, dt (physical), nprocs and time_scheme. The blocks are staged through one host
 * vector, so device arrays take the same path, and written as one dataset `state`,
 * every rank's slab after the one before, plus `len`, each rank's total: the block
 * list differs between ranks (an empty array is left out of it). Collective.
 */
void GASISolver::
write_restart() const
{
    const SolverConfig &param = *param_;
    const int it = param.it_begin + param.nt - 1;
    const std::string filename = IO::RESTART_DIR + fmt::format("gasi_it{:0{}d}.h5", it, IO::FORMATTED_SNAPSHOT_BASE);

    const auto blocks = [this] {
        // the fluid's, then the solid's, then the interface's own
        auto list = acsol -> checkpoint_blocks();
        for(const auto &b : elsol -> checkpoint_blocks()) list.push_back(b);
        for(const auto &b : this -> checkpoint_blocks_()) list.push_back(b);
        return list;
    }();
    size_t n = 0;
    for(const auto &b : blocks) n += b.second;
    std::vector<Real> host(n);
    size_t offset = 0;
    for(const auto &[ptr, len] : blocks) {
        detail::deep_copy(View(host.data() + offset, len), View<const Real,1>(ptr, len));
        offset += len;
    }

    if(mpi::rank() == 0) {
        IO::sys_mkdir(IO::OUTPUT_DIR);
        IO::sys_mkdir(IO::RESTART_DIR);
        fmt::print("\nwriting restart file {}\n", filename);
    }
    mpi::barrier_all();

    const int nprocs = mpi::size();
    const int64_t n64 = static_cast<int64_t>(n);
    HDF5File fs(filename, "w");
    fs.put_attr("it", &it, 1);
    fs.put_attr("dt", &param.dt, 1);
    fs.put_attr("nprocs", &nprocs, 1);
    fs.put_attr("time_scheme", param.time_scheme_name());
    fs.put_var("len", &n64, {1});
    fs.put_var("state", host.data(), {static_cast<int>(n)});
    fs.close();
}

/**
 * @brief load what write_restart() of the previous job dumped, global step it_begin - 1
 *
 * Aborts if the file is missing, its header differs from this run (step, dt, number
 * of ranks, time scheme) or this rank's stored total differs from its block list.
 */
void GASISolver::
read_restart()
{
    const SolverConfig &param = *param_;
    const int it = param.it_begin - 1;
    const std::string filename = IO::RESTART_DIR + fmt::format("gasi_it{:0{}d}.h5", it, IO::FORMATTED_SNAPSHOT_BASE);
    const int nprocs = mpi::size();
    const std::string scheme = param.time_scheme_name();

    if(!std::filesystem::exists(filename)) {
        mpi::abort(fmt::format("simulation.it_begin = {} starts from {}, which does not "
                               "exist; run the job before it with "
                               "simulation.save_restart = true\n",
                               param.it_begin, filename));
    }

    HDF5File fs(filename, "r");
    int it_file = -1, nprocs_file = -1;
    Real dt_file = 0;
    std::string scheme_file;
    fs.get_attr("it", &it_file, 1);
    fs.get_attr("dt", &dt_file, 1);
    fs.get_attr("nprocs", &nprocs_file, 1);
    fs.get_attr("time_scheme", scheme_file);
    if(it_file != it || dt_file != param.dt || nprocs_file != nprocs || scheme_file != scheme) {
        mpi::abort(fmt::format("{} was written at step {} with dt = {}, {} ranks and time "
                               "scheme {}; this job needs step {}, dt = {}, {} ranks, {}\n",
                               filename, it_file, dt_file, nprocs_file, scheme_file,
                               it, param.dt, nprocs, scheme));
    }

    const auto blocks = [this] {
        // the fluid's, then the solid's, then the interface's own
        auto list = acsol -> checkpoint_blocks();
        for(const auto &b : elsol -> checkpoint_blocks()) list.push_back(b);
        for(const auto &b : this -> checkpoint_blocks_()) list.push_back(b);
        return list;
    }();
    size_t n = 0;
    for(const auto &b : blocks) n += b.second;

    // this rank's stored total first, so a mismatch gets a message of its own rather
    // than a misaligned read
    int64_t stored = 0;
    fs.get_var("len", &stored, {1});
    if(stored != static_cast<int64_t>(n)) {
        mpi::abort_rank(mpi::rank(),
            fmt::format("{} holds {} values on this rank, this run has {}; check the "
                        "partition, time scheme, attenuation and PML\n", filename, stored, n));
    }
    std::vector<Real> host(n);
    fs.get_var("state", host.data(), {static_cast<int>(n)});
    fs.close();

    size_t offset = 0;
    for(const auto &[ptr, len] : blocks) {
        detail::deep_copy(View(ptr, len), View<const Real,1>(host.data() + offset, len));
        offset += len;
    }
    if(mpi::rank() == 0) fmt::print("\nstarting from restart file {}\n", filename);
}

} // namespace WaveSem3D

namespace WaveSem3D
{

/**
 * @brief the pressure residual r of every local fluid receiver, for the q.g part
 *        of the Lagrangian-pressure adjoint load (gasi_adjoint_pressure_load)
 *
 * The acoustic adjoint source BXP is -d2r/dt2, which the 'A' acoustic solver
 * injects itself; the q.g part needs r undifferentiated, which misfit.py writes
 * next to it as BXR (h5: dataset NET.STA/BXR of seismograms_adj_ac.h5; bin:
 * NET.STA.BXR.adj.bin). Read once, whole: disk sample d is adjoint step nt-1-d.
 * In physical units on disk; r is per physical pressure and time, so the
 * solver's needs scale_pressure * scale_t (see AcousticSolver::adj_window_).
 * Collective for h5, every rank reading every fluid receiver's trace in the
 * order of SeisOBS like AcousticSolver::adj_window_.
 */
void GASISolver::read_adjoint_pressure_()
{
    const int nt = param_->nt;
    const int nr_loc = acsol->nrecvs;
    h_adj_r_ = pool_.addHost<Real>("GASI/h_adj_r", std::max(nr_loc, 1), nt);
    detail::fill(h_adj_r_, 0.0);
    // time-major copy for the kernels, filled at the end; zero if nothing is read
    adj_r_ = pool_.addDevice<Real>("GASI/adj_r", nt, std::max(nr_loc, 1));
    detail::fill(adj_r_, 0.0);

    if(!param_->SEISMO_FORMAT_AS_H5) {
        std::vector<Real> buffer((size_t)nt * 2);
        for(int ir = 0; ir < nr_loc; ++ir) {
            const std::string filename = IO::OUTPUT_DIR + "/" + acsol->recv_names[ir] + ".BXR.adj.bin";
            std::ifstream fp(filename, std::ios::binary);
            if(!fp.is_open()) {
                mpi::abort("GASISolver: the adjoint run with gravity needs the pressure residual " +
                           filename + " (misfit.py writes it with every semp adjoint source)\n");
            }
            fp.read(reinterpret_cast<char*>(buffer.data()), buffer.size() * sizeof(Real));
            for(int d = 0; d < nt; ++d) h_adj_r_(ir, nt - 1 - d) = buffer[(size_t)d * 2 + 1];
        }
    }
    else {
        const int myrank = mpi::rank();
        const int phyid = static_cast<int>(MaterialType::FLUID);
        const int offset = mesh_->elem_offset[phyid], nelem = mesh_->elem_counts[phyid];
        const int nr = seis_ ? seis_->nrecvs : 0;
        std::vector<int> mine(nr, 0), used(nr, 0);
        for(int ir = 0; ir < nr; ir ++) {
            mine[ir] = seis_->recv_ranks[ir] == myrank && seis_->recvs_map[ir] >= offset &&
                       seis_->recvs_map[ir] < offset + nelem;
        }
        if(nr > 0) mpi::sum_all(mine.data(), used.data(), nr);

        bool any = false;
        for(int ir = 0; ir < nr; ir ++) any = any || used[ir];
        if(!any) return;

        const std::string file = IO::OUTPUT_DIR + "/seismograms_adj_" + IO::PHYSICS_SUFFIX[phyid] + ".h5";
        HDF5File fs(file, "r");
        std::vector<Real> buffer(nt);
        int irloc = 0;
        for(int ir = 0; ir < nr; ir ++) {
            if(!used[ir]) continue;
            const int owner = seis_->recv_ranks[ir];
            const std::string name = seis_->network[ir] + "." + seis_->staname[ir];
            std::vector<hsize_t> dims;
            if(!fs.has_var(name + "/BXR", dims)) {
                mpi::abort("GASISolver: the adjoint run with gravity needs " + name + "/BXR in " +
                           file + ", the pressure residual (misfit.py writes it with every semp "
                           "adjoint source)\n");
            }
            fs.get_var(name + "/BXR", buffer.data(), {owner == myrank ? nt : 0, 1}, owner);
            if(owner != myrank) continue;
            for(int d = 0; d < nt; d ++) h_adj_r_(irloc, nt - 1 - d) = buffer[d];
            irloc ++;
        }
        fs.close();
    }

    const Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(mat_db_->SCALE_RHO / mat_db_->SCALE_MODULUS);
    const Real scale_pressure = param_->SCALE_FORCE * mesh_->SCALE_LENGTH;
    Real *r = h_adj_r_.data_handle();
    for(size_t i = 0; i < h_adj_r_.size(); i ++) r[i] *= scale_pressure * scale_t;

    // step it reads row it of adj_r_ (a column of h_adj_r_)
    std::vector<Real> tm((size_t)nt * adj_r_.extent(1), 0.0);
    for(int it = 0; it < nt; it ++)
        for(int ir = 0; ir < nr_loc; ir ++) tm[(size_t)it * adj_r_.extent(1) + ir] = h_adj_r_(ir, it);
    detail::deep_copy(adj_r_, View<const Real,2>(tm.data(), nt, adj_r_.extent(1)));
}

} // namespace WaveSem3D
