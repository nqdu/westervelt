#include "solver/GASI/GASI.hpp"
#include "share/io/IO.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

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

void GASISolver::compute_seismograms(int it)
{
    acsol->compute_seismograms(it);
    elsol->compute_seismograms(it);
}

void GASISolver::read_adj_source()
{
    acsol->read_adj_source();
    elsol->read_adj_source();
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
    const SolverConfig &param = acsol->param;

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
    w_wfio_->open(item, file.data(), ckpt ? param.ckpt_file_nstep() : param.nt, param.NT_SAMP, mode,
                  1,   // decimated: one record per NT_SAMP steps
                  order);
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
    if(w_wfio_ == nullptr || acsol->param.SAVE_STATE == CheckpointOption::CKPOINTING) return;
    const SolverConfig &param = acsol->param;
    if((it + 1) % param.NT_SAMP != 0) return;

    detail::deep_copy(w_wfio_->buffer(), View(w.data_handle(), w.size()));
    w_wfio_->write();
}

/**
 * @brief restore w at step `it`, in step with AcousticSolver::read_state
 */
void GASISolver::read_state(int it)
{
    if(w_wfio_ == nullptr || acsol->param.SAVE_STATE == CheckpointOption::CKPOINTING) return;
    const SolverConfig &param = acsol->param;
    if(!param.is_subsample_step(param.forward_step(it))) return;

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

} // namespace WaveSem3D
