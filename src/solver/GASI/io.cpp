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

    const char mode  = (param.SIMU_TYPE == 'F') ? 'w' : 'r';
    // `order` is the READ direction (see WavefieldIO::open); it is ignored on
    // write, and the decimated layout only accepts 'B'. Deriving it from the
    // open mode made every forward run with a decimated checkpoint abort in
    // open() with "decimated layout supports backward ('B') read only", i.e.
    // save_state subsample/checkpointing never worked at all.
    const char order = 'B';

    // SUBSAMPLE stores the field itself, CKPOINTING the full state, matching
    // what AcousticSolver stores in each mode
    const int64_t ncomp = (param.SAVE_STATE == CheckpointOption::CKPOINTING) ? 3 : 1;
    const int64_t item  = ncomp * static_cast<int64_t>(acsol->ndof) * constants::NDIM;

    const std::string file = param.FWD_TMP_DIR + "forward_gasi_w.bin";
    w_wfio_ = std::make_unique<WavefieldIO>();
    w_wfio_->open(item, file.data(), param.nt, param.NT_SAMP, mode,
                  1,   // decimated: one record per NT_SAMP steps
                  order);
}

/**
 * @brief save w at step `it`, in step with AcousticSolver::write_state
 */
void GASISolver::write_state(int it)
{
    if(w_wfio_ == nullptr) return;
    const SolverConfig &param = acsol->param;
    if((it + 1) % param.NT_SAMP != 0) return;

    Real *buf = w_wfio_->buffer().data_handle();
    size_t off = 0;
    detail::deep_copy(View(buf + off, w.size()), View(w.data_handle(), w.size()));
    off += w.size();
    if(param.SAVE_STATE == CheckpointOption::CKPOINTING) {
        detail::deep_copy(View(buf + off, w_dot.size()), View(w_dot.data_handle(), w_dot.size()));
        off += w_dot.size();
        detail::deep_copy(View(buf + off, w_ddot.size()), View(w_ddot.data_handle(), w_ddot.size()));
        off += w_ddot.size();
    }
    w_wfio_->write();
}

/**
 * @brief restore w at step `it`, in step with AcousticSolver::read_state
 *
 * @return true when a record was read, i.e. when the caller's acsol/elsol
 *         read_state will also have restored their own fields for this step
 */
bool GASISolver::read_state(int it)
{
    if(w_wfio_ == nullptr) return false;
    const SolverConfig &param = acsol->param;

    // SUBSAMPLE is written at (it+1)%NT_SAMP and CKPOINTING read at it%NT_SAMP,
    // matching AcousticSolver::{write,read}_state so the records line up
    const int phase = (param.SAVE_STATE == CheckpointOption::CKPOINTING)
                    ? (it % param.NT_SAMP)
                    : ((it + 1) % param.NT_SAMP);
    if(phase != 0) return false;

    w_wfio_->read();
    const Real *buf = w_wfio_->buffer().data_handle();
    size_t off = 0;
    detail::deep_copy(View(w.data_handle(), w.size()), View(buf + off, w.size()));
    off += w.size();
    if(param.SAVE_STATE == CheckpointOption::CKPOINTING) {
        detail::deep_copy(View(w_dot.data_handle(), w_dot.size()), View(buf + off, w_dot.size()));
        off += w_dot.size();
        detail::deep_copy(View(w_ddot.data_handle(), w_ddot.size()), View(buf + off, w_ddot.size()));
        off += w_ddot.size();
    }
    return true;
}

} // namespace WaveSem3D
