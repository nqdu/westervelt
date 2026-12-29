#include "solver/acoustic/AcousticSolver.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "constants.hpp"
#include "kernels/utils.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/format.h>
#include <filesystem>

namespace WaveSem3D {

/**
 * @brief transfer abs inner field to/from file (collated: every step)
 *
 * Writing gathers this step's values and hands them to the file. Reading scatters the
 * row read_state() has loaded, so it can run at both phases of the step.
 * @param read_abs if true, scatter the loaded row into the wavefield; else write to file
 */
void AcousticSolver::trans_abs_inner_field(const bool read_abs)
{
    if(wfio_ptr == nullptr) {
        return;
    }

    const auto &bdry_inner = mesh_->boundary_nodes.at("abs_inner");
    int ipt_start = bdry_inner.node_ptr[static_cast<int>(MaterialType::FLUID)];

    // gather/scatter directly against wfio's device exchange buffer, viewed as
    // (npts_inner,3,1) — no separate field_abs_inner staging buffer needed.
    const int64_t npts_inner = wfio_ptr->buffer().size() / 3;   // ncomp = 1 (chi,dchi,ddchi)

    // chi/dchi/ddchi viewed as single-component dof fields
    View<Real,2> chi_2d(chi.data_handle(), chi.size(), 1);
    View<Real,2> dchi_2d(dchi.data_handle(), dchi.size(), 1);
    View<Real,2> ddchi_2d(ddchi.data_handle(), ddchi.size(), 1);

    if(read_abs) {
        View<Real,3> abs_buf(wfio_ptr->buffer().data_handle(), npts_inner, 3, 1);
        kernels::fill_abs_buffer(
            chi_2d, dchi_2d, ddchi_2d,
            abs_buf,
            ipt_start,
            elem_offset_,
            bdry_inner.d_nodes_id,
            conn,
            false,
            gpu::GPU_MODE
        );
    }
    else {
        View<Real,3> abs_buf(wfio_ptr->buffer().data_handle(), npts_inner, 3, 1);
        kernels::fill_abs_buffer(
            chi_2d, dchi_2d, ddchi_2d,
            abs_buf,
            ipt_start,
            elem_offset_,
            bdry_inner.d_nodes_id,
            conn,
            true,
            gpu::GPU_MODE
        );
        wfio_ptr->write();
    }
}

/**
 * @brief the contiguous blocks that make up the restart state, in a fixed order
 *
 * Same list as ElasticSolver::checkpoint_blocks(), see the reasoning there. Under RK
 * y = [chi, dchi, att_ddchi, pml_M, pml_N] is one allocation, and y_rk and y_rhs
 * (which holds ddchi) are saved with it. ddchi_prev is absent since newmark_update(0)
 * parks it afresh, as are Rtrans, Rsum, pml_mask and pml_time_coef, which never change.
 * Newmark saves the shifted histories in pml_N and pml_M, including the previous forcing.
 */
std::vector<std::pair<Real*,size_t>> AcousticSolver::checkpoint_blocks() const
{
    std::vector<std::pair<Real*,size_t>> blocks;
    auto add = [&](const auto &v) {
        if(v.size() > 0) blocks.emplace_back(v.data_handle(), v.size());
    };

    if(param_->TIME_SCHEME == TimeSchemeOption::RK) {
        add(rk_ptr->y);
        add(rk_ptr->y_rk);
        // y_rhs = f(t_n, y_n) at a step boundary, boundary loads included, so the
        // first stage after a restart or a replayed segment needs nothing else
        add(rk_ptr->y_rhs);
        return blocks;
    }

    add(nk_ptr->u);
    add(nk_ptr->v);
    add(nk_ptr->a);
    if(mat_fluid_->ATTENUATION) add(att_ddchi);
    if(mesh_->ENABLE_PML) {
        add(pml_N);
        add(pml_M);
    }

    return blocks;
}

/**
 * @brief save the forward state of step `it`, as required by param_->SAVE_STATE
 *
 * Only meaningful for a forward run, after the step. For SUBSAMPLE chi and chi.. are
 * dumped at it = NT_SAMP-1, 2*NT_SAMP-1, ..., for BACKWARD the abs inner field is
 * cached every step. CKPOINTING saves before the step instead, see write_checkpoint().
 */
void AcousticSolver::write_state(int it)
{
    if(wfio_ptr == nullptr) {
        return;
    }

    switch(param_->SAVE_STATE) {
        case CheckpointOption::SUBSAMPLE:
            if((it + 1) % param_->NT_SAMP == 0) {
                const size_t n = chi.size();
                Real *buf = wfio_ptr->buffer().data_handle();
                detail::deep_copy(View(buf, n), View(chi.data_handle(), n));
                detail::deep_copy(View(buf + n, n), View(ddchi.data_handle(), n));
                wfio_ptr->write();
            }
            break;

        case CheckpointOption::BACKWARD:
            this -> trans_abs_inner_field(false);
            break;

        default:
            break;
    }
}

/**
 * @brief restore the forward state for reverse-walk step `it`, as required by param_->SAVE_STATE
 *
 * SUBSAMPLE restores chi and chi.. at the saved samples, forward steps f with
 * (f + 1) % NT_SAMP == 0, and does nothing in between. BACKWARD loads the abs inner row of the state this step
 * arrives at, f-1: the row of f = nt-1 is the final slice over again, and before the
 * first step the field is at rest, so that state has no row.
 */
void AcousticSolver::read_state(int it)
{
    if(wfio_ptr == nullptr) {
        return;
    }

    const int f = param_->nt - 1 - it;
    switch(param_->SAVE_STATE) {
        case CheckpointOption::SUBSAMPLE:
            if((f + 1) % param_->NT_SAMP == 0) {
                wfio_ptr->read();
                const size_t n = chi.size();
                const Real *buf = wfio_ptr->buffer().data_handle();
                detail::deep_copy(View(chi.data_handle(), n), View(buf, n));
                detail::deep_copy(View(ddchi.data_handle(), n), View(buf + n, n));

                // we don't compute forces in the PML for a backward simulation, so
                // compute the displacement here to update the PML memory variables
                this -> compute_displ();
            }
            break;

        case CheckpointOption::BACKWARD:
            if(it == 0) wfio_ptr->read();
            if(f > 0) {
                wfio_ptr->read();
            }
            else {
                detail::fill(wfio_ptr->buffer(), 0);
            }
            break;

        default:
            break;
    }
}

/**
 * @brief save f_{-1}, the state just before the segment that starts at this step
 */
void AcousticSolver::write_checkpoint()
{
    size_t offset = 0;
    Real *buf_ptr = wfio_ptr->buffer().data_handle();

    for(const auto &[ptr, len] : this->checkpoint_blocks()) {
        detail::deep_copy(View(buf_ptr + offset, len), View(ptr, len));
        offset += len;
    }

    wfio_ptr->write();
}

/**
 * @brief restore f_{-1} of the next segment back in time; the records come last to first
 */
void AcousticSolver::read_checkpoint()
{
    wfio_ptr->read();

    size_t offset = 0;
    Real *buf_ptr = wfio_ptr->buffer().data_handle();

    // same block list, same order, opposite direction
    for(const auto &[ptr, len] : this->checkpoint_blocks()) {
        detail::deep_copy(View(ptr, len), View(buf_ptr + offset, len));
        offset += len;
    }
}

/**
 * @brief keep chi and chi.. of the replayed step as row `irow` of buf_ckpt
 */
void AcousticSolver::store_ckpt_row(int irow)
{
    const size_t n = chi.size();
    Real *row = buf_ckpt.data_handle() + irow * 2 * n;
    detail::deep_copy(View(row, n), View(chi.data_handle(), n));
    detail::deep_copy(View(row + n, n), View(ddchi.data_handle(), n));
}

/**
 * @brief put row `irow` of the replay into chi and chi.., and its displacement into displ
 */
void AcousticSolver::load_ckpt_row(int irow)
{
    const size_t n = chi.size();
    const Real *row = buf_ckpt.data_handle() + irow * 2 * n;
    detail::deep_copy(View(chi.data_handle(), n), View(row, n));
    detail::deep_copy(View(ddchi.data_handle(), n), View(row + n, n));
    this -> compute_displ();
}

/**
 * @brief dump this solver's state after this job's last step, global step it_begin + nt - 1
 *
 * To OUTPUT_FILES/RESTART/acoustic_it<step>.h5, the step padded to
 * IO::FORMATTED_SNAPSHOT_BASE digits, with root attributes
 * it, dt (physical), nprocs and time_scheme. The blocks are staged through one host
 * vector, so device arrays take the same path, and written as one dataset `state`,
 * every rank's slab after the one before, plus `len`, each rank's total: the block
 * list differs between ranks (an empty array is left out of it). Collective.
 */
void AcousticSolver::
write_restart() const
{
    const SolverConfig &param = *param_;
    const int it = param.it_begin + param.nt - 1;
    const std::string filename = IO::RESTART_DIR + fmt::format("acoustic_it{:0{}d}.h5", it, IO::FORMATTED_SNAPSHOT_BASE);

    const auto blocks = this -> checkpoint_blocks();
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
void AcousticSolver::
read_restart()
{
    const SolverConfig &param = *param_;
    const int it = param.it_begin - 1;
    const std::string filename = IO::RESTART_DIR + fmt::format("acoustic_it{:0{}d}.h5", it, IO::FORMATTED_SNAPSHOT_BASE);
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

    const auto blocks = this -> checkpoint_blocks();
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
