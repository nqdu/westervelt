#include "solver/acoustic/AcousticSolver.hpp"
#include "share/io/IO.hpp"
#include "constants.hpp"
#include "kernels/utils.hpp"
#include "share/gpu/gpu.hpp"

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
 * parks it afresh, as are Rtrans, Rsum and pml_time_coef, which never change.
 */
std::vector<std::pair<Real*,size_t>> AcousticSolver::checkpoint_blocks() const
{
    std::vector<std::pair<Real*,size_t>> blocks;
    auto add = [&](const auto &v) {
        if(v.size() > 0) blocks.emplace_back(v.data_handle(), v.size());
    };

    if(param.TIME_SCHEME == TimeSchemeOption::RK) {
        add(rk_ptr->y);
        add(rk_ptr->y_rk);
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
        add(pml_grad);
        add(pml_M_rhs);
    }

    return blocks;
}

/**
 * @brief save the forward state of step `it`, as required by param.SAVE_STATE
 *
 * Only meaningful for a forward run, after the step. For SUBSAMPLE the whole wavefield
 * is dumped at it = NT_SAMP-1, 2*NT_SAMP-1, ..., for BACKWARD the abs inner field is
 * cached every step. CKPOINTING saves before the step instead, see write_checkpoint().
 */
void AcousticSolver::write_state(int it)
{
    if(wfio_ptr == nullptr) {
        return;
    }

    switch(param.SAVE_STATE) {
        case CheckpointOption::SUBSAMPLE:
            if((it + 1) % param.NT_SAMP == 0) {
                detail::deep_copy(wfio_ptr->buffer(), View(chi.data_handle(), chi.size()));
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
 * @brief restore the forward state for reverse-walk step `it`, as required by param.SAVE_STATE
 *
 * SUBSAMPLE restores the field at the saved samples and does nothing in between, see
 * SolverConfig::state_weight(). BACKWARD loads the abs inner row of the state this step
 * arrives at, f-1: the row of f = nt-1 is the final slice over again, and before the
 * first step the field is at rest, so that state has no row.
 */
void AcousticSolver::read_state(int it)
{
    if(wfio_ptr == nullptr) {
        return;
    }

    const int f = param.forward_step(it);
    switch(param.SAVE_STATE) {
        case CheckpointOption::SUBSAMPLE:
            if(param.is_subsample_step(f)) {
                wfio_ptr->read();
                detail::deep_copy(View(chi.data_handle(), chi.size()), wfio_ptr->buffer());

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

void AcousticSolver::store_ckpt_row(int irow)
{
    const size_t n = chi.size();
    detail::deep_copy(View(buf_ckpt.data_handle() + irow * n, n), View(chi.data_handle(), n));
}

/**
 * @brief put row `irow` of the replay into chi, and its displacement into displ
 */
void AcousticSolver::load_ckpt_row(int irow)
{
    const size_t n = chi.size();
    detail::deep_copy(View(chi.data_handle(), n), View(buf_ckpt.data_handle() + irow * n, n));
    this -> compute_displ();
}

} // namespace WaveSem3D
