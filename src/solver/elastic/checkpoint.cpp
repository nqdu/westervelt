#include "solver/elastic/ElasticSolver.hpp"
#include "share/io/IO.hpp"
#include "constants.hpp"
#include "kernels/utils.hpp"
#include "share/gpu/gpu.hpp"
#include <cstdlib>

namespace WaveSem3D {

/**
 * @brief transfer abs inner field to/from file (collated: every step)
 *
 * Called once per step (in time order forward, reverse-time-order backward); the
 * WavefieldIO tracks the step and read direction internally.
 * @param read_abs if true, read from file; else write to file
 */
void ElasticSolver::
trans_abs_inner_field(const bool read_abs)
{
    using namespace constants;
    const auto &bdry_inner = mesh_->boundary_nodes.at("abs_inner");
    int ipt_start = bdry_inner.node_ptr[static_cast<int>(MaterialType::SOLID)];

    // gather/scatter directly against wfio's device exchange buffer, viewed as
    // (npts_inner,3,NDIM) — no separate field_abs_inner staging buffer needed.
    const int64_t npts_inner = wfio_ptr->buf.size() / (3 * NDIM);
    View<Real,3> abs_buf(wfio_ptr->buf.data_handle(), npts_inner, 3, NDIM);

    if(read_abs) {
        wfio_ptr->read();
        kernels::fill_abs_buffer(
            displ,veloc,accel,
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
        // gather this step's abs-node fields into buf, then write it (flushed every NT_SAMP)
        kernels::fill_abs_buffer(
            displ,veloc,accel,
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
 * @brief save the forward state of step `it`, as required by param.SAVE_STATE
 *
 * Only meaningful for a forward run. For SUBSAMPLE the whole wavefield is dumped
 * one step out of every NT_SAMP, for BACKWARD the abs inner field is cached every
 * step. Both indices are tracked by the WavefieldIO, `it` only drives the gating.
 */
void ElasticSolver::
write_state(int it)
{
    switch(param.SAVE_STATE) {
        case CheckpointOption::SUBSAMPLE:
            if((it + 1) % param.NT_SAMP == 0) {
                detail::deep_copy(wfio_ptr->buf, View(displ.data_handle(), displ.size()));
                wfio_ptr->write();
            }
            break;

        case CheckpointOption::BACKWARD:
            this -> trans_abs_inner_field(false);
            break;

        case CheckpointOption::CKPOINTING:
            if((it + 1) % param.NT_SAMP == 0) {
                size_t offset = 0;
                Real *buf_ptr = wfio_ptr->buf.data_handle();

                // disp,veloc,accel are all shape(ndof,NDIM), so we can copy them in one shot
                detail::deep_copy(View(buf_ptr + offset, displ.size()), View(displ.data_handle(), displ.size()));
                offset += displ.size();
                detail::deep_copy(View(buf_ptr + offset, veloc.size()), View(veloc.data_handle(), veloc.size()));
                offset += veloc.size();
                detail::deep_copy(View(buf_ptr + offset, accel.size()), View(accel.data_handle(), accel.size()));
                offset += accel.size();

                // save attenuation memory variables if present
                if(mat_solid_->ATTENUATION) {
                    detail::deep_copy(View(buf_ptr + offset, att_mem_eps.size()), View(att_mem_eps.data_handle(), att_mem_eps.size()));
                    offset += att_mem_eps.size();
                }

                // PML case
                if(mesh_->ENABLE_PML) {
                    detail::deep_copy(View(buf_ptr + offset, pml_mem_N.size()), View(pml_mem_N.data_handle(), pml_mem_N.size()));
                    offset += pml_mem_N.size();
                    detail::deep_copy(View(buf_ptr + offset, pml_mem_M.size()), View(pml_mem_M.data_handle(), pml_mem_M.size()));
                    offset += pml_mem_M.size();
                    detail::deep_copy(View(buf_ptr + offset, pml_grad.size()), View(pml_grad.data_handle(), pml_grad.size()));
                    offset += pml_grad.size();
                    detail::deep_copy(View(buf_ptr + offset, pml_M_rhs.size()), View(pml_M_rhs.data_handle(), pml_M_rhs.size()));
                    offset += pml_M_rhs.size();
                }

                wfio_ptr->write();
            }
            break;
        default:
            break;
    }
}

/**
 * @brief restore the forward state of step `it`, as required by param.SAVE_STATE
 *
 * Only meaningful for a backward run, and called before the step is solved.
 * @return true if the wavefield has been fully restored from disk, so that this
 *         time step does not need to be solved at all.
 */
bool ElasticSolver::
read_state(int it)
{
    switch(param.SAVE_STATE) {
        case CheckpointOption::SUBSAMPLE:
            // get() returns the snapshots back to front, one every NT_SAMP steps
            if((it + 1) % param.NT_SAMP == 0) {
                wfio_ptr->read();
                detail::deep_copy(View(displ.data_handle(), displ.size()), wfio_ptr->buf);

                // we don't compute forces in the PML for a backward simulation, so
                // compute the strain here to update the PML memory variables
                this -> compute_strain();
            }
            return true;

        case CheckpointOption::BACKWARD:
            // copy the cached PML field back into the wavefield, the step is still solved
            this -> trans_abs_inner_field(true);
            return false;
        
        case CheckpointOption::CKPOINTING:
            if((it) % param.NT_SAMP == 0) {

                // read from disk into the staging buffer, then copy it back into the wavefield
                wfio_ptr->read();

                // init 
                size_t offset = 0;
                Real *buf_ptr = wfio_ptr->buf.data_handle();

                // read back displ,veloc,accel
                detail::deep_copy(View(displ.data_handle(), displ.size()), View(buf_ptr + offset, displ.size()));
                offset += displ.size();
                detail::deep_copy(View(veloc.data_handle(), veloc.size()), View(buf_ptr + offset, veloc.size()));
                offset += veloc.size();
                detail::deep_copy(View(accel.data_handle(), accel.size()), View(buf_ptr + offset, accel.size()));
                offset += accel.size();

                // restore attenuation memory variables if present
                if(mat_solid_->ATTENUATION) {
                    detail::deep_copy(View(att_mem_eps.data_handle(), att_mem_eps.size()), View(buf_ptr + offset, att_mem_eps.size()));
                    offset += att_mem_eps.size();
                }

                // PML case
                if(mesh_->ENABLE_PML) {
                    detail::deep_copy(View(pml_mem_N.data_handle(), pml_mem_N.size()), View(buf_ptr + offset, pml_mem_N.size()));
                    offset += pml_mem_N.size();
                    detail::deep_copy(View(pml_mem_M.data_handle(), pml_mem_M.size()), View(buf_ptr + offset, pml_mem_M.size()));
                    offset += pml_mem_M.size();
                    detail::deep_copy(View(pml_grad.data_handle(), pml_grad.size()), View(buf_ptr + offset, pml_grad.size()));
                    offset += pml_grad.size();
                    detail::deep_copy(View(pml_M_rhs.data_handle(), pml_M_rhs.size()), View(buf_ptr + offset, pml_M_rhs.size()));
                    offset += pml_M_rhs.size();
                }
            }
            return false;

        default:
            return false;
    }
}

} // WaveSem3D
