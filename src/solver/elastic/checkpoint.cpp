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
 * WavefieldIO tracks the step and read direction internally, so `it` is unused.
 * @param read_abs if true, read from file; else write to file
 */
void ElasticSolver::
trans_abs_inner_field(int /*it*/,const bool read_abs)
{
    using namespace constants;
    const auto &bdry_inner = mesh_->boundary_nodes.at("abs_inner");
    int ipt_start = bdry_inner.node_ptr[static_cast<int>(PhysicsType::SOLID)];

    if(read_abs) {
        wfio_ptr->read();
        detail::deep_copy(
            View(field_abs_inner.data_handle(), field_abs_inner.size()),
            wfio_ptr->buf,
            gpu::stream_compute
        );
        kernels::fill_abs_buffer(
            displ,veloc,accel,
            field_abs_inner,
            ipt_start,
            elem_offset_,
            bdry_inner.d_nodes_id,
            conn,
            false
        );
    }
    else {
        // gather this step's abs-node fields, then write it (flushed every NT_SAMP)
        kernels::fill_abs_buffer(
            displ,veloc,accel,
            field_abs_inner,
            ipt_start,
            elem_offset_,
            bdry_inner.d_nodes_id,
            conn,
            true
        );
        detail::deep_copy(
            wfio_ptr->buf,
            View(field_abs_inner.data_handle(), field_abs_inner.size()),
            gpu::stream_compute
        );
        wfio_ptr->write();
    }
}

/**
 * @brief write forward wavefield to a temporary file (decimated)
 *
 * Called once per block (the caller gates on (it+1)%NT_SAMP == 0); the snapshot
 * index is tracked internally, so `it` is unused here.
 */
void ElasticSolver::
write_subsample_field(int /*it*/)
{
    detail::deep_copy(wfio_ptr->buf, View(displ.data_handle(), displ.size()));
    wfio_ptr->write();
}

/**
 * @brief read forward wavefield from a temporary file (decimated)
 *
 * Called once per block (the caller gates on (it+1)%NT_SAMP == 0); get() returns
 * snapshots back to front, so `it` is unused here.
 */
void ElasticSolver::
read_subsample_field(int /*it*/)
{
    wfio_ptr->read();
    detail::deep_copy(View(displ.data_handle(), displ.size()), wfio_ptr->buf);
}

} // WaveSem3D
