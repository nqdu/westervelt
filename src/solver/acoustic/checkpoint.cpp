#include "solver/acoustic/AcousticSolver.hpp"
#include "share/io/IO.hpp"
#include "constants.hpp"
#include "kernels/utils.hpp"
#include "share/gpu/gpu.hpp"

namespace WaveSem3D {

void AcousticSolver::trans_abs_inner_field(int /*it*/, const bool read_abs)
{
    if(wfio_ptr == nullptr) {
        return;
    }

    const auto &bdry_inner = mesh_->boundary_nodes.at("abs_inner");
    int ipt_start = bdry_inner.node_ptr[static_cast<int>(PhysicsType::FLUID)];


    if(read_abs) {
        wfio_ptr->read();
        detail::deep_copy(
            View(field_abs_inner.data_handle(), field_abs_inner.size()),
            wfio_ptr->buf,
            gpu::stream_compute
        );

        kernels::fill_abs_buffer(
            View(chi.data_handle(), chi.size(), 1),
            View(dchi.data_handle(), dchi.size(),1),
            View(ddchi.data_handle(), ddchi.size(),1),
            View(field_abs_inner.data_handle(), field_abs_inner.size(), 3,1),
            ipt_start,
            elem_offset_,
            bdry_inner.d_nodes_id,
            conn,
            false
        );
    } 
    else {

        kernels::fill_abs_buffer(
            View(chi.data_handle(), chi.size(), 1),
            View(dchi.data_handle(), dchi.size(),1),
            View(ddchi.data_handle(), ddchi.size(),1),
            View(field_abs_inner.data_handle(), field_abs_inner.size(), 3,1),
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

void AcousticSolver::write_subsample_field(int /*it*/)
{
    if(wfio_ptr == nullptr) {
        return;
    }

    detail::deep_copy(wfio_ptr->buf, View(chi.data_handle(), chi.size()));
    wfio_ptr->write();
}

void AcousticSolver::read_subsample_field(int /*it*/)
{
    if(wfio_ptr == nullptr) {
        return;
    }

    wfio_ptr->read();
    detail::deep_copy(View(chi.data_handle(), chi.size()), wfio_ptr->buf);
}

} // namespace WaveSem3D
