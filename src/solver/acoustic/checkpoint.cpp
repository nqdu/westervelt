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
    int ipt_start = bdry_inner.node_ptr[static_cast<int>(MaterialType::FLUID)];

    // gather/scatter directly against wfio's device exchange buffer, viewed as
    // (npts_inner,3,1) — no separate field_abs_inner staging buffer needed.
    const int64_t npts_inner = wfio_ptr->buf.size() / 3;   // ncomp = 1 (chi,dchi,ddchi)
    View<Real,3> abs_buf(wfio_ptr->buf.data_handle(), npts_inner, 3, 1);

    // chi/dchi/ddchi viewed as single-component dof fields
    View<Real,2> chi_2d(chi.data_handle(), chi.size(), 1);
    View<Real,2> dchi_2d(dchi.data_handle(), dchi.size(), 1);
    View<Real,2> ddchi_2d(ddchi.data_handle(), ddchi.size(), 1);

    if(read_abs) {
        wfio_ptr->read();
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
