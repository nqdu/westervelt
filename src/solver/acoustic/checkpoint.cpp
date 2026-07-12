#include "solver/acoustic/AcousticSolver.hpp"
#include "share/io/IO.hpp"
#include "constants.hpp"
#include "kernels/utils.hpp"
#include "gpu/gpu.hpp"

namespace WaveSem3D {

namespace {

void set_abs_field(View<Real,1> chi,
                   View<Real,1> dchi,
                   View<Real,1> ddchi,
                   View<Real,2> field_abs_inner,
                   int npts_inner,
                   View<int,1> abs_inner_nodes,
                   bool write)
{
    for(int ipt = 0; ipt < npts_inner; ++ipt) {
        const int inode = abs_inner_nodes(ipt);
        if(write) {
            field_abs_inner(ipt, 0) = chi(inode);
            field_abs_inner(ipt, 1) = dchi(inode);
            field_abs_inner(ipt, 2) = ddchi(inode);
        } else {
            chi(inode) = field_abs_inner(ipt, 0);
            dchi(inode) = field_abs_inner(ipt, 1);
            ddchi(inode) = field_abs_inner(ipt, 2);
        }
    }
}

} // namespace

void AcousticSolver::trans_abs_inner_field(int /*it*/, const bool backward)
{
    if(wfio_ptr == nullptr || npts_abs_inner_ <= 0) {
        return;
    }

    if(backward) {
        wfio_ptr->read();
        detail::deep_copy(
            View(field_abs_inner.data_handle(), field_abs_inner.size()),
            wfio_ptr->buf,
            gpu::stream_compute
        );
        set_abs_field(chi, dchi, ddchi, field_abs_inner, npts_abs_inner_, abs_inner_nodes, false);
    } else {
        set_abs_field(chi, dchi, ddchi, field_abs_inner, npts_abs_inner_, abs_inner_nodes, true);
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
