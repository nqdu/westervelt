#include "adjoint/BoundaryKernel.hpp"
#include "share/io/IO.hpp"
#include "kernels/frechet_el.hpp"
#include "mesh/Mesh.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/hdf5io.hpp"
#include "constants.hpp"

namespace WaveSem3D
{

BoundaryKernelBase::BoundaryKernelBase(const std::string &name, const CouplingFaces &faces,
                                       int offset1, int offset2)
    : name_(name), faces_(faces), offset1_(offset1), offset2_(offset2)
{}

void BoundaryKernelBase::allocate()
{
    bdry_kl_ = pool_.addDevice<Real>("bdry_kl", faces_.nfaces, constants::NGLLSF);
    detail::fill(bdry_kl_, 0, gpu::stream_compute);
}

void BoundaryKernelBase::finalize(const Mesh &mesh, Real scale)
{
    using constants::NGLLSF;
    gpu::sync_compute_stream();
    h_bdry_kl_ = pool_.addHost<Real>("h_bdry_kl", faces_.nfaces, NGLLSF);
    detail::deep_copy(h_bdry_kl_, bdry_kl_);
    for(int iface = 0; iface < faces_.nfaces; iface ++) {
        // face_ielem* are elements of the local mesh
        const bool abs = mesh.is_abs[faces_.face_ielem1(iface)] != 0 ||
                         mesh.is_abs[faces_.face_ielem2(iface)] != 0;
        for(int i = 0; i < NGLLSF; i ++) {
            h_bdry_kl_(iface,i) = abs ? Real(0) : h_bdry_kl_(iface,i) * scale;
        }
    }
}

void BoundaryKernelBase::write(HDF5File &fs) const
{
    using constants::NGLLSF;
    const std::string group = "boundary/" + name_ + "/";
    fs.create_group(group.c_str());
    int nfaces = faces_.nfaces;
    fs.put_var(group + "nfaces", &nfaces, {1});
    fs.put_var(group + "face_ielem1", faces_.face_ielem1.data_handle(), {nfaces});
    fs.put_var(group + "gll_nodes1", faces_.gll_nodes1.data_handle(), {nfaces, NGLLSF});
    fs.put_var(group + "bdry", h_bdry_kl_.data_handle(), {nfaces, NGLLSF});
}

SolidSolidBoundaryKernel::SolidSolidBoundaryKernel(ElasticKernel &el, const CouplingFaces &faces,
                                                   const Mesh &mesh)
    : BoundaryKernelBase(IO::SOLID_SOLID, faces,
                         mesh.elem_offset[static_cast<int>(MaterialType::SOLID)],
                         mesh.elem_offset[static_cast<int>(MaterialType::SOLID)]),
      el_(el)
{
    el_.request_gradients();
}

void SolidSolidBoundaryKernel::accumulate(Real w)
{
    const auto &m = el_.mat;
    kernels::compute_boundary_kernels_el(
        faces_.d_face_ielem1, faces_.d_face_ielem2,
        faces_.d_gll_nodes1, faces_.d_gll_nodes2, faces_.d_norm,
        el_.b.conn, m.d_xrho, m.d_xkappa, m.d_xmu, m.d_xcij,
        el_.b.displ, el_.a.accel, el_.b_ds, el_.a_ds,
        w, offset1_, m.ANISOTROPY, bdry_kl_, gpu::GPU_MODE);
}

FluidSolidBoundaryKernel::FluidSolidBoundaryKernel(AcousticKernel &ac, ElasticKernel &el,
                                                   const CouplingFaces &faces, const Mesh &mesh)
    : BoundaryKernelBase(IO::FLUID_SOLID, faces,
                         mesh.elem_offset[static_cast<int>(MaterialType::FLUID)],
                         mesh.elem_offset[static_cast<int>(MaterialType::SOLID)]),
      ac_(ac), el_(el)
{
    ac_.request_gradients();
    el_.request_gradients();
}

void FluidSolidBoundaryKernel::accumulate(Real w)
{
    const auto &mf = ac_.mat;
    const auto &ms = el_.mat;
    kernels::compute_boundary_kernels_coupling(
        faces_.d_face_ielem1, faces_.d_face_ielem2,
        faces_.d_gll_nodes1, faces_.d_gll_nodes2, faces_.d_norm,
        ac_.b.conn, el_.b.conn,
        mf.d_xrho, ms.d_xrho, mf.d_xkappa, ms.d_xkappa, ms.d_xmu, ms.d_xcij,
        // the formula's adjoint potential is the displacement potential psi, whose
        // second derivative is the 'A' run's mu (AcousticKernel::request_gradients)
        ac_.b.chi, ac_.psi, ac_.a.chi,
        ac_.b.displ, ac_.a_displ, ac_.a_grad,
        el_.b.displ, el_.a.displ, el_.a.accel,
        ac_.b_ds, ac_.a_ds, el_.b_ds, el_.a_ds,
        w, offset2_, offset1_, ms.ANISOTROPY, bdry_kl_, gpu::GPU_MODE);
}

} // namespace WaveSem3D
