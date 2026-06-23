#include "tensor.hpp"
#include "constants.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D
{
namespace kernels
{

__global__ void apply_dirichlet_zero_kernel(
    int ndim, int ntotal, int NGLLSF,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    View<Real,2> field)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);

    const int ig = conn(ielem, igll3);
    const int inode = ig2local_mat(ig);
    if(inode < 0) return;

    for (int d = 0; d < ndim; ++d) {
        field(inode, d) = Real(0);
    }
}

void apply_dirichlet_zero(
    int ndim,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    View<Real,2> field)
{
    using namespace constants;

    const int nfaces = static_cast<int>(faces.extent(0));
    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    apply_dirichlet_zero_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK>>>(
        ndim, ntotal, NGLLSF, faces, gll_nodes, conn, ig2local_mat, field);
}

__global__ void apply_dirichlet_bc_kernel(
    int ndim, int ntotal, int NGLLSF,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    const View<Real,3> bc_field,
    View<Real,2> field)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);

    const int ig = conn(ielem, igll3);
    const int inode = ig2local_mat(ig);
    if(inode < 0) return;

    for (int d = 0; d < ndim; ++d) {
        field(inode, d) = bc_field(ielem, igll3, d);
    }
}

void apply_dirichlet_bc(
    int ndim,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    const View<Real,3> bc_field,
    View<Real,2> field)
{
    using namespace constants;

    const int nfaces = static_cast<int>(faces.extent(0));
    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    apply_dirichlet_bc_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK>>>(
        ndim, ntotal, NGLLSF, faces, gll_nodes, conn, ig2local_mat, bc_field, field);
}

__global__ void apply_roller_bc_kernel(
    int ndim, int ntotal, int NGLLSF,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    const View<Real,3> normal_vec,
    View<Real,2> field)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);

    const int ig = conn(ielem, igll3);
    const int inode = ig2local_mat(ig);
    if(inode < 0) return;

    Real v_n = 0.0;
    for (int d = 0; d < ndim; ++d) {
        v_n += field(inode, d) * normal_vec(ielem, igll3, d);
    }

    for (int d = 0; d < ndim; ++d) {
        field(inode, d) -= v_n * normal_vec(ielem, igll3, d);
    }
}

void apply_roller_bc(
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    const View<Real,3> normal_vec,
    View<Real,2> field)
{
    using namespace constants;

    const int nfaces = static_cast<int>(faces.extent(0));
    const int ntotal = nfaces * NGLLSF;
    const int ndim = static_cast<int>(normal_vec.extent(2));
    if (ntotal <= 0) return;

    apply_roller_bc_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK>>>(
        ndim, ntotal, NGLLSF, faces, gll_nodes, conn, ig2local_mat, normal_vec, field);
}

__global__ void apply_traction_bc_kernel(
    int ndim, int ntotal, int NGLLSF,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<Real,2> jacoSF,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    const View<Real,3> traction_vec,
    View<Real,2> field)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);

    const int ig = conn(ielem, igll3);
    const int inode = ig2local_mat(ig);
    if(inode < 0) return;

    for (int d = 0; d < ndim; ++d) {
        atomicAdd(&field(inode, d), traction_vec(ielem, igll2, d) * jacoSF(iface, igll2));
    }
}

void apply_traction_bc(
    int ndim,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<Real,2> jacoSF,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    const View<Real,3> traction_vec,
    View<Real,2> field)
{
    using namespace constants;

    const int nfaces = static_cast<int>(faces.extent(0));
    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    apply_traction_bc_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK>>>(
        ndim, ntotal, NGLLSF, faces, gll_nodes, jacoSF, conn, ig2local_mat, traction_vec, field);
}

} // namespace kernels
} // namespace WaveSem3D
