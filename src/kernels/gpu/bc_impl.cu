#include "tensor.hpp"
#include "numerical.hpp"
#include "constants.hpp"
#include "kernels/gpu/common.cuh"
#include "share/quadrature/libgll.hpp"   // libgll::d_wgll_elem

// GPU implementations of the boundary-condition kernels. Each *_gpu entry point
// mirrors the host loop in src/kernels/bc_impl.cpp one-to-one: the collapsed
// (iface0, igll2) face-node loop becomes one GPU thread per work item, and the
// host `#pragma omp atomic` accumulations become atomicAdd(). Indexing matches
// the host exactly (note bc_field / traction / accel use the face-local index
// iface0, while jacoSF / normal_vec use the global face index iface).

namespace WaveSem3D
{
namespace kernels
{

// ---------------------------------------------------------------------------
//  apply_dirichlet_zero_gpu — clamp fixed nodes to zero
// ---------------------------------------------------------------------------
namespace {
/** @brief zero every component of field at each fixed-Dirichlet node */
__global__ void apply_dirichlet_zero_kernel(
    int ntotal, int ncomp,
    const int * __restrict__ fixed_bc_nodes,
    Real * __restrict__ field
)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int inode = fixed_bc_nodes[idx];
    for (int d = 0; d < ncomp; ++d) {
        field[inode * ncomp + d] = Real(0);
    }
}
} // anonymous namespace

/** @brief launch apply_dirichlet_zero_kernel */
void apply_dirichlet_zero_gpu(
    View<int,1> fixed_bc_nodes,
    View<Real,2> field)
{
    const int ntotal = static_cast<int>(fixed_bc_nodes.extent(0));
    const int ncomp  = static_cast<int>(field.extent(1));
    if (ntotal <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    apply_dirichlet_zero_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        ntotal, ncomp, 
        fixed_bc_nodes.data_handle(), 
        field.data_handle()
    );
}

// ---------------------------------------------------------------------------
//  apply_dirichlet_identity_gpu — constrained matrix rows as identity
// ---------------------------------------------------------------------------
namespace {
/** @brief copy source into field at each fixed-Dirichlet node (identity matrix row) */
__global__ void apply_dirichlet_identity_kernel(
    int ntotal, int ncomp,
    const int * __restrict__ fixed_bc_nodes,
    View<const Real,2> source,
    View<Real,2> field
)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int inode = fixed_bc_nodes[idx];
    for (int d = 0; d < ncomp; ++d) {
        field(inode, d) = source(inode, d);
    }
}
} // anonymous namespace

/** @brief launch apply_dirichlet_identity_kernel */
void apply_dirichlet_identity_gpu(
    View<int,1> fixed_bc_nodes,
    View<const Real,2> source,
    View<Real,2> field)
{
    const int ntotal = static_cast<int>(fixed_bc_nodes.extent(0));
    const int ncomp  = static_cast<int>(field.extent(1));
    if (ntotal <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    apply_dirichlet_identity_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        ntotal, ncomp,
        fixed_bc_nodes.data_handle(),
        source,
        field
    );
}

// ---------------------------------------------------------------------------
//  apply_dirichlet_bc_gpu — impose prescribed Dirichlet values
// ---------------------------------------------------------------------------
namespace {
/** @brief overwrite field with the prescribed bc_field value at each boundary-face GLL node */
__global__ void apply_dirichlet_bc_kernel(
    int iface_start, int ntotal, int NGLLSF, int elem_offset, int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> bc_field,
    View<Real,2> field)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface0 = idx / NGLLSF;
    const int igll2  = idx - iface0 * NGLLSF;
    const int iface  = iface_start + iface0;

    const int ielem = faces(iface);
    const int ispec = ielem - elem_offset;
    const int igll3 = gll_nodes(iface, igll2);
    const int ig    = conn(ispec, igll3);

    // naturally-atomic aligned store matches the host `#pragma omp atomic write`
    for (int d = 0; d < ncomp; ++d) {
        field(ig, d) = bc_field(iface0, igll2, d);
    }
}
} // anonymous namespace

/** @brief launch apply_dirichlet_bc_kernel */
void apply_dirichlet_bc_gpu(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> bc_field,
    View<Real,2> field)
{
    using namespace constants;
    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    apply_dirichlet_bc_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        iface_start, ntotal, NGLLSF, elem_offset, ncomp,
        faces, gll_nodes, conn, bc_field, field);
}

// ---------------------------------------------------------------------------
//  apply_roller_bc_gpu — remove the normal component (u <- u - (u.n) n)
// ---------------------------------------------------------------------------
namespace {
/** @brief remove the normal component of field at each boundary-face GLL node: field -= (field.n) n */
__global__ void apply_roller_bc_kernel(
    int iface_start, int ntotal, int NGLLSF, int elem_offset, int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> normal_vec,
    View<Real,2> field)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface0 = idx / NGLLSF;
    const int igll2  = idx - iface0 * NGLLSF;
    const int iface  = iface_start + iface0;

    const int ielem = faces(iface);
    const int ispec = ielem - elem_offset;
    const int igll3 = gll_nodes(iface, igll2);
    const int ig    = conn(ispec, igll3);

    // v_n = u . n  (as on the host, the read of field(ig,*) is not protected
    // against a concurrent update at a shared node — same semantics as the
    // host omp-atomic-on-write-only loop)
    Real v_n = 0.0;
    for (int d = 0; d < ncomp; ++d) {
        v_n += field(ig, d) * normal_vec(iface, igll2, d);
    }

    for (int d = 0; d < ncomp; ++d) {
        atomicAdd(&field(ig, d), -v_n * normal_vec(iface, igll2, d));
    }
}
} // anonymous namespace

/** @brief launch apply_roller_bc_kernel */
void apply_roller_bc_gpu(
    int iface_start,int nfaces,int elem_offset,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> normal_vec,
    View<Real,2> field)
{
    using namespace constants;
    const int ntotal = nfaces * NGLLSF;
    const int ncomp  = static_cast<int>(normal_vec.extent(2));
    if (ntotal <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    apply_roller_bc_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        iface_start, ntotal, NGLLSF, elem_offset, ncomp,
        faces, gll_nodes, conn, normal_vec, field);
}

// ---------------------------------------------------------------------------
//  apply_traction_bc_gpu — accumulate traction * jacoSF as external load
// ---------------------------------------------------------------------------
namespace {
/** @brief accumulate traction_vec * jacoSF as an external surface load on field */
__global__ void apply_traction_bc_kernel(
    int iface_start, int ntotal, int NGLLSF, int elem_offset, int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,3> traction_vec,
    View<Real,2> field)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface0 = idx / NGLLSF;
    const int igll2  = idx - iface0 * NGLLSF;
    const int iface  = iface_start + iface0;

    const int ielem = faces(iface);
    const int ispec = ielem - elem_offset;
    const int igll3 = gll_nodes(iface, igll2);
    const int ig    = conn(ispec, igll3);

    for (int d = 0; d < ncomp; ++d) {
        atomicAdd(&field(ig, d), traction_vec(iface0, igll2, d) * jacoSF(iface, igll2));
    }
}
} // anonymous namespace

/** @brief launch apply_traction_bc_kernel */
void apply_traction_bc_gpu(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,3> traction_vec,
    View<Real,2> field)
{
    using namespace constants;
    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    apply_traction_bc_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        iface_start, ntotal, NGLLSF, elem_offset, ncomp,
        faces, gll_nodes, jacoSF, conn, traction_vec, field);
}

// ---------------------------------------------------------------------------
//  apply_discontinuity_bc_gpu — inertial (mass-weighted accel) + traction load
// ---------------------------------------------------------------------------
namespace {
/** @brief accumulate the non-split-node discontinuity load -mass_wd*accel_bc + trac_bc*jacoSF on field */
__global__ void apply_discontinuity_bc_kernel(
    int iface_start, int ntotal, int NGLLSF, int elem_offset, int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,2> mass_wd,
    View<const Real,3> accel_bc,
    View<const Real,3> trac_bc,
    View<Real,2> field)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface0 = idx / NGLLSF;
    const int igll2  = idx - iface0 * NGLLSF;
    const int iface  = iface_start + iface0;

    const int ielem = faces(iface);
    const int ispec = ielem - elem_offset;
    const int igll3 = gll_nodes(iface, igll2);
    const int ig    = conn(ispec, igll3);

    // lumped mass weight of this GLL node, precomputed per interface point
    const Real mass = mass_wd(iface0, igll2);
    const Real jacoSF_val = jacoSF(iface, igll2);

    for (int d = 0; d < ncomp; ++d) {
        const Real contrib = -mass * accel_bc(iface0, igll2, d)
                             + trac_bc(iface0, igll2, d) * jacoSF_val;
        atomicAdd(&field(ig, d), contrib);
    }
}
} // anonymous namespace

/** @brief launch apply_discontinuity_bc_kernel */
void apply_discontinuity_bc_gpu(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,2> mass_wd,
    View<const Real,3> accel_bc,
    View<const Real,3> trac_bc,
    View<Real,2> field)
{
    using namespace constants;
    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    apply_discontinuity_bc_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        iface_start, ntotal, NGLLSF, elem_offset, ncomp,
        faces, gll_nodes, jacoSF, conn, mass_wd,
        accel_bc, trac_bc, field);
}

} // namespace kernels
} // namespace WaveSem3D
