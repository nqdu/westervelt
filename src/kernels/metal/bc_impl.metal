// Metal counterpart of kernels/gpu/bc_impl.cu (gpu-portability plan 4.10): the
// MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal launchers
// (C++ compiler, -x c++), line for line with the CUDA ones. Not ported:
// apply_dirichlet_identity_gpu (identity rows of an implicit operator: TASI,
// heat and the gravity Krylov solves, all refused on Metal at init) aborts.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// params of apply_dirichlet_zero_kernel: ntotal, ncomp
struct dirichlet_zero_params {
    int ntotal, ncomp;
};

/// zero every component of field at each fixed-Dirichlet node
[[kernel]] void apply_dirichlet_zero_kernel(
    device const int *fixed_bc_nodes [[buffer(0)]],
    device float     *field          [[buffer(1)]],
    constant dirichlet_zero_params &p [[buffer(2)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    const int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= p.ntotal) return;

    const int inode = fixed_bc_nodes[idx];
    for (int d = 0; d < p.ncomp; ++d) {
        field[inode * p.ncomp + d] = 0.0f;
    }
}

/// params of the face kernels below: iface_start, ntotal, NGLLSF, elem_offset,
/// ncomp, then the extents of the Views in launcher order
struct dirichlet_bc_params {
    int iface_start, ntotal, NGLLSF, elem_offset, ncomp;
    uint faces_e0;
    uint gll_nodes_e0, gll_nodes_e1;
    uint conn_e0, conn_e1;
    uint bc_field_e0, bc_field_e1, bc_field_e2;
    uint field_e0, field_e1;
};

/// overwrite field with the prescribed bc_field value at each boundary-face GLL node
[[kernel]] void apply_dirichlet_bc_kernel(
    device const int   *faces_p     [[buffer(0)]],
    device const int   *gll_nodes_p [[buffer(1)]],
    device const int   *conn_p      [[buffer(2)]],
    device const float *bc_field_p  [[buffer(3)]],
    device float       *field_p     [[buffer(4)]],
    constant dirichlet_bc_params &p [[buffer(5)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device const int *faces = faces_p;
    device const int *gll_nodes = gll_nodes_p;
    const uint gll_nodes_e1 = p.gll_nodes_e1;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *bc_field = bc_field_p;
    const uint bc_field_e1 = p.bc_field_e1, bc_field_e2 = p.bc_field_e2;
    device float *field = field_p;
    const uint field_e1 = p.field_e1;

    const int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= p.ntotal) return;

    const int iface0 = idx / p.NGLLSF;
    const int igll2  = idx - iface0 * p.NGLLSF;
    const int iface  = p.iface_start + iface0;

    const int ielem = faces[iface];
    const int ispec = ielem - p.elem_offset;
    const int igll3 = gll_nodes[iface * gll_nodes_e1 + igll2];
    const int ig    = conn[ispec * conn_e1 + igll3];

    // aligned store, as the host `#pragma omp atomic write`
    for (int d = 0; d < p.ncomp; ++d) {
        field[ig * field_e1 + d] = bc_field[(iface0 * bc_field_e1 + igll2) * bc_field_e2 + d];
    }
}

struct roller_bc_params {
    int iface_start, ntotal, NGLLSF, elem_offset, ncomp;
    uint faces_e0;
    uint gll_nodes_e0, gll_nodes_e1;
    uint conn_e0, conn_e1;
    uint normal_vec_e0, normal_vec_e1, normal_vec_e2;
    uint field_e0, field_e1;
};

/// remove the normal component of field at each boundary-face GLL node: field -= (field.n) n
[[kernel]] void apply_roller_bc_kernel(
    device const int   *faces_p      [[buffer(0)]],
    device const int   *gll_nodes_p  [[buffer(1)]],
    device const int   *conn_p       [[buffer(2)]],
    device const float *normal_vec_p [[buffer(3)]],
    device float       *field_p      [[buffer(4)]],
    constant roller_bc_params &p     [[buffer(5)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device const int *faces = faces_p;
    device const int *gll_nodes = gll_nodes_p;
    const uint gll_nodes_e1 = p.gll_nodes_e1;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *normal_vec = normal_vec_p;
    const uint normal_vec_e1 = p.normal_vec_e1, normal_vec_e2 = p.normal_vec_e2;
    device float *field = field_p;
    const uint field_e1 = p.field_e1;

    const int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= p.ntotal) return;

    const int iface0 = idx / p.NGLLSF;
    const int igll2  = idx - iface0 * p.NGLLSF;
    const int iface  = p.iface_start + iface0;

    const int ielem = faces[iface];
    const int ispec = ielem - p.elem_offset;
    const int igll3 = gll_nodes[iface * gll_nodes_e1 + igll2];
    const int ig    = conn[ispec * conn_e1 + igll3];

    // v_n = u . n (the read is not protected against a concurrent update at a
    // shared node, as on the host)
    float v_n = 0.0f;
    for (int d = 0; d < p.ncomp; ++d) {
        v_n += field[ig * field_e1 + d] * normal_vec[(iface * normal_vec_e1 + igll2) * normal_vec_e2 + d];
    }

    for (int d = 0; d < p.ncomp; ++d) {
        atomic_add(&field[ig * field_e1 + d], -v_n * normal_vec[(iface * normal_vec_e1 + igll2) * normal_vec_e2 + d]);
    }
}

struct traction_bc_params {
    int iface_start, ntotal, NGLLSF, elem_offset, ncomp;
    uint faces_e0;
    uint gll_nodes_e0, gll_nodes_e1;
    uint jacoSF_e0, jacoSF_e1;
    uint conn_e0, conn_e1;
    uint traction_vec_e0, traction_vec_e1, traction_vec_e2;
    uint field_e0, field_e1;
};

/// accumulate traction_vec * jacoSF as an external surface load on field
[[kernel]] void apply_traction_bc_kernel(
    device const int   *faces_p        [[buffer(0)]],
    device const int   *gll_nodes_p    [[buffer(1)]],
    device const float *jacoSF_p       [[buffer(2)]],
    device const int   *conn_p         [[buffer(3)]],
    device const float *traction_vec_p [[buffer(4)]],
    device float       *field_p        [[buffer(5)]],
    constant traction_bc_params &p     [[buffer(6)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device const int *faces = faces_p;
    device const int *gll_nodes = gll_nodes_p;
    const uint gll_nodes_e1 = p.gll_nodes_e1;
    device const float *jacoSF = jacoSF_p;
    const uint jacoSF_e1 = p.jacoSF_e1;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *traction_vec = traction_vec_p;
    const uint traction_vec_e1 = p.traction_vec_e1, traction_vec_e2 = p.traction_vec_e2;
    device float *field = field_p;
    const uint field_e1 = p.field_e1;

    const int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= p.ntotal) return;

    const int iface0 = idx / p.NGLLSF;
    const int igll2  = idx - iface0 * p.NGLLSF;
    const int iface  = p.iface_start + iface0;

    const int ielem = faces[iface];
    const int ispec = ielem - p.elem_offset;
    const int igll3 = gll_nodes[iface * gll_nodes_e1 + igll2];
    const int ig    = conn[ispec * conn_e1 + igll3];

    for (int d = 0; d < p.ncomp; ++d) {
        atomic_add(&field[ig * field_e1 + d], traction_vec[(iface0 * traction_vec_e1 + igll2) * traction_vec_e2 + d] * jacoSF[iface * jacoSF_e1 + igll2]);
    }
}

struct discontinuity_bc_params {
    int iface_start, ntotal, NGLLSF, elem_offset, ncomp;
    uint faces_e0;
    uint gll_nodes_e0, gll_nodes_e1;
    uint jacoSF_e0, jacoSF_e1;
    uint conn_e0, conn_e1;
    uint mass_wd_e0, mass_wd_e1;
    uint accel_bc_e0, accel_bc_e1, accel_bc_e2;
    uint trac_bc_e0, trac_bc_e1, trac_bc_e2;
    uint field_e0, field_e1;
};

/// accumulate the non-split-node discontinuity load -mass_wd*accel_bc + trac_bc*jacoSF on field
[[kernel]] void apply_discontinuity_bc_kernel(
    device const int   *faces_p     [[buffer(0)]],
    device const int   *gll_nodes_p [[buffer(1)]],
    device const float *jacoSF_p    [[buffer(2)]],
    device const int   *conn_p      [[buffer(3)]],
    device const float *mass_wd_p   [[buffer(4)]],
    device const float *accel_bc_p  [[buffer(5)]],
    device const float *trac_bc_p   [[buffer(6)]],
    device float       *field_p     [[buffer(7)]],
    constant discontinuity_bc_params &p [[buffer(8)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device const int *faces = faces_p;
    device const int *gll_nodes = gll_nodes_p;
    const uint gll_nodes_e1 = p.gll_nodes_e1;
    device const float *jacoSF = jacoSF_p;
    const uint jacoSF_e1 = p.jacoSF_e1;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *mass_wd = mass_wd_p;
    const uint mass_wd_e1 = p.mass_wd_e1;
    device const float *accel_bc = accel_bc_p;
    const uint accel_bc_e1 = p.accel_bc_e1, accel_bc_e2 = p.accel_bc_e2;
    device const float *trac_bc = trac_bc_p;
    const uint trac_bc_e1 = p.trac_bc_e1, trac_bc_e2 = p.trac_bc_e2;
    device float *field = field_p;
    const uint field_e1 = p.field_e1;

    const int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= p.ntotal) return;

    const int iface0 = idx / p.NGLLSF;
    const int igll2  = idx - iface0 * p.NGLLSF;
    const int iface  = p.iface_start + iface0;

    const int ielem = faces[iface];
    const int ispec = ielem - p.elem_offset;
    const int igll3 = gll_nodes[iface * gll_nodes_e1 + igll2];
    const int ig    = conn[ispec * conn_e1 + igll3];

    // lumped mass weight of this GLL node, precomputed per interface point
    const float mass = mass_wd[iface0 * mass_wd_e1 + igll2];
    const float jacoSF_val = jacoSF[iface * jacoSF_e1 + igll2];

    for (int d = 0; d < p.ncomp; ++d) {
        const float contrib = -mass * accel_bc[(iface0 * accel_bc_e1 + igll2) * accel_bc_e2 + d]
                             + trac_bc[(iface0 * trac_bc_e1 + igll2) * trac_bc_e2 + d] * jacoSF_val;
        atomic_add(&field[ig * field_e1 + d], contrib);
    }
}

#else // the launchers

#include "kernels/metal/common.h"
#include "numerical.hpp"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{
namespace kernels
{

/** @brief launch apply_dirichlet_zero_kernel */
void apply_dirichlet_zero_gpu(
    View<int,1> fixed_bc_nodes,
    View<Real,2> field)
{
    const int ntotal = static_cast<int>(fixed_bc_nodes.extent(0));
    const int ncomp  = static_cast<int>(field.extent(1));
    if (ntotal <= 0) return;

    gpu::metal::launch("apply_dirichlet_zero_kernel", gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0)(
        ntotal, ncomp,
        fixed_bc_nodes.data_handle(),
        field.data_handle()
    );
}

// identity rows of an implicit operator (TASI, heat, gravity Krylov solves),
// refused on Metal at init
void apply_dirichlet_identity_gpu(
    View<int,1> fixed_bc_nodes,
    View<const Real,2> source,
    View<Real,2> field)
{ mpi::abort("apply_dirichlet_identity_gpu: not available on the Metal backend"); }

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

    gpu::metal::launch("apply_dirichlet_bc_kernel", gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0)(
        iface_start, ntotal, NGLLSF, elem_offset, ncomp,
        faces, gll_nodes, conn, bc_field, field);
}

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

    gpu::metal::launch("apply_roller_bc_kernel", gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0)(
        iface_start, ntotal, NGLLSF, elem_offset, ncomp,
        faces, gll_nodes, conn, normal_vec, field);
}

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

    gpu::metal::launch("apply_traction_bc_kernel", gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0)(
        iface_start, ntotal, NGLLSF, elem_offset, ncomp,
        faces, gll_nodes, jacoSF, conn, traction_vec, field);
}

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

    gpu::metal::launch("apply_discontinuity_bc_kernel", gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0)(
        iface_start, ntotal, NGLLSF, elem_offset, ncomp,
        faces, gll_nodes, jacoSF, conn, mass_wd,
        accel_bc, trac_bc, field);
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
