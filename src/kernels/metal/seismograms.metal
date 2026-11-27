// Metal counterpart of kernels/gpu/seismograms.cu (gpu-portability plan 4.10):
// the MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal
// launchers (C++ compiler, -x c++), line for line with the CUDA ones.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

// threads per threadgroup of the seismogram reductions (TPD of gpu/seismograms.cu)
constant constexpr int TPD = NGLL3PAD;

/// params of compute_seismogram_dof_kernel, in launcher order: it, field(2),
/// conn(2), recv_elemnts(1), recv_terms(2), seismo(3) extents, ncomp
struct seismogram_dof_params {
    int it;
    uint field_e0, field_e1;
    uint conn_e0, conn_e1;
    uint recv_elemnts_e0;
    uint recv_terms_e0, recv_terms_e1;
    uint seismo_e0, seismo_e1, seismo_e2;
    int ncomp;
};

/// one threadgroup per (receiver,component): dot recv_terms against field over
/// the element's GLL points, tree-reduced into seismo(it,irloc,icomp).
/// shmem: sh_u[TPD]
[[kernel]] void compute_seismogram_dof_kernel(
    device float *field_p        [[buffer(0)]],
    device int   *conn_p         [[buffer(1)]],
    device int   *recv_elemnts_p [[buffer(2)]],
    device float *recv_terms_p   [[buffer(3)]],
    device float *seismo_p       [[buffer(4)]],
    constant seismogram_dof_params &p [[buffer(5)]],
    threadgroup float *sh_u      [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device float *field = field_p;
    const uint field_e1 = p.field_e1;
    device int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device int *recv_elemnts = recv_elemnts_p;
    device float *recv_terms = recv_terms_p;
    const uint recv_terms_e1 = p.recv_terms_e1;
    device float *seismo = seismo_p;
    const uint seismo_e1 = p.seismo_e1, seismo_e2 = p.seismo_e2;

    const int ib = blockIdx_x;
    const int irloc = ib / p.ncomp;
    const int icomp = ib - irloc * p.ncomp;
    const int ispec = recv_elemnts[irloc];
    const int q = threadIdx_x;

    float partial = 0;
    for(int idx = q; idx < NGLLEM; idx += TPD) {
        const int inode = conn[ispec * conn_e1 + idx];
        partial += recv_terms[irloc * recv_terms_e1 + idx] * field[inode * field_e1 + icomp];
    }
    sh_u[q] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for(int s = TPD / 2; s > 0; s /= 2) {
        if(q < s) {
            sh_u[q] += sh_u[q + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if(q == 0) {
        seismo[(p.it * seismo_e1 + irloc) * seismo_e2 + icomp] = sh_u[0];
    }
}

/// params of compute_seismogram_elemwise_kernel, in launcher order: it,
/// field(3), recv_elemnts(1), recv_terms(2), seismo(3) extents, ncomp
struct seismogram_elemwise_params {
    int it;
    uint field_e0, field_e1, field_e2;
    uint recv_elemnts_e0;
    uint recv_terms_e0, recv_terms_e1;
    uint seismo_e0, seismo_e1, seismo_e2;
    int ncomp;
};

/// same reduction as compute_seismogram_dof_kernel, but field is element-wise
/// (nelmnts,ncomp,NGLL3PAD), so no conn lookup. shmem: sh_s[TPD]
[[kernel]] void compute_seismogram_elemwise_kernel(
    device float *field_p        [[buffer(0)]],
    device int   *recv_elemnts_p [[buffer(1)]],
    device float *recv_terms_p   [[buffer(2)]],
    device float *seismo_p       [[buffer(3)]],
    constant seismogram_elemwise_params &p [[buffer(4)]],
    threadgroup float *sh_s      [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device float *field = field_p;
    const uint field_e1 = p.field_e1, field_e2 = p.field_e2;
    device int *recv_elemnts = recv_elemnts_p;
    device float *recv_terms = recv_terms_p;
    const uint recv_terms_e1 = p.recv_terms_e1;
    device float *seismo = seismo_p;
    const uint seismo_e1 = p.seismo_e1, seismo_e2 = p.seismo_e2;

    const int ib = blockIdx_x;
    const int irloc = ib / p.ncomp;
    const int icomp = ib - irloc * p.ncomp;
    const int ispec = recv_elemnts[irloc];
    const int q = threadIdx_x;

    float partial = 0;
    for(int idx = q; idx < NGLLEM; idx += TPD) {
        partial += recv_terms[irloc * recv_terms_e1 + idx] * field[(ispec * field_e1 + icomp) * field_e2 + idx];
    }
    sh_s[q] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for(int s = TPD / 2; s > 0; s /= 2) {
        if(q < s) {
            sh_s[q] += sh_s[q + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if(q == 0) {
        seismo[(p.it * seismo_e1 + irloc) * seismo_e2 + icomp] = sh_s[0];
    }
}

#else // the launchers

#include "kernels/metal/common.h"
#include "kernels/seismograms.hpp"

namespace WaveSem3D
{
namespace kernels
{

// threads-per-block used by the seismogram reduction kernels, as in gpu/seismograms.cu
constexpr int TPD = gpu::NGLL3PAD;

/** @brief compute seismograms from field (see gpu/seismograms.cu) */
void compute_seismogram_dof_gpu(int it, View<Real,2> field,
                            View<int,2> conn,
                            View<int,1> recv_elemnts,
                            View<Real,2> recv_terms,
                            View<Real,3> seismo)
{
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nrecvs <= 0 || ncomp <= 0) return;

    size_t shmem_bytes = TPD * sizeof(Real);

    gpu::metal::launch("compute_seismogram_dof_kernel", nrecvs * ncomp, TPD, shmem_bytes)(
        it, field, conn, recv_elemnts, recv_terms, seismo, ncomp);
}

/** @brief compute seismograms from an element-wise field (see gpu/seismograms.cu) */
void compute_seismogram_elemwise_gpu(int it, View<Real,3> field,
                                 View<int,1> recv_elemnts,
                                 View<Real,2> recv_terms,
                                 View<Real,3> seismo)
{
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nrecvs <= 0 || ncomp <= 0) return;

    size_t shmem_bytes = TPD * sizeof(Real);

    gpu::metal::launch("compute_seismogram_elemwise_kernel", nrecvs * ncomp, TPD, shmem_bytes)(
        it, field, recv_elemnts, recv_terms, seismo, ncomp);
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
