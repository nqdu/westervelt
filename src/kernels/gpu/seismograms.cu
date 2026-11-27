#include "kernels/seismograms.hpp"
#include "constants.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D
{
namespace kernels
{

// threads-per-block used by the seismogram reduction kernels; padded up from
// NGLLEM for warp-aligned shared-memory access (see include/gpu.hpp).
constexpr int TPD = gpu::NGLL3PAD;
using constants::NGLLEM;

/** @brief one block per (receiver,component): dot recv_terms against field over the element's GLL points, tree-reduced into seismo(it,irloc,icomp) */
__global__ void compute_seismogram_dof_kernel(
    int it, View<Real,2> field,
    View<int,2> conn,
    View<int,1> recv_elemnts,
    View<Real,2> recv_terms,
    View<Real,3> seismo,
    int ncomp)
{
    extern __shared__ Real sh_u[];

    const int ib = blockIdx.x;
    const int irloc = ib / ncomp;
    const int icomp = ib - irloc * ncomp;
    const int ispec = recv_elemnts(irloc);
    const int q = threadIdx.x;

    Real partial = 0;
    for(int idx = q; idx < NGLLEM; idx += TPD) {
        const int inode = conn(ispec,idx);
        partial += recv_terms(irloc,idx) * field(inode,icomp);
    }
    sh_u[q] = partial;
    __syncthreads();

    for(int s = TPD / 2; s > 0; s /= 2) {
        if(q < s) {
            sh_u[q] += sh_u[q + s];
        }
        __syncthreads();
    }

    if(q == 0) {
        seismo(it,irloc,icomp) = sh_u[0];
    }
}

/**
 * @brief compute seismograms from field
 * @param it current time index within the chunk
 * @param field field to sample, shape(ndof,ncomp)
 * @param conn connectivity matrix, shape(nelmnts,NGLL3PAD)
 * @param recv_elemnts elements to receive, shape(nrecvs)
 * @param recv_terms terms to receive, shape(nrecvs,NGLL3PAD)
 * @param seismo seismogram output, shape(ntime,nrecvs,ncomp)
 */
void compute_seismogram_dof_gpu(int it, View<Real,2> field,
                            View<int,2> conn,
                            View<int,1> recv_elemnts,
                            View<Real,2> recv_terms,
                            View<Real,3> seismo)
{
    using constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nrecvs <= 0 || ncomp <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    size_t shmem_bytes = TPD * sizeof(Real);

    compute_seismogram_dof_kernel<<<nrecvs * ncomp, TPD, shmem_bytes, stream>>>(
        it, field, conn, recv_elemnts, recv_terms, seismo, ncomp);
}

/** @brief same reduction as compute_seismogram_dof_kernel, but field is element-wise (nelmnts,ncomp,NGLL3PAD) so no conn lookup is needed */
__global__ void compute_seismogram_elemwise_kernel(
    int it, View<Real,3> field,
    View<int,1> recv_elemnts,
    View<Real,2> recv_terms,
    View<Real,3> seismo,
    int ncomp)
{
    extern __shared__ Real sh_s[];

    const int ib = blockIdx.x;
    const int irloc = ib / ncomp;
    const int icomp = ib - irloc * ncomp;
    const int ispec = recv_elemnts(irloc);
    const int q = threadIdx.x;

    Real partial = 0;
    for(int idx = q; idx < NGLLEM; idx += TPD) {
        partial += recv_terms(irloc,idx) * field(ispec,icomp,idx);
    }
    sh_s[q] = partial;
    __syncthreads();

    for(int s = TPD / 2; s > 0; s /= 2) {
        if(q < s) {
            sh_s[q] += sh_s[q + s];
        }
        __syncthreads();
    }

    if(q == 0) {
        seismo(it,irloc,icomp) = sh_s[0];
    }
}

/**
 * @brief compute seismograms from field, field is element-wise (i.e. shape(nelmnts,ncomp,NGLL3PAD))
 * @param it current time index within the chunk
 * @param field field to sample, shape(nelmnts,ncomp,NGLL3PAD)
 * @param conn connectivity matrix, shape(nelmnts,NGLL3PAD)
 * @param recv_elemnts elements to receive, shape(nrecvs)
 * @param recv_terms terms to receive, shape(nrecvs,NGLL3PAD)
 * @param seismo seismogram output, shape(ntime,nrecvs,ncomp)
 */
void compute_seismogram_elemwise_gpu(int it, View<Real,3> field,
                                 View<int,1> recv_elemnts,
                                 View<Real,2> recv_terms,
                                 View<Real,3> seismo)
{
    using constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nrecvs <= 0 || ncomp <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    size_t shmem_bytes = TPD * sizeof(Real);

    compute_seismogram_elemwise_kernel<<<nrecvs * ncomp, TPD, shmem_bytes, stream>>>(
        it, field, recv_elemnts, recv_terms, seismo, ncomp);
}

} // namespace kernels
} // namespace WaveSem3D
