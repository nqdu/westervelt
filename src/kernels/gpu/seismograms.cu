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

__global__ void compute_seismogram_dof_kernel(
    int it, View<Real,2> field,
    View<int,2> conn,
    View<int,1> recv_elemnts,
    View<Real,2> recv_terms,
    View<Real,3> seismo,
    int ncomp, int NGLLEM)
{
    __shared__ Real sh_u[TPD];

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
 * @param conn connectivity matrix, shape(nelmnts,NGLLEM)
 * @param recv_elemnts elements to receive, shape(nrecvs)
 * @param recv_terms terms to receive, shape(nrecvs,NGLLEM)
 * @param seismo seismogram output, shape(ntime,nrecvs,ncomp)
 */
void compute_seismogram_dof(int it, View<Real,2> field,
                            View<int,2> conn,
                            View<int,1> recv_elemnts,
                            View<Real,2> recv_terms,
                            View<Real,3> seismo)
{
    using constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nrecvs <= 0 || ncomp <= 0) return;

    compute_seismogram_dof_kernel<<<nrecvs * ncomp, TPD>>>(
        it, field, conn, recv_elemnts, recv_terms, seismo, ncomp, NGLLEM);
}

__global__ void compute_seismogram_elemwise_kernel(
    int it, View<Real,3> field,
    View<int,1> recv_elemnts,
    View<Real,2> recv_terms,
    View<Real,3> seismo,
    int ncomp, int NGLLEM)
{
    __shared__ Real sh_s[TPD];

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
 * @brief compute seismograms from field, field is element-wise (i.e. shape(nelmnts,ncomp,NGLLEM))
 * @param it current time index within the chunk
 * @param field field to sample, shape(nelmnts,ncomp,NGLLEM)
 * @param conn connectivity matrix, shape(nelmnts,NGLLEM)
 * @param recv_elemnts elements to receive, shape(nrecvs)
 * @param recv_terms terms to receive, shape(nrecvs,NGLLEM)
 * @param seismo seismogram output, shape(ntime,nrecvs,ncomp)
 */
void compute_seismogram_elemwise(int it, View<Real,3> field,
                                 View<int,1> recv_elemnts,
                                 View<Real,2> recv_terms,
                                 View<Real,3> seismo)
{
    using constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nrecvs <= 0 || ncomp <= 0) return;

    compute_seismogram_elemwise_kernel<<<nrecvs * ncomp, TPD>>>(
        it, field, recv_elemnts, recv_terms, seismo, ncomp, NGLLEM);
}

// ---------------------------------------------------------------------------
// acoustic seismogram kernels
// ---------------------------------------------------------------------------

__global__ void compute_seismograms_displ_ac_kernel(
    int it, View<Real,3> displ,
    View<int,1> recv_elemnts,
    View<Real,2> recv_terms,
    View<Real,3> seismo_d,
    int nrecvs, int NDIM, int NGLLEM)
{
    const int ib = blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nrecvs * NDIM) return;

    const int ir = ib / NDIM;
    const int idim = ib % NDIM;
    const int ispec = recv_elemnts(ir);

    Real value = 0.0;
    for(int igll = 0; igll < NGLLEM; ++igll) {
        value += recv_terms(ir, igll) * displ(ispec, idim, igll);
    }

    seismo_d(it, ir, idim) = value;
}

void compute_seismograms_displ_ac(int it, View<Real,3> displ,
                                  View<int,1> recv_elemnts,
                                  View<Real,2> recv_terms,
                                  View<Real,3> seismo_d)
{
    constexpr int NDIM = constants::NDIM;
    constexpr int NGLLEM = constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    if (nrecvs <= 0) return;

    const int ntotal = nrecvs * NDIM;
    compute_seismograms_displ_ac_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK>>>(
        it, displ, recv_elemnts, recv_terms, seismo_d, nrecvs, NDIM, NGLLEM);
}

__global__ void compute_seismograms_pressure_ac_kernel(
    int it, View<Real,1> chi,
    View<int,2> conn,
    View<int,1> recv_elemnts,
    View<Real,2> recv_terms,
    View<Real,2> seismo_p,
    int nrecvs, int NGLLEM)
{
    const int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= nrecvs) return;

    const int ispec = recv_elemnts(ir);

    Real value = 0.0;
    for(int igll = 0; igll < NGLLEM; ++igll) {
        const int inode = conn(ispec, igll);
        value += recv_terms(ir, igll) * chi(inode);
    }

    seismo_p(it, ir) = value;
}

void compute_seismograms_pressure_ac(int it, View<Real,1> chi,
                                     View<int,2> conn,
                                     View<int,1> recv_elemnts,
                                     View<Real,2> recv_terms,
                                     View<Real,2> seismo_p)
{
    constexpr int NGLLEM = constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    if (nrecvs <= 0) return;

    compute_seismograms_pressure_ac_kernel<<<gpu::grid_size(nrecvs), gpu::WAVESEM_BLOCK>>>(
        it, chi, conn, recv_elemnts, recv_terms, seismo_p, nrecvs, NGLLEM);
}

} // namespace kernels
} // namespace WaveSem3D
