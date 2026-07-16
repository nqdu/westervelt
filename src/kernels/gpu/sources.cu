#include "tensor.hpp"
#include "constants.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D
{
namespace kernels
{

using constants::NGLLEM;
using constants::NDIM;
using gpu::NGLL3PAD;

namespace {

__device__ __forceinline__
int stf_index(Real t, Real t0, Real dt, int nt)
{
    if(dt <= 0.0 || nt < 2) {
        return -1;
    }

    const Real normalized_t = (t - t0) / dt;
    int it = static_cast<int>(normalized_t);
    if(static_cast<Real>(it) > normalized_t) {
        --it; // floor for negative t
    }

    if(it < 0 || it >= nt - 1) {
        return -1;
    }

    return it;
}

__device__ __forceinline__
Real interpolate_stf(Real t, Real t0, Real dt, int nt,
                     View<const Real,3> stf, int isrc, int idim)
{
    const int it = stf_index(t, t0, dt, nt);
    if(it < 0) {
        return 0.0;
    }

    const Real coef = (t - (t0 + it * dt)) / dt;
    return stf(isrc,idim,it) + coef * (stf(isrc,idim,it + 1) - stf(isrc,idim,it));
}



__global__ void add_forward_source_kernel(
    View<Real,2> field,
    View<const int,2> conn,
    View<const int,1> evts_elemnts,
    View<const Real,3> evts_terms,
    View<const Real,3> stf_func,
    Real t, Real t0, Real dt, int nt,
    int nevts, int ncomp)
{
    const int work_id = blockIdx.x;
    const int igll = threadIdx.x;
    const int igll3 = (igll >= NGLLEM) ? NGLLEM - 1 : igll;

    const int iev = work_id / ncomp;
    const int icomp = work_id % ncomp;
    const int ispec = evts_elemnts(iev);
    const int inode = conn(ispec, igll3);

    const bool scalar_out = (ncomp == 1);
    const int lo = scalar_out ? 0 : icomp;
    const int hi = scalar_out ? NDIM : icomp + 1;

    Real weight = 0.0;
    for(int idim = lo; idim < hi; idim++) {
        const Real stf = interpolate_stf(t, t0, dt, nt, stf_func, iev, idim);
        weight += evts_terms(iev,idim,igll3) * stf;
    }
    if (igll < NGLLEM) {
        atomicAdd(&field(inode,icomp), weight);
    }
}

__global__ void add_adjoint_source_kernel(
    View<Real,2> field,
    View<const int,2> conn,
    View<const int,1> recv_elemnts,
    View<const Real,2> recv_terms,
    View<const Real,3> stf_adj,
    Real t, Real t0, Real dt, int nt,
    int nrecvs, int ncomp)
{
    if (blockIdx.x >= static_cast<unsigned int>(nrecvs * ncomp)) return;

    const int work_id = blockIdx.x;
    const int igll = threadIdx.x;
    const int igll3 = (igll >= NGLLEM) ? NGLLEM - 1 : igll;

    const int ir = work_id / ncomp;
    const int icomp = work_id % ncomp;
    const int ispec = recv_elemnts(ir);
    const int inode = conn(ispec, igll3);

    const bool scalar_out = (ncomp == 1);
    const int lo = scalar_out ? 0 : icomp;
    const int hi = scalar_out ? NDIM : icomp + 1;

    Real stf_sum = 0.0;
    for(int idim = lo; idim < hi; idim++) {
        stf_sum += interpolate_stf(t, t0, dt, nt, stf_adj, ir, idim);
    }
    const Real weight = recv_terms(ir,igll3) * stf_sum;
    if (igll < NGLLEM) {
        atomicAdd(&field(inode,icomp), weight);
    }
}

} // namespace

void add_forward_source_gpu(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const Real,3> evts_terms,
                        View<const Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt)
{


    const int nevts = static_cast<int>(evts_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nevts <= 0 || ncomp <= 0) return;

    auto stream = (cudaStream_t)gpu::stream_compute;

    dim3 grid(nevts * ncomp);
    dim3 block(gpu::NGLL3PAD);
    add_forward_source_kernel<<<grid, block, 0, stream>>>(
        field, conn, evts_elemnts, evts_terms, stf_func,
        t, t0, dt, nt, nevts, ncomp);
}



void add_adjoint_source_gpu(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> recv_elemnts,
                        View<const Real,2> recv_terms,
                        View<const Real,3> stf_adj,
                        Real t, Real t0, Real dt, int nt)
{
    using constants::NGLLEM;
    using constants::NDIM;

    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nrecvs <= 0 || ncomp <= 0) return;

    auto stream = (cudaStream_t)gpu::stream_compute;

    dim3 grid(nrecvs * ncomp);
    dim3 block(gpu::NGLL3PAD);
    add_adjoint_source_kernel<<<grid, block, 0, stream>>>(
        field, conn, recv_elemnts, recv_terms, stf_adj,
        t, t0, dt, nt, nrecvs, ncomp);
}

} // namespace kernels
} // namespace WaveSem3D
