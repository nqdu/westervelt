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

namespace {

/** @brief floor((t - t0)/dt) as the lower sample index for lerp, or -1 if t falls outside [t0, t0+(nt-1)*dt) */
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

/** @brief linearly interpolate stf at time t on the global grid of nt samples, stf
 *         holding the window from sample it_offset; 0 outside the grid or the window */
__device__ __forceinline__
Real interpolate_stf(Real t, Real t0, Real dt, int nt, int it_offset,
                     View<const Real,3> stf, int isrc, int idim)
{
    const int it = stf_index(t, t0, dt, nt);
    if(it < 0) {
        return 0.0;
    }
    const int il = it - it_offset;
    if(il < 0 || il + 1 >= static_cast<int>(stf.extent(2))) {
        return 0.0;
    }

    const Real coef = (t - (t0 + it * dt)) / dt;
    return stf(isrc,idim,il) + coef * (stf(isrc,idim,il + 1) - stf(isrc,idim,il));
}



constexpr int SRC_BLOCK = 256;

/** @brief scatter-add the interpolated source time function, weighted by evts_terms, into field at each event's element */
__global__ void add_forward_source_kernel(
    View<Real,2> field,
    View<const int,2> conn,
    View<const int,1> evts_elemnts,
    View<const Real,3> evts_terms,
    View<const Real,3> stf_func,
    Real t, Real t0, Real dt, int nt, int it_offset,
    int nevts, int ncomp)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nevts * ncomp * NGLLEM) return;

    // decode flat index into (iev, icomp, igll)
    const int igll = tid % NGLLEM;
    const int icomp = (tid / NGLLEM) % ncomp;
    const int iev = tid / (NGLLEM * ncomp);

    const int ispec = evts_elemnts(iev);
    const int inode = conn(ispec, igll);

    // evts_terms / stf_func are shaped (nevts, ncomp, ...) to match field.extent(1),
    // so each output component reads its own source component.
    const Real stf = interpolate_stf(t, t0, dt, nt, it_offset, stf_func, iev, icomp);
    atomicAdd(&field(inode,icomp), evts_terms(iev,icomp,igll) * stf);
}

/**
 * @brief viscoacoustic forward source: adds scale_kappa*S + sum_p Dfactor_k_p*G_p
 *
 * see add_forward_source_visco_ac() in sources.cpp for the formulation. One
 * thread per (event, GLL point): the NSLS+1 stf rows are shared by the whole
 * element, so every thread of an event interpolates the same S and G_p -- a
 * few redundant loads in exchange for keeping the kernel flat and atomic-free
 * of any cross-thread state.
 *
 * Unlike the host routine this does NOT hoist the G_p into a per-thread array.
 * nsls is a runtime bound, so gp[] would be dynamically indexed and land in
 * local memory: the "cache" would cost a spill store plus a spill load per
 * mechanism, to save an interpolation that is two coalesced loads and a lerp
 * off a row every thread of the event is already reading. Folding it into the
 * accumulation keeps one live scalar.
 */
__global__ void add_forward_source_visco_ac_kernel(
    View<Real,1> field,
    View<const int,2> conn,
    View<const int,1> evts_elemnts,
    View<const uint8_t,1> evts_is_force,
    View<const Real,2> evts_terms,
    View<const Real,3> stf_func,
    View<const Real,2> scale_kappa,
    View<const Real,3> Dfactor_k,
    Real t, Real t0, Real dt, int nt, int it_offset,
    int nevts, int nsls)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nevts * NGLLEM) return;

    const int igll = tid % NGLLEM;
    const int iev = tid / NGLLEM;

    const int ispec = evts_elemnts(iev);
    const int inode = conn(ispec, igll);
    const Real S = interpolate_stf(t, t0, dt, nt, it_offset, stf_func, iev, 0);

    // unfiltered when there is nothing to filter with (nsls == 0), or when the
    // event is a force source
    if(nsls == 0 || evts_is_force(iev)) {
        atomicAdd(&field(inode), evts_terms(iev,igll) * S);
        return;
    }

    Real acc = scale_kappa(ispec,igll) * S;
    for(int p = 0; p < nsls; ++p) {
        const Real gp = interpolate_stf(t, t0, dt, nt, it_offset, stf_func, iev, 1 + p);
        acc += Dfactor_k(ispec,p,igll) * gp;
    }
    atomicAdd(&field(inode), evts_terms(iev,igll) * acc);
}

/** @brief scatter-add the interpolated adjoint source time function, weighted by recv_terms, into field at each receiver's element */
__global__ void add_adjoint_source_kernel(
    View<Real,2> field,
    View<const int,2> conn,
    View<const int,1> recv_elemnts,
    View<const Real,2> recv_terms,
    View<const Real,3> stf_adj,
    Real t, Real t0, Real dt, int nt, int it_offset,
    int nrecvs, int ncomp)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nrecvs * ncomp * NGLLEM) return;

    // decode flat index into (ir, icomp, igll)
    const int igll = tid % NGLLEM;
    const int icomp = (tid / NGLLEM) % ncomp;
    const int ir = tid / (NGLLEM * ncomp);

    const int ispec = recv_elemnts(ir);
    const int inode = conn(ispec, igll);

    // recv_terms is a scalar spatial weight; each output component reads its own
    // adjoint STF component (stf_adj shaped (nrecvs, ncomp, nt) to match field).
    const Real stf = interpolate_stf(t, t0, dt, nt, it_offset, stf_adj, ir, icomp);
    atomicAdd(&field(inode,icomp), recv_terms(ir,igll) * stf);
}

} // namespace

/** @brief launch add_forward_source_kernel over all (event,component,GLL) triples */
void add_forward_source_gpu(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const Real,3> evts_terms,
                        View<const Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt, int it_offset)
{


    const int nevts = static_cast<int>(evts_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nevts <= 0 || ncomp <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    const int total = nevts * ncomp * NGLLEM;
    const int grid = (total + SRC_BLOCK - 1) / SRC_BLOCK;
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (grid <= 0) return;

    add_forward_source_kernel<<<grid, SRC_BLOCK, 0, stream>>>(
        field, conn, evts_elemnts, evts_terms, stf_func,
        t, t0, dt, nt, it_offset, nevts, ncomp);
}



/** @brief launch add_forward_source_visco_ac_kernel over all (event,GLL) pairs */
void add_forward_source_visco_ac_gpu(View<Real,1> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const uint8_t,1> evts_is_force,
                        View<const Real,2> evts_terms,
                        View<const Real,3> stf_func,
                        View<const Real,2> scale_kappa,
                        View<const Real,3> Dfactor_k,
                        Real t, Real t0, Real dt, int nt, int it_offset)
{
    const int nevts = static_cast<int>(evts_elemnts.extent(0));
    if (nevts <= 0) return;

    const int nsls = static_cast<int>(Dfactor_k.extent(1));
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    const int total = nevts * NGLLEM;
    const int grid = (total + SRC_BLOCK - 1) / SRC_BLOCK;
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (grid <= 0) return;

    add_forward_source_visco_ac_kernel<<<grid, SRC_BLOCK, 0, stream>>>(
        field, conn, evts_elemnts, evts_is_force, evts_terms, stf_func,
        scale_kappa, Dfactor_k, t, t0, dt, nt, it_offset, nevts, nsls);
}


/** @brief launch add_adjoint_source_kernel over all (receiver,component,GLL) triples */
void add_adjoint_source_gpu(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> recv_elemnts,
                        View<const Real,2> recv_terms,
                        View<const Real,3> stf_adj,
                        Real t, Real t0, Real dt, int nt, int it_offset)
{
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    if (nrecvs <= 0 || ncomp <= 0) return;

    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    const int total = nrecvs * ncomp * NGLLEM;
    const int grid = (total + SRC_BLOCK - 1) / SRC_BLOCK;
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (grid <= 0) return;

    add_adjoint_source_kernel<<<grid, SRC_BLOCK, 0, stream>>>(
        field, conn, recv_elemnts, recv_terms, stf_adj,
        t, t0, dt, nt, it_offset, nrecvs, ncomp);
}

} // namespace kernels
} // namespace WaveSem3D
