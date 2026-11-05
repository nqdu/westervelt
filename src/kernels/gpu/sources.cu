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

/*
 * The kernels below add the sources in the order of the host loops in sources.cpp:
 * one block walks the events (receivers) in turn, and its threads cover the
 * (component, GLL point) pairs of the current one. Inside one event those pairs hit
 * distinct dof entries (conn has no repeated node in an element), so a plain += is
 * safe, and the __syncthreads() between events makes every dof receive its
 * contributions in event order, as on the host. Atomics would add them in
 * whatever order the threads ran, so two events sharing a node would give
 * run-to-run noise. The serial event loop costs nothing measurable: there are few
 * sources and receivers, and NGLLEM*ncomp threads per event.
 */

/** @brief add evts_terms * stf(t) to field, event by event, see above */
__global__ void add_forward_source_kernel(
    View<Real,2> field,
    View<const int,2> conn,
    View<const int,1> evts_elemnts,
    View<const Real,3> evts_terms,
    View<const Real,3> stf_func,
    Real t, Real t0, Real dt, int nt, int it_offset,
    int nevts, int ncomp)
{
    const int npair = ncomp * NGLLEM;
    for(int iev = 0; iev < nevts; ++iev) {
        const int ispec = evts_elemnts(iev);
        for(int k = threadIdx.x; k < npair; k += blockDim.x) {
            // k = icomp*NGLLEM + igll, the host loop order
            const int icomp = k / NGLLEM, igll = k % NGLLEM;
            // evts_terms / stf_func are shaped (nevts, ncomp, ...) to match
            // field.extent(1), so each output component reads its own source component
            const Real stf = interpolate_stf(t, t0, dt, nt, it_offset, stf_func, iev, icomp);
            field(conn(ispec,igll),icomp) += evts_terms(iev,icomp,igll) * stf;
        }
        __syncthreads();
    }
}

/**
 * @brief viscoacoustic forward source: adds scale_kappa*S + sum_p Dfactor_k_p*G_p,
 *        event by event, see above
 *
 * See add_forward_source_visco_ac() in sources.cpp for the formulation. Each thread
 * takes one GLL point of the current event and accumulates in the host's order:
 * scale_kappa*S first, then the G_p terms p = 0 .. nsls-1. The host hoists the G_p
 * of an event into an array first; here they are interpolated inside the loop
 * (nsls is a runtime bound, so a per-thread array would sit in local memory), with
 * the same arithmetic, so the same values.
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
    for(int iev = 0; iev < nevts; ++iev) {
        const int ispec = evts_elemnts(iev);
        const Real S = interpolate_stf(t, t0, dt, nt, it_offset, stf_func, iev, 0);

        // unfiltered when there is nothing to filter with (nsls == 0), or when the
        // event is a force source
        const bool plain = (nsls == 0 || evts_is_force(iev));
        for(int igll = threadIdx.x; igll < NGLLEM; igll += blockDim.x) {
            if(plain) {
                field(conn(ispec,igll)) += evts_terms(iev,igll) * S;
                continue;
            }
            Real acc = scale_kappa(ispec,igll) * S;
            for(int p = 0; p < nsls; ++p) {
                const Real gp = interpolate_stf(t, t0, dt, nt, it_offset, stf_func, iev, 1 + p);
                acc += Dfactor_k(ispec,p,igll) * gp;
            }
            field(conn(ispec,igll)) += evts_terms(iev,igll) * acc;
        }
        __syncthreads();
    }
}

/** @brief add recv_terms * stf_adj(t) to field, receiver by receiver, see above */
__global__ void add_adjoint_source_kernel(
    View<Real,2> field,
    View<const int,2> conn,
    View<const int,1> recv_elemnts,
    View<const Real,2> recv_terms,
    View<const Real,3> stf_adj,
    Real t, Real t0, Real dt, int nt, int it_offset,
    int nrecvs, int ncomp)
{
    const int npair = ncomp * NGLLEM;
    for(int ir = 0; ir < nrecvs; ++ir) {
        const int ispec = recv_elemnts(ir);
        for(int k = threadIdx.x; k < npair; k += blockDim.x) {
            const int icomp = k / NGLLEM, igll = k % NGLLEM;
            // recv_terms is a scalar spatial weight; each output component reads its
            // own adjoint STF component (stf_adj shaped (nrecvs, ncomp, nt))
            const Real stf = interpolate_stf(t, t0, dt, nt, it_offset, stf_adj, ir, icomp);
            field(conn(ispec,igll),icomp) += recv_terms(ir,igll) * stf;
        }
        __syncthreads();
    }
}

// threads of the single block: one per (component, GLL point) of an event, capped at
// SRC_BLOCK (the kernels stride over the rest)
inline int src_threads(int npair)
{
    return npair < SRC_BLOCK ? ((npair + 31) / 32) * 32 : SRC_BLOCK;
}

} // namespace

/** @brief launch add_forward_source_kernel, one block in event order */
void add_forward_source_gpu(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const Real,3> evts_terms,
                        View<const Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt, int it_offset)
{
    const int nevts = static_cast<int>(evts_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));
    // a rank can legitimately hold no source; an empty launch is invalid and its
    // sticky error would surface in the next unrelated CUDA call
    if (nevts <= 0 || ncomp <= 0) return;

    auto stream = (cudaStream_t)gpu::stream_compute;
    add_forward_source_kernel<<<1, src_threads(ncomp * NGLLEM), 0, stream>>>(
        field, conn, evts_elemnts, evts_terms, stf_func,
        t, t0, dt, nt, it_offset, nevts, ncomp);
}

/** @brief launch add_forward_source_visco_ac_kernel, one block in event order */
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
    auto stream = (cudaStream_t)gpu::stream_compute;
    add_forward_source_visco_ac_kernel<<<1, src_threads(NGLLEM), 0, stream>>>(
        field, conn, evts_elemnts, evts_is_force, evts_terms, stf_func,
        scale_kappa, Dfactor_k, t, t0, dt, nt, it_offset, nevts, nsls);
}

/** @brief launch add_adjoint_source_kernel, one block in receiver order */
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

    auto stream = (cudaStream_t)gpu::stream_compute;
    add_adjoint_source_kernel<<<1, src_threads(ncomp * NGLLEM), 0, stream>>>(
        field, conn, recv_elemnts, recv_terms, stf_adj,
        t, t0, dt, nt, it_offset, nrecvs, ncomp);
}

} // namespace kernels
} // namespace WaveSem3D
