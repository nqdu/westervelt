// Metal counterpart of kernels/gpu/sources.cu (gpu-portability plan 4.10): the
// MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal launchers
// (C++ compiler, -x c++), line for line with the CUDA ones.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

/// floor((t - t0)/dt) as the lower sample index for lerp, or -1 if t falls outside [t0, t0+(nt-1)*dt)
static inline int stf_index(float t, float t0, float dt, int nt)
{
    if(dt <= 0.0f || nt < 2) {
        return -1;
    }

    const float normalized_t = (t - t0) / dt;
    int it = static_cast<int>(normalized_t);
    if(static_cast<float>(it) > normalized_t) {
        --it; // floor for negative t
    }

    if(it < 0 || it >= nt - 1) {
        return -1;
    }

    return it;
}

/// linearly interpolate stf at time t on the global grid of nt samples, stf
/// holding the window from sample it_offset; 0 outside the grid or the window
static inline float interpolate_stf(float t, float t0, float dt, int nt, int it_offset,
                                    device const float *stf, uint stf_e1, uint stf_e2, int isrc, int idim)
{
    const int it = stf_index(t, t0, dt, nt);
    if(it < 0) {
        return 0.0f;
    }
    const int il = it - it_offset;
    if(il < 0 || il + 1 >= static_cast<int>(stf_e2)) {
        return 0.0f;
    }

    const float coef = (t - (t0 + it * dt)) / dt;
    return stf[(isrc * stf_e1 + idim) * stf_e2 + il] + coef * (stf[(isrc * stf_e1 + idim) * stf_e2 + (il + 1)] - stf[(isrc * stf_e1 + idim) * stf_e2 + il]);
}

/// params of add_forward_source_kernel, in launcher order: field(2), conn(2),
/// evts_elemnts(1), evts_terms(3), stf_func(3) extents, t, t0, dt, nt,
/// it_offset, nevts, ncomp
struct add_forward_source_params {
    uint field_e0, field_e1;
    uint conn_e0, conn_e1;
    uint evts_elemnts_e0;
    uint evts_terms_e0, evts_terms_e1, evts_terms_e2;
    uint stf_func_e0, stf_func_e1, stf_func_e2;
    float t, t0, dt;
    int nt, it_offset;
    int nevts, ncomp;
};

/// scatter-add the interpolated source time function, weighted by evts_terms, into field at each event's element
[[kernel]] void add_forward_source_kernel(
    device float       *field_p        [[buffer(0)]],
    device const int   *conn_p         [[buffer(1)]],
    device const int   *evts_elemnts_p [[buffer(2)]],
    device const float *evts_terms_p   [[buffer(3)]],
    device const float *stf_func_p     [[buffer(4)]],
    constant add_forward_source_params &p [[buffer(5)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device float *field = field_p;
    const uint field_e1 = p.field_e1;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const int *evts_elemnts = evts_elemnts_p;
    device const float *evts_terms = evts_terms_p;
    const uint evts_terms_e1 = p.evts_terms_e1, evts_terms_e2 = p.evts_terms_e2;
    device const float *stf_func = stf_func_p;
    const uint stf_func_e1 = p.stf_func_e1, stf_func_e2 = p.stf_func_e2;

    const int tid = blockIdx_x * blockDim_x + threadIdx_x;
    if (tid >= p.nevts * p.ncomp * NGLLEM) return;

    // decode flat index into (iev, icomp, igll)
    const int igll = tid % NGLLEM;
    const int icomp = (tid / NGLLEM) % p.ncomp;
    const int iev = tid / (NGLLEM * p.ncomp);

    const int ispec = evts_elemnts[iev];
    const int inode = conn[ispec * conn_e1 + igll];

    // evts_terms / stf_func are shaped (nevts, ncomp, ...) to match field.extent(1),
    // so each output component reads its own source component.
    const float stf = interpolate_stf(p.t, p.t0, p.dt, p.nt, p.it_offset, stf_func, stf_func_e1, stf_func_e2, iev, icomp);
    atomic_add(&field[inode * field_e1 + icomp], evts_terms[(iev * evts_terms_e1 + icomp) * evts_terms_e2 + igll] * stf);
}

/// params of add_forward_source_visco_ac_kernel, in launcher order: field(1),
/// conn(2), evts_elemnts(1), evts_is_force(1), evts_terms(2), stf_func(3),
/// scale_kappa(2), Dfactor_k(3) extents, t, t0, dt, nt, it_offset, nevts, nsls
struct add_forward_source_visco_ac_params {
    uint field_e0;
    uint conn_e0, conn_e1;
    uint evts_elemnts_e0;
    uint evts_is_force_e0;
    uint evts_terms_e0, evts_terms_e1;
    uint stf_func_e0, stf_func_e1, stf_func_e2;
    uint scale_kappa_e0, scale_kappa_e1;
    uint Dfactor_k_e0, Dfactor_k_e1, Dfactor_k_e2;
    float t, t0, dt;
    int nt, it_offset;
    int nevts, nsls;
};

/// viscoacoustic forward source: adds scale_kappa*S + sum_p Dfactor_k_p*G_p
/// (see gpu/sources.cu)
[[kernel]] void add_forward_source_visco_ac_kernel(
    device float       *field_p         [[buffer(0)]],
    device const int   *conn_p          [[buffer(1)]],
    device const int   *evts_elemnts_p  [[buffer(2)]],
    device const uchar *evts_is_force_p [[buffer(3)]],
    device const float *evts_terms_p    [[buffer(4)]],
    device const float *stf_func_p      [[buffer(5)]],
    device const float *scale_kappa_p   [[buffer(6)]],
    device const float *Dfactor_k_p     [[buffer(7)]],
    constant add_forward_source_visco_ac_params &p [[buffer(8)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device float *field = field_p;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const int *evts_elemnts = evts_elemnts_p;
    device const uchar *evts_is_force = evts_is_force_p;
    device const float *evts_terms = evts_terms_p;
    const uint evts_terms_e1 = p.evts_terms_e1;
    device const float *stf_func = stf_func_p;
    const uint stf_func_e1 = p.stf_func_e1, stf_func_e2 = p.stf_func_e2;
    device const float *scale_kappa = scale_kappa_p;
    const uint scale_kappa_e1 = p.scale_kappa_e1;
    device const float *Dfactor_k = Dfactor_k_p;
    const uint Dfactor_k_e1 = p.Dfactor_k_e1, Dfactor_k_e2 = p.Dfactor_k_e2;

    const int tid = blockIdx_x * blockDim_x + threadIdx_x;
    if (tid >= p.nevts * NGLLEM) return;

    const int igll = tid % NGLLEM;
    const int iev = tid / NGLLEM;

    const int ispec = evts_elemnts[iev];
    const int inode = conn[ispec * conn_e1 + igll];
    const float S = interpolate_stf(p.t, p.t0, p.dt, p.nt, p.it_offset, stf_func, stf_func_e1, stf_func_e2, iev, 0);

    // unfiltered when there is nothing to filter with (nsls == 0), or when the
    // event is a force source
    if(p.nsls == 0 || evts_is_force[iev]) {
        atomic_add(&field[inode], evts_terms[iev * evts_terms_e1 + igll] * S);
        return;
    }

    float acc = scale_kappa[ispec * scale_kappa_e1 + igll] * S;
    for(int q = 0; q < p.nsls; ++q) {
        const float gp = interpolate_stf(p.t, p.t0, p.dt, p.nt, p.it_offset, stf_func, stf_func_e1, stf_func_e2, iev, 1 + q);
        acc += Dfactor_k[(ispec * Dfactor_k_e1 + q) * Dfactor_k_e2 + igll] * gp;
    }
    atomic_add(&field[inode], evts_terms[iev * evts_terms_e1 + igll] * acc);
}

/// params of add_adjoint_source_kernel, in launcher order: field(2), conn(2),
/// recv_elemnts(1), recv_terms(2), stf_adj(3) extents, t, t0, dt, nt,
/// it_offset, nrecvs, ncomp
struct add_adjoint_source_params {
    uint field_e0, field_e1;
    uint conn_e0, conn_e1;
    uint recv_elemnts_e0;
    uint recv_terms_e0, recv_terms_e1;
    uint stf_adj_e0, stf_adj_e1, stf_adj_e2;
    float t, t0, dt;
    int nt, it_offset;
    int nrecvs, ncomp;
};

/// scatter-add the interpolated adjoint source time function, weighted by the
/// receiver's spatial term, into field at each receiver's element
[[kernel]] void add_adjoint_source_kernel(
    device float       *field_p        [[buffer(0)]],
    device const int   *conn_p         [[buffer(1)]],
    device const int   *recv_elemnts_p [[buffer(2)]],
    device const float *recv_terms_p   [[buffer(3)]],
    device const float *stf_adj_p      [[buffer(4)]],
    constant add_adjoint_source_params &p [[buffer(5)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device float *field = field_p;
    const uint field_e1 = p.field_e1;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const int *recv_elemnts = recv_elemnts_p;
    device const float *recv_terms = recv_terms_p;
    const uint recv_terms_e1 = p.recv_terms_e1;
    device const float *stf_adj = stf_adj_p;
    const uint stf_adj_e1 = p.stf_adj_e1, stf_adj_e2 = p.stf_adj_e2;

    const int tid = blockIdx_x * blockDim_x + threadIdx_x;
    if (tid >= p.nrecvs * p.ncomp * NGLLEM) return;

    // decode flat index into (ir, icomp, igll)
    const int igll = tid % NGLLEM;
    const int icomp = (tid / NGLLEM) % p.ncomp;
    const int ir = tid / (NGLLEM * p.ncomp);

    const int ispec = recv_elemnts[ir];
    const int inode = conn[ispec * conn_e1 + igll];

    // recv_terms is a scalar spatial weight; each output component reads its own
    // adjoint STF component (stf_adj shaped (nrecvs, ncomp, nt) to match field)
    const float stf = interpolate_stf(p.t, p.t0, p.dt, p.nt, p.it_offset, stf_adj, stf_adj_e1, stf_adj_e2, ir, icomp);
    atomic_add(&field[inode * field_e1 + icomp], recv_terms[ir * recv_terms_e1 + igll] * stf);
}

#else // the launchers

#include "kernels/metal/common.h"

namespace WaveSem3D
{
namespace kernels
{

using constants::NGLLEM;
using constants::NDIM;

constexpr int SRC_BLOCK = 256;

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

    const int total = nevts * ncomp * NGLLEM;
    const int grid = (total + SRC_BLOCK - 1) / SRC_BLOCK;
    // no work: no launch
    if (grid <= 0) return;

    gpu::metal::launch("add_forward_source_kernel", grid, SRC_BLOCK, 0)(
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

    const int total = nevts * NGLLEM;
    const int grid = (total + SRC_BLOCK - 1) / SRC_BLOCK;
    // no work: no launch
    if (grid <= 0) return;

    gpu::metal::launch("add_forward_source_visco_ac_kernel", grid, SRC_BLOCK, 0)(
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

    const int total = nrecvs * ncomp * NGLLEM;
    const int grid = (total + SRC_BLOCK - 1) / SRC_BLOCK;
    // no work: no launch
    if (grid <= 0) return;

    gpu::metal::launch("add_adjoint_source_kernel", grid, SRC_BLOCK, 0)(
        field, conn, recv_elemnts, recv_terms, stf_adj,
        t, t0, dt, nt, it_offset, nrecvs, ncomp);
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
