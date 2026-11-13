#include "tensor.hpp"
#include "constants.hpp"

namespace WaveSem3D
{
namespace kernels
{
// Device counterparts of the routines below; the real kernels live in gpu/sources.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.

// gpu stubs
void add_forward_source_gpu(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const Real,3> evts_terms,
                        View<const Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt, int it_offset)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void add_forward_source_visco_ac_gpu(View<Real,1> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const uint8_t,1> evts_is_force,
                        View<const Real,2> evts_terms,
                        View<const Real,3> stf_func,
                        View<const Real,2> scale_kappa,
                        View<const Real,3> Dfactor_k,
                        Real t, Real t0, Real dt, int nt, int it_offset)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void add_adjoint_source_gpu(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> recv_elemnts,
                        View<const Real,2> recv_terms,
                        View<const Real,3> stf_adj,
                        Real t, Real t0, Real dt, int nt, int it_offset)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

namespace {

// floored index of t into the source-time-function grid [t0, t0+(nt-1)*dt];
// returns -1 if t falls outside the interpolable range
/**
 * @brief floored index of t into the source-time-function grid [t0, t0+(nt-1)*dt].
 *
 * @param t  time to locate, in solver units
 * @param t0 grid origin (the solver's t0_), usually negative so the source ramps up before 0
 * @param dt grid spacing; the stf is tabulated on the RUN's own time step, so a
 *           different dt means a differently sampled stf, not a resampling of one table
 * @param nt number of tabulated samples
 * @return the left bracketing index it, such that t lies in [t_it, t_it+1); -1 when t
 *         is outside the interpolable range, or when dt <= 0 / nt < 2
 */
inline int stf_index(Real t, Real t0, Real dt, int nt)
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

// linearly interpolate stf(isrc,idim,:) at time t (0 outside the range)
/**
 * @brief linearly interpolate one source-time-function trace at time t.
 *
 * Linear, so O(dt^2) per evaluation. Newmark only ever asks for grid nodes, where the
 * interpolation is exact; the RK stages fall strictly between nodes and do pay it.
 *
 * The grid is the whole run's, samples 0 .. nt-1 at t0 + i*dt, but `stf` holds only
 * the window that starts at sample it_offset (the solver loads one chunk at a time).
 * Index and weight are computed on the global grid, so a window gives the same
 * value, bit for bit, as the whole table would.
 *
 * @param t    time to evaluate at; RK stage times are t + gamma_i*dt
 * @param t0   grid origin (the solver's t0_)
 * @param dt   grid spacing (the solver's dt_)
 * @param nt   number of samples of the whole grid
 * @param it_offset global index of stf(:,:,0)
 * @param stf  source time functions, shape(nsrc,ncomp,len), samples it_offset ..
 * @param isrc source index
 * @param idim component index
 * @return the interpolated value; exactly 0 outside the grid, so a source that has
 *         not switched on yet contributes nothing rather than clamping, and 0
 *         outside the window (the solver loads the window that covers t first)
 */
inline Real interpolate_stf(Real t, Real t0, Real dt, int nt, int it_offset,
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

// upper bound on the number of SLS mechanisms, so the per-event G_p buffer can live
// on the stack (and in registers on the device). Matches AttenOpt::MAX_NSLS.
constexpr int MAX_SLS_SRC = 16;

} // namespace


using constants::NGLLEM;
using constants::NDIM;

/**
 * @brief  Add forward source terms to field at time t
 * @param field field to be updated with source terms; shape (ndof,ncomp), where ncomp is 1 for scalar output and NDIM for vector output
 * @param conn connectivity array of shape (nspec, NGLLEM) mapping (ispec,igll) to global dof index
 * @param evts_elemnts array of shape (nevts) mapping iev to ispec where source is applied
 * @param evts_terms array of shape (nevts,ncomp,NGLLEM) of interpolation weights for each source point and direction
 * @param stf_func array of shape (nevts,ncomp,nt) of source time functions for each source point and direction
 * @param t current time
 * @param t0 initial time
 * @param dt time step
 * @param nt number of samples of the whole stf grid
 * @param it_offset global index of the first sample held in the stf array
 */
void add_forward_source(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const Real,3> evts_terms,
                        View<const Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt, int it_offset, bool gpu_mode)
{
    if(gpu_mode) {
        kernels::add_forward_source_gpu(field, conn, evts_elemnts, evts_terms, stf_func, t, t0, dt, nt, it_offset);
        return;
    }

    const int nevts = static_cast<int>(evts_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));

    for(int iev = 0; iev < nevts; ++iev) {
        const int ispec = evts_elemnts(iev);

        // evts_terms and stf_func are shaped (nevts, ncomp, ...) to match
        // field.extent(1), so each output component reads its own source component.
        for(int icomp = 0; icomp < ncomp; ++icomp) {
            const Real stf = interpolate_stf(t, t0, dt, nt, it_offset, stf_func, iev, icomp);

            for(int igll = 0; igll < NGLLEM; ++igll) {
                const int inode = conn(ispec,igll);
                field(inode,icomp) += evts_terms(iev,icomp,igll) * stf;
            }
        }
    }
}

/**
 * @brief viscoacoustic forward source, with the compliance filter applied per GLL point.
 *
 * Dividing the viscoacoustic equation by M carries the source with it (CPML.pdf 7.4),
 * s -> J*s, and J varies inside the source element, so what multiplies the spatial
 * weight w_j is a DIFFERENT time series at every GLL point,
 *
 *     S'_j(t) = scale_kappa(ispec,j) S(t) + sum_p Dfactor_k(ispec,p,j) G_p(t),
 *     G_p     = exp(-w_p t) H(t) * S(t).
 *
 * The relaxation frequencies are global, so the G_p do not depend on j: only NSLS+1
 * scalar time series are tabulated per event, and the j-dependence is rebuilt here
 * from the material arrays.
 *
 * This is the acoustic solver's only forward-source path, attenuating or not: with
 * Dfactor_k empty it degenerates to evts_terms * S(t), i.e. add_forward_source() for
 * a scalar field. Keeping one path matters because the skip below must not depend on
 * whether the fluid attenuates.
 *
 * @param field       ddchi accumulator, shape (ndof)
 * @param conn        connectivity, shape (nspec,N) mapping (ispec,igll) to a dof
 * @param evts_elemnts source element of each event, shape (nevts)
 * @param evts_is_force shape (nevts), 1 for a force source. Those are added
 *                    unfiltered: J*s = div(F) - J*Q, so the M and the J cancel on
 *                    div(F) and only the pressure source Q carries the compliance
 * @param evts_terms  spatial weights, shape (nevts,NGLLEM); ONE row per event, the
 *                    material factors are applied below rather than folded in here
 * @param stf_func    shape (nevts,NSLS+1,nt): row 0 is S, row 1+p is G_p. Without
 *                    attenuation there is only row 0
 * @param scale_kappa J_U/J_0 per point, shape (nspec,N); EMPTY without attenuation
 * @param Dfactor_k   J_R a_p w_p / J_0 per point, shape (nspec,NSLS,N); empty too,
 *                    and its extent(1) is what selects the unfiltered branch
 * @param t current time; t0, dt, nt describe the whole stf grid, and it_offset is
 *          the global index of the first sample stf_func holds
 * @param gpu_mode dispatch to the CUDA implementation
 */
void add_forward_source_visco_ac(View<Real,1> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const uint8_t,1> evts_is_force,
                        View<const Real,2> evts_terms,
                        View<const Real,3> stf_func,
                        View<const Real,2> scale_kappa,
                        View<const Real,3> Dfactor_k,
                        Real t, Real t0, Real dt, int nt, int it_offset, bool gpu_mode)
{
    if(gpu_mode) {
        kernels::add_forward_source_visco_ac_gpu(
            field, conn, evts_elemnts, evts_is_force, evts_terms, stf_func,
            scale_kappa, Dfactor_k, t, t0, dt, nt, it_offset
        );
        return;
    }

    const int nevts = static_cast<int>(evts_elemnts.extent(0));

    // 0 when the fluid does not attenuate: the material views are then default
    // constructed, and stf_func carries only its row 0
    const int nsls = static_cast<int>(Dfactor_k.extent(1));

    // G_p at time t: shared by every point of the element, so interpolated once
    Real gp[MAX_SLS_SRC];

    for(int iev = 0; iev < nevts; ++iev) {
        const int ispec = evts_elemnts(iev);
        const Real S = interpolate_stf(t, t0, dt, nt, it_offset, stf_func, iev, 0);

        // Unfiltered when there is nothing to filter with (nsls == 0), or when the
        // event is a force source: J*s = div(F) - J*Q, so the M and the J cancel
        // on div(F).
        if(nsls == 0 || evts_is_force(iev)) {
            for(int igll = 0; igll < NGLLEM; ++igll) {
                field(conn(ispec,igll)) += evts_terms(iev,igll) * S;
            }
            continue;
        }

        for(int p = 0; p < nsls; ++p) {
            gp[p] = interpolate_stf(t, t0, dt, nt, it_offset, stf_func, iev, 1 + p);
        }

        for(int igll = 0; igll < NGLLEM; ++igll) {
            Real acc = scale_kappa(ispec,igll) * S;
            for(int p = 0; p < nsls; ++p) {
                acc += Dfactor_k(ispec,p,igll) * gp[p];
            }
            field(conn(ispec,igll)) += evts_terms(iev,igll) * acc;
        }
    }
}

/**
 * @brief  Add adjoint source terms to field at time t
 * @param field field to be updated with source terms; shape (ndof,ncomp), where ncomp is 1 for scalar output and NDIM for vector output
 * @param conn connectivity array of shape (nspec, NGLLEM) mapping (ispec,igll) to global dof index
 * @param recv_elemnts array of shape (nrecvs) mapping ir to ispec where receiver is located
 * @param recv_terms array of shape (nrecvs,NGLLEM) of interpolation weights for each receiver point
 * @param stf_adj array of shape (nrecvs,NDIM,nt) of adjoint source time functions for each receiver point and direction
 * @param t current time
 * @param t0 initial time
 * @param dt time step
 * @param nt number of samples of the whole stf grid
 * @param it_offset global index of the first sample held in the stf array
 */
void add_adjoint_source(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> recv_elemnts,
                        View<const Real,2> recv_terms,
                        View<const Real,3> stf_adj,
                        Real t, Real t0, Real dt, int nt, int it_offset, bool gpu_mode)
{

    if(gpu_mode) {
        kernels::add_adjoint_source_gpu(field, conn, recv_elemnts, recv_terms, stf_adj, t, t0, dt, nt, it_offset);
        return;
    }

    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));

    for(int ir = 0; ir < nrecvs; ++ir) {
        const int ispec = recv_elemnts(ir);

        // recv_terms is a scalar interpolation weight (no direction index); each
        // output component reads its own adjoint STF component (stf_adj is shaped
        // (nrecvs, ncomp, nt) to match field.extent(1)).
        for(int icomp = 0; icomp < ncomp; ++icomp) {
            const Real stf = interpolate_stf(t, t0, dt, nt, it_offset, stf_adj, ir, icomp);

            for(int igll = 0; igll < NGLLEM; ++igll) {
                const int inode = conn(ispec,igll);
                field(inode,icomp) += recv_terms(ir,igll) * stf;
            }
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D
