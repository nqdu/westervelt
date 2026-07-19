#include "tensor.hpp"
#include "constants.hpp"

namespace WaveSem3D
{
namespace kernels
{

// gpu stubs
void add_forward_source_gpu(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const Real,3> evts_terms,
                        View<const Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt)
#ifndef USE_GPU
{}
#else
;
#endif

void add_adjoint_source_gpu(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> recv_elemnts,
                        View<const Real,2> recv_terms,
                        View<const Real,3> stf_adj,
                        Real t, Real t0, Real dt, int nt)
#ifndef USE_GPU
{}
#else
;
#endif

namespace {

// floored index of t into the source-time-function grid [t0, t0+(nt-1)*dt];
// returns -1 if t falls outside the interpolable range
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
inline Real interpolate_stf(Real t, Real t0, Real dt, int nt,
                     View<const Real,3> stf, int isrc, int idim)
{
    const int it = stf_index(t, t0, dt, nt);
    if(it < 0) {
        return 0.0;
    }

    const Real coef = (t - (t0 + it * dt)) / dt;
    return stf(isrc,idim,it) + coef * (stf(isrc,idim,it + 1) - stf(isrc,idim,it));
}

} // namespace


using constants::NGLLEM;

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
 * @param nt number of time steps
 */
void add_forward_source(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const Real,3> evts_terms,
                        View<const Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt,bool gpu_mode)
{
    if(gpu_mode) {
        kernels::add_forward_source_gpu(field, conn, evts_elemnts, evts_terms, stf_func, t, t0, dt, nt);
        return;
    }

    const int nevts = static_cast<int>(evts_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));

    for(int iev = 0; iev < nevts; ++iev) {
        const int ispec = evts_elemnts(iev);

        // evts_terms and stf_func are shaped (nevts, ncomp, ...) to match
        // field.extent(1), so each output component reads its own source component.
        for(int icomp = 0; icomp < ncomp; ++icomp) {
            const Real stf = interpolate_stf(t, t0, dt, nt, stf_func, iev, icomp);

            for(int igll = 0; igll < NGLLEM; ++igll) {
                const int inode = conn(ispec,igll);
                field(inode,icomp) += evts_terms(iev,icomp,igll) * stf;
            }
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
 * @param nt number of time steps
 */
void add_adjoint_source(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> recv_elemnts,
                        View<const Real,2> recv_terms,
                        View<const Real,3> stf_adj,
                        Real t, Real t0, Real dt, int nt,bool gpu_mode)
{

    if(gpu_mode) {
        kernels::add_adjoint_source_gpu(field, conn, recv_elemnts, recv_terms, stf_adj, t, t0, dt, nt);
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
            const Real stf = interpolate_stf(t, t0, dt, nt, stf_adj, ir, icomp);

            for(int igll = 0; igll < NGLLEM; ++igll) {
                const int inode = conn(ispec,igll);
                field(inode,icomp) += recv_terms(ir,igll) * stf;
            }
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D
