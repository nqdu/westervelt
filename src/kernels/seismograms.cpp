#include "kernels/seismograms.hpp"
#include "constants.hpp"

namespace WaveSem3D
{
namespace kernels
{
// Device counterparts of the routines below; the real kernels live in gpu/seismograms.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.

// gpu stubs 

void compute_seismogram_dof_gpu(int it, View<Real,2> field,
                            View<int,2> conn,
                            View<int,1> recv_elemnts,
                            View<Real,2> recv_terms,
                            View<Real,3> seismo)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif


void compute_seismogram_elemwise_gpu(int it, View<Real,3> field,
                                 View<int,1> recv_elemnts,
                                 View<Real,2> recv_terms,
                                 View<Real,3> seismo)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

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
                            View<Real,3> seismo,bool gpu_mode)
{
    if(gpu_mode) {
        kernels::compute_seismogram_dof_gpu(it, field, conn, recv_elemnts, recv_terms, seismo);
        return;
    }

    constexpr int NGLLEM = constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));

    for(int irloc = 0; irloc < nrecvs; ++irloc) {
        const int ispec = recv_elemnts(irloc);
        for(int icomp = 0; icomp < ncomp; ++icomp) {
            Real total = 0;
            for(int idx = 0; idx < NGLLEM; ++idx) {
                const int inode = conn(ispec,idx);
                total += recv_terms(irloc,idx) * field(inode,icomp);
            }
            seismo(it,irloc,icomp) = total;
        }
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
                                 View<Real,3> seismo,bool gpu_mode)
{
    // run on GPU if available
    if(gpu_mode) {
        kernels::compute_seismogram_elemwise_gpu(it, field, recv_elemnts, recv_terms, seismo);
        return;
    }

    constexpr int NGLLEM = constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));
    const int ncomp = static_cast<int>(field.extent(1));

    for(int irloc = 0; irloc < nrecvs; ++irloc) {
        const int ispec = recv_elemnts(irloc);
        for(int icomp = 0; icomp < ncomp; ++icomp) {
            Real total = 0;
            for(int idx = 0; idx < NGLLEM; ++idx) {
                total += recv_terms(irloc,idx) * field(ispec,icomp,idx);
            }
            seismo(it,irloc,icomp) = total;
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D
