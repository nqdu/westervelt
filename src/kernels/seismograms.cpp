#include "kernels/seismograms.hpp"

#include "constants.hpp"

namespace WaveSem3D
{
namespace kernels
{

// ---------------------------------------------------------------------------
// acoustic seismogram kernels
// ---------------------------------------------------------------------------

void compute_seismograms_displ_ac(int it, View<Real,3> displ,
                                  View<int,1> recv_elemnts,
                                  View<Real,2> recv_terms,
                                  View<Real,3> seismo_d)
{
    constexpr int NDIM = constants::NDIM;
    constexpr int NGLLEM = constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));

    for(int ir = 0; ir < nrecvs; ++ir) {
        const int ispec = recv_elemnts(ir);
        for(int idim = 0; idim < NDIM; ++idim) {
            Real value = 0.0;
            for(int igll = 0; igll < NGLLEM; ++igll) {
                value += recv_terms(ir, igll) * displ(ispec, idim, igll);
            }

            seismo_d(it, ir, idim) = value;
        }
    }
}

void compute_seismograms_pressure_ac(int it, View<Real,1> chi,
                                     View<int,2> conn,
                                     View<int,1> recv_elemnts,
                                     View<Real,2> recv_terms,
                                     View<Real,2> seismo_p)
{
    constexpr int NGLLEM = constants::NGLLEM;
    const int nrecvs = static_cast<int>(recv_elemnts.extent(0));

    for(int ir = 0; ir < nrecvs; ++ir) {
        const int ispec = recv_elemnts(ir);

        Real value = 0.0;
        for(int igll = 0; igll < NGLLEM; ++igll) {
            const int inode = conn(ispec, igll);
            value += recv_terms(ir, igll) * chi(inode);
        }

        seismo_p(it, ir) = value;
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
                                 View<Real,3> seismo)
{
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
