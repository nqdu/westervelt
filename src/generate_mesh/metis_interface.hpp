#ifndef _WAVESEM_METIS_INTERFACE_H
#define _WAVESEM_METIS_INTERFACE_H

#include "tensor.hpp"

namespace WaveSem3D {

// contact_points (last argument) has shape(num_contacts,8) = (irank,neighbor_rank,ielem,
// ielem_neighbor,c0,c1,c2,c3); see partition_metis() for the column semantics.
void
partition_metis(View<const int, 2> ibool,const uint8_t *is_abs,
                const int *imaterial_type,
                 int npart,View<const int, 2> discon_elems,
                 int* __restrict eparts,std::vector<int> &contact_points);

void create_mesh_csr(View<const int, 2> ibool, 
                     std::vector<int> &xadj_ptr, 
                    std::vector<int> &adj_indices,
                    int minsharedPoints = 1);

} // namespace WaveSem3D


#endif // _WAVESEM_METIS_INTERFACE_H