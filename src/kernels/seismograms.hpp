#ifndef _WAVESEM_KERNELS_SEISMOGRAMS_HPP
#define _WAVESEM_KERNELS_SEISMOGRAMS_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * @brief interpolate a nodal field (displ/veloc/accel) onto the receivers.
 *        See seismograms.cpp for the full parameter list.
 */
void compute_seismogram_dof(int it, View<Real,2> field,
                            View<int,2> conn,
                            View<int,1> recv_elemnts,
                            View<Real,2> recv_terms,
                            View<Real,3> seismo,bool gpu_mode = false);


/**
 * @brief interpolate an element-wise field (strain, pressure) onto the receivers.
 *        See seismograms.cpp for the full parameter list.
 */
void compute_seismogram_elemwise(int it, View<Real,3> field,
                                 View<int,1> recv_elemnts,
                                 View<Real,2> recv_terms,
                                 View<Real,3> seismo,bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
