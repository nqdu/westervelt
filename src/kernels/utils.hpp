#ifndef _WAVESEM_KERNEL_UTILS_HPP
#define _WAVESEM_KERNEL_UTILS_HPP

#include "numerical.hpp"
#include "tensor.hpp"

namespace WaveSem3D
{

namespace kernels
{

/**
 * @brief Check the stability of the simulation by computing the maximum
 *        absolute value of the displacement field.
 *
 * @param f The displacement field, represented as a 1D view of Real numbers.
 * @return The maximum absolute value of the displacement field.
 */

Real get_field_abs_max(View<const Real,1> f,bool gpu_mode = false);

void apply_massinv(View<Real,1> force, View<const Real,1> rmassinv,bool gpu_mode = false);

/**
 * @brief gather the absorbing-layer dofs into / scatter them out of a flat checkpoint
 *        buffer. See utils.cpp for the full parameter list.
 */
void fill_abs_buffer(
    View<Real,2> f0,
    View<Real,2> f1,
    View<Real,2> f2,
    View<Real,3> field_abs_inner,
    int ipt_start,int elem_offset,
    View<const int,2> node_ids,
    View<const int,2> conn,
    bool write,bool gpu_mode = false
);

} // namespace kernels

} // namespace WaveSem3D 

#endif