#ifndef _WSEM_KERNELS_HALO_HPP
#define _WSEM_KERNELS_HALO_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D {

namespace kernels {

/**
 * @brief gather the dofs shared with MPI neighbours into a contiguous send buffer.
 *        See halo.cpp for the full parameter list.
 */
void halo_pack_buffer(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data,bool gpu_mode = false
);

/**
 * @brief scatter a received halo buffer back onto the shared dofs, ACCUMULATING.
 *        See halo.cpp for the full parameter list.
 */
void halo_unpack_buffer(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data,bool gpu_mode = false);

} // namespace kernel
} // namespace WaveSem3D

#endif // _WSEM_KERNELS_HALO_HPP
