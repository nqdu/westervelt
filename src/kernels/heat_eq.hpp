#ifndef _WSEM_KERNELS_HEAT_EQ_HPP
#define _WSEM_KERNELS_HEAT_EQ_HPP

#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D {
namespace kernels {


/**
 * @brief conductive flux for the heat solver, accumulated into `force` as
 *        -K_theta*theta with K_theta the POSITIVE conductivity matrix of heat.pdf (35).
 *        The sign matches the elastic/acoustic force kernels, so heat loads can be
 *        added on top without a rescale. See heat_eq.cpp for the full parameter list.
 *        `k_off` is the optional off-diagonal conductivity (kxy, kxz, kyz); an empty
 *        view (extent(0) == 0) selects the diagonal-only path, unchanged bit for bit.
 */
void compute_forces_heat(
    View<const Real,1> temperature,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> conductivity,
    View<const Real,3> k_off,
    int ispec_start, int nspec_used,
    View<Real,1> force,
    bool gpu_mode);

} // namespace kernels
} // namespace WaveSem3D

#endif // _WSEM_KERNELS_HEAT_EQ_HPP
