#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D {
namespace kernels {


/**
 * @brief conductive flux -div(k grad T) for the heat solver, accumulated into `force`.
 *        See heat_eq.cpp for the full parameter list.
 */
void compute_forces_heat(
    View<const Real,1> temperature,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> conductivity,
    int ispec_start, int nspec_used,
    View<Real,1> force,
    bool gpu_mode);

} // namespace kernels
} // namespace WaveSem3D