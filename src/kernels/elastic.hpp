#ifndef _WSEM_KERNELS_ELASTIC_HPP
#define _WSEM_KERNELS_ELASTIC_HPP

#include "tensor.hpp"
#include "kernels/constituitive.hpp"

#include <cstdint>

namespace WaveSem3D
{
namespace kernels
{

/**
 * Shapes in this header use N for the trailing GLL extent: N == constants::NGLLEM on
 * the host, gpu::NGLL3PAD when gpu_mode is set.
 * Under Newmark pml_N and pml_M hold the shifted histories c0 X + c1 g,
 * and both RHS views are empty. RK uses the physical tensors and their RHS.
 * Full parameter documentation lives beside each definition in elastic.cpp / elastic_pml.cpp.
 */

/**
 * @brief Voigt strain at every GLL point of the regular (non-PML) elements.
 *        See elastic.cpp for the full parameter list.
 */
void compute_strain_el(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const int,1> elem_look_up_wd,
                       View<const int,2> conn_wd,
                       View<const Real,3> displ_wd,
                       View<Real,3> strain,
                       int ispec_start, int nspec_used,
                       int offset,
                       bool gpu_mode = false
);

/**
 * @brief Voigt strain inside the PML: advances (Newmark) or differentiates (RK) the
 *        strain-side memory tensor N, then applies the coordinate stretch.
 *        See elastic_pml.cpp for the full parameter list.
 */
void compute_pml_strain_el(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const Real,4> pml_time_coef,
                       View<const Real,3> Rsum,
                       View<const Real,3> Rtrans,
                       View<Real,3> strain,
                       View<Real,4> pml_N,
                       View<Real,4> pml_N_rhs,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml,
                       const bool is_rk,
                       bool gpu_mode = false);

/**
 * @brief internal force of the regular (non-PML) elements from a given strain,
 *        accumulated into `force`. The solvers call compute_internal_force_el, which
 *        forms the strain as well. See elastic.cpp for the full parameter list.
 */
template<typename ConstitutiveModel>
void compute_internal_force_from_strain_el(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset,bool gpu_mode = false);


/**
 * @brief internal force inside the PML from a given (stretched) strain; also advances
 *        (Newmark) or differentiates (RK) the stress-side memory tensor M. The solvers call
 *        compute_pml_internal_force_el, which forms the strain as well. See elastic_pml.cpp
 *        for the full parameter list.
 */
template<typename ConstitutiveModel>
void compute_pml_internal_force_from_strain_el(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<Real,4> pml_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode = false);


/**
 * @brief strain and internal force of the regular elements in one pass. Same result as
 *        compute_strain_el followed by compute_internal_force_from_strain_el; strain is still
 *        written. See elastic.cpp.
 */
template<typename ConstitutiveModel>
void compute_internal_force_el(
    const ConstitutiveModel& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3>       strain,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief strain and internal force inside the PML in one call. Strain is always written.
 * @param pml_mask Optional Newmark mask on CPU and CUDA/HIP, one byte per absorbing
 *        element.
 *        Inactive N histories are left untouched. Inactive M histories must start at
 *        zero and remain zero. An empty mask enables all directions.
 */
template<typename ConstitutiveModel>
void compute_pml_internal_force_el(
    const ConstitutiveModel& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> strain,
    View<Real,4> pml_N,
    View<Real,4> pml_N_rhs,
    View<Real,4> pml_M,
    View<Real,4> pml_M_rhs,
    View<Real,2> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode = false,
    View<const uint8_t,1> pml_mask = {});

} // namespace kernels
} // namespace WaveSem3D

#endif
