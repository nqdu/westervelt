#ifndef _WSEM_KERNELS_ACOUSTIC_HPP
#define _WSEM_KERNELS_ACOUSTIC_HPP

#include "tensor.hpp"
#include "numerical.hpp"

#include <cstdint>

namespace WaveSem3D
{
namespace kernels
{

/**
 * Shapes in this header use N for the trailing GLL extent: N == constants::NGLLEM on
 * the host, gpu::NGLL3PAD when gpu_mode is set. Full per-parameter documentation,
 * including how WSEM_USE_CURVSYS and is_rk change the array shapes and meanings, lives
 * beside each definition in acoustic.cpp / acoustic_pml.cpp.
 */

/**
 * @brief fluid displacement u = grad(chi)/rho at the regular (non-PML) elements.
 *        See acoustic.cpp for the full parameter list.
 */
void compute_displ_ac(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    View<Real,3>       displ,
    int ispec_start,
    int nspec_used,
    int offset,
    bool gpu_mode = false
);

/**
 * @brief fluid displacement inside the PML: advances (Newmark) or differentiates (RK)
 *        the memory vector N, then applies the coordinate stretch.
 *        See acoustic_pml.cpp for the full parameter list.
 */
void compute_pml_displ_ac(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3>       displ,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    int ispec_start,
    int nspec_used,
    int offset,
    int offset_pml,
    const bool is_rk, bool gpu_mode = false
);

/**
 * @brief weak-form divergence of a given fluid displacement, accumulated into `force`.
 *        The solvers call compute_internal_force_ac, which forms the displacement from
 *        chi as well. See acoustic.cpp for the full parameter list.
 */
void compute_internal_force_from_displ_ac(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset,bool gpu_mode = false);

/**
 * @brief attenuation memory force, the second right-hand-side term of CPML.pdf (7.18).
 *        Element-wise, so M_R is never assembled. See acoustic.cpp for the details.
 */
void compute_att_force_ac(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,2> mem_coef,
    View<const Real,3> Dfactor_k,
    View<const Real,2> xkappa,
    View<const Real,2> jacodet,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd_prev,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset,bool is_rk,bool gpu_mode = false);

/**
 * @brief RK right-hand side of the memory-variable ODE, CPML.pdf (7.12), with the
 *        interface jump of (8.17) added on the negative side.
 *        See acoustic.cpp for the details.
 */
void compute_att_ddchi_rhs_ac(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd,
    View<Real,3>       att_ddchi_rhs,
    bool gpu_mode = false);

/**
 * @brief advance the memory variables g^p one Newmark step, CPML.pdf (7.15) line 4,
 *        with the interface jump of (8.17). See acoustic.cpp for the details.
 */
void update_att_ddchi_ac(
    View<Real,3>       att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd_prev,
    View<const Real,3> ddchi_wd,
    bool gpu_mode = false);

/**
 * @brief fluid internal force inside the PML from a given (stretched) displacement; also
 *        advances (Newmark) or differentiates (RK) the stress-side memory vector M. The
 *        solvers call compute_pml_internal_force_ac, which forms the displacement as well.
 *        See acoustic_pml.cpp for the details.
 */
void compute_pml_internal_force_from_displ_ac(
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const Real,3> displ,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,const bool is_rk,bool gpu_mode = false);


/**
 * @brief fluid displacement and internal force of the regular elements in one pass.
 *        Same result as compute_displ_ac followed by compute_internal_force_from_displ_ac; displ
 *        is still written. See acoustic.cpp.
 */
void compute_internal_force_ac(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,2> chi_wd,
    View<Real,3>       displ,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief fluid displacement and internal force inside the PML in one pass.
 *        Newmark stores shifted N and M histories. RK stores the physical state and
 *        writes its derivatives to pml_N_rhs and pml_M_rhs, empty under Newmark.
 * @param pml_mask Optional Newmark mask on CPU and CUDA/HIP, one byte per absorbing
 *        element. Inactive N histories are untouched and inactive M must start at zero.
 *        An empty mask enables all directions. Displacement is always written.
 */
void compute_pml_internal_force_ac(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,2> chi_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3> displ,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    View<Real,3> pml_M,
    View<Real,3> pml_M_rhs,
    View<Real,1> force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,
    const bool is_rk,
    bool gpu_mode = false,
    View<const uint8_t,1> pml_mask = {});

} // namespace kernels
} // namespace WaveSem3D

#endif
