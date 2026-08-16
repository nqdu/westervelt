#ifndef _WSEM_KERNELS_COUPLING_HPP
#define _WSEM_KERNELS_COUPLING_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * @brief Add coupling terms from the elastic domain to the acoustic domain
 *        (solid-to-fluid displacement flux); see coupling_impl.cpp for details.
 */
void add_coupling_forces_el2ac(
    char SIMU_TYPE,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> displ,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,4> pml_coupl_xi,
    View<Real,4> pml_coupl_xi_rhs,
    View<Real,3> pml_displ,
    View<Real,1> force_ac,
    const bool is_rk,
    bool gpu_mode);

/**
 * @brief Add coupling terms from the acoustic domain to the elastic domain
 *        (fluid-to-solid traction load); see coupling_impl.cpp for details.
 */
void add_coupling_forces_ac2el(
    char SIMU_TYPE,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
     bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,1> ddchi,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,3> pml_coupl_zeta,
    View<Real,3> pml_coupl_zeta_rhs,
    View<Real,2> pml_ddchi,
    View<Real,2> force_el,
    const bool is_rk,
    bool gpu_mode);

// /**
//  * @brief Recursively update the acoustic-side PML coupling memory variables
//  *        (driven by the boundary second time derivative of chi).
//  */
// void update_memory_variables_coupling_ac(
//     View<const Real,4> coefs,
//     View<Real,2> pml_ddchi,
//     View<Real,2> pml_ddchi_prev,
//     View<Real,3> pml_coupl_xi,bool gpu_mode = false);

// /**
//  * @brief Recursively update the elastic-side PML coupling memory variables
//  *        (driven by the boundary solid displacement).
//  */
// void update_memory_variables_coupling_el(
//     View<const Real,4> coefs,
//     View<Real,3> pml_displ,
//     View<Real,3> pml_displ_prev,
//     View<Real,4> pml_coupl_zeta,bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
