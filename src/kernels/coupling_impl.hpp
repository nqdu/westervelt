#ifndef _WAVESEM_KERNELS_COUPLING_IMPL_HPP
#define _WAVESEM_KERNELS_COUPLING_IMPL_HPP

#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * @brief Add coupling terms from the elastic domain to the acoustic domain
 *        (solid-to-fluid displacement flux); see coupling_impl.cpp for details.
 */
void add_coupling_forces_el2ac(
    char SIMU_TYPE, int nfaces,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<Real,3> norm,
    const View<Real,2> jacoSFw,
    const View<int,2> ibool,
    const View<int,1> ig2local_el,
    const View<int,1> ig2local_ac,
    const View<bool,1> is_abs, bool ENABLE_PML,
    const View<Real,3> Rsum,
    const View<Real,3> Rtrans,
    const View<Real,2> displ,
    const View<int,1> face2pml,
    const View<Real,4> pml_coupl_xi,
    View<Real,1> ddchi);

/**
 * @brief Add coupling terms from the acoustic domain to the elastic domain
 *        (fluid-to-solid traction load); see coupling_impl.cpp for details.
 */
void add_coupling_forces_ac2el(
    char SIMU_TYPE, int nfaces,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<Real,3> norm,
    const View<Real,2> jacoSFw,
    const View<int,2> ibool,
    const View<int,1> ig2local_el,
    const View<int,1> ig2local_ac,
    const View<bool,1> is_abs, bool ENABLE_PML,
    const View<Real,3> Rsum,
    const View<Real,3> Rtrans,
    const View<Real,1> ddchi,
    const View<int,1> face2pml,
    const View<Real,3> pml_coupl_zeta,
    View<Real,2> accel);

/**
 * @brief Recursively update the acoustic-side PML coupling memory variables
 *        (driven by the boundary second time derivative of chi).
 */
void update_memory_variables_coupling_ac(
    int nfaces_pml,
    const View<Real,4> coefs,
    View<Real,2> pml_ddchi,
    View<Real,2> pml_ddchi_prev,
    View<Real,3> pml_coupl_xi);

/**
 * @brief Recursively update the elastic-side PML coupling memory variables
 *        (driven by the boundary solid displacement).
 */
void update_memory_variables_coupling_el(
    int nfaces_pml,
    const View<Real,4> coefs,
    View<Real,3> pml_displ,
    View<Real,3> pml_displ_prev,
    View<Real,4> pml_coupl_zeta);

} // namespace kernels
} // namespace WaveSem3D

#endif
