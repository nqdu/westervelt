#ifndef _WAVESEM_KERNELS_BC_IMPL_HPP
#define _WAVESEM_KERNELS_BC_IMPL_HPP

#include "tensor.hpp"
#include "numerical.hpp"   // Real

namespace WaveSem3D
{
namespace kernels
{

/**
 * @brief Apply homogeneous Dirichlet boundary condition on selected faces
 *        (clamps field to zero); see bc_impl.cpp for details.
 */
void apply_dirichlet_zero(
    View<int,1> fixed_bc_nodes,
    View<Real,2> field,bool gpu_mode = false);

/**
 *  Replace constrained rows with identity action, field(node,:) = source(node,:).
 */
void apply_dirichlet_identity(
    View<int,1> fixed_bc_nodes,
    View<const Real,2> source,
    View<Real,2> field,bool gpu_mode = false);

/**
 * @brief Apply prescribed Dirichlet values on selected faces; see bc_impl.cpp
 *        for details.
 */
void apply_dirichlet_bc(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> bc_field,
    View<Real,2> field,bool gpu_mode = false);

/**
 * @brief Apply roller boundary condition by removing the normal component
 *        of the field; see bc_impl.cpp for details.
 */
void apply_roller_bc(
    int iface_start,int nfaces,int elem_offset,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> normal_vec,
    View<Real,2> field,bool gpu_mode = false);

/**
 * @brief Apply traction boundary condition as an external acceleration load;
 *        see bc_impl.cpp for details.
 */
void apply_traction_bc(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,3> traction_vec,
    View<Real,2> field,bool gpu_mode = false);

/**
 * @brief Apply a discontinuity (internal interface) boundary condition as a
 *        mass-weighted acceleration plus traction load; see bc_impl.cpp for details.
 */
void apply_discontinuity_bc(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,2> xrho,
    View<const Real,3> accel_bc,
    View<const Real,3> trac_bc,
    View<Real,2> field,bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
