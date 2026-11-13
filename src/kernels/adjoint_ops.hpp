#ifndef _WSEM_KERNELS_ADJOINT_OPS_HPP
#define _WSEM_KERNELS_ADJOINT_OPS_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * Small helpers for the adjoint kernel driver (src/adjoint). They prepare the fields
 * the Frechet kernels of frechet_el.hpp / frechet_ac.hpp read and that no solver
 * keeps by itself. Shapes use N for the trailing GLL extent: constants::NGLLEM on the
 * host, gpu::NGLL3PAD under gpu_mode, like the rest of src/kernels.
 */

/**
 * @brief the physical memory variables of a Newmark viscoelastic run
 *
 * Under Newmark the solid's att_eps holds the shifted variable b = att + r_p * s,
 * r_p = c1_p / c0_p (see ViscoElastic in constituitive.hpp), while the kernels need
 * att itself. With s the strain of the same step,
 *
 *     att(ispec,p,c,q) = b(ispec,p,c,q) - r_p * s(ispec,c,q).
 *
 * @param att_b    shifted memory variables, shape(nspec,NSLS,6,N)
 * @param strain   strain of the same step, Voigt, shape(nspec,6,N)
 * @param mem_coef Newmark coefficients (c0,c1,c2), shape(NSLS,3)
 * @param att      OUT physical memory variables, shape(nspec,NSLS,6,N)
 */
void unshift_att_memory_el(
    View<const Real,4> att_b,
    View<const Real,3> strain,
    View<const Real,2> mem_coef,
    View<Real,4> att,
    bool gpu_mode = false);

/**
 * @brief full displacement gradient ds(ispec,i,j,q) = d u_i / d x_j of a nodal field
 *
 * The unstretched gradient everywhere, PML elements included, without the
 * wavefield-injection jump (an adjoint run has none).
 *
 * @param displ   nodal displacement, shape(ndof,NDIM)
 * @param jacomat inverse Jacobian of the whole mesh, shape(nelmnts,NDIM,NDIM,N)
 * @param conn    connectivity of this material, shape(nspec,N)
 * @param offset  ispec + offset is the mesh element
 * @param ds      OUT, shape(nspec,NDIM,NDIM,N)
 */
void compute_displ_grad_el(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2> conn,
    int offset,
    View<Real,4> ds,
    bool gpu_mode = false);

/**
 * @brief the same gradient of an element-wise field, e.g. the fluid displacement
 *        grad(chi)/rho of AcousticSolver::displ
 *
 * @param u       element-wise vector field, shape(nspec,NDIM,N)
 * @param jacomat inverse Jacobian of the whole mesh, shape(nelmnts,NDIM,NDIM,N)
 * @param offset  ispec + offset is the mesh element
 * @param ds      OUT, shape(nspec,NDIM,NDIM,N)
 */
void compute_displ_grad_elem(
    View<const Real,3> u,
    View<const Real,4> jacomat,
    int offset,
    View<Real,4> ds,
    bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
