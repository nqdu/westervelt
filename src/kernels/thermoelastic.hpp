#ifndef _WAVESEM_KERNELS_THERMOELASTIC_HPP
#define _WAVESEM_KERNELS_THERMOELASTIC_HPP

#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D {
namespace kernels {

/**
 * Thermo-acoustic-solid (TASI) coupling operators of heat.pdf (24).
 *
 * Each routine applies ONE of the coupling matrices as heat.pdf defines it --
 * positive, with no sign folded in -- and accumulates `scale` times the result.
 * The sign and any T_0 factor therefore live at the call site, where the block
 * row of heat.pdf (21) is written, rather than being buried here. This differs
 * deliberately from compute_forces_heat(), which hard-codes the minus of
 * -K_theta*theta; there is only one caller for that one, and four different
 * rows for these.
 *
 * Shapes use N for the trailing GLL extent: constants::NGLLEM on the host,
 * gpu::NGLL3PAD when gpu_mode is set.
 *
 * Element indexing follows the mechanical force kernels: `ispec` runs over the
 * MATERIAL-local elements and indexes the material arrays (kappa, rho), while
 * `ielem = ispec + offset` indexes the mesh arrays (conn, jacodet, jacomat) and
 * alpha_T.
 *
 * The three fields do not share a numbering, so every routine takes the
 * connectivity of both fields it touches -- the solvers' own `conn` members, as
 * they are. `conn_u` / `conn_chi` (ElasticSolver::conn, AcousticSolver::conn)
 * cover one region and are indexed by ispec, like kappa and rho; `conn_theta`
 * (HeatSolver::conn) covers the whole mesh and is indexed by ielem, like
 * alpha_T.
 *
 * gamma is the thermoelastic coefficient of heat.pdf (5), gamma = 3*kappa*alpha
 * with kappa the bulk modulus and alpha the linear thermal expansion
 * coefficient. It is never stored: the kernels form it at each point from the
 * material arrays themselves, and those are indexed two different ways. kappa
 * and rho belong to the solid or fluid material and take the material-local
 * `ispec`; alpha_T is MaterialHeat::xalpha_T, which spans every element and so
 * takes the mesh `ielem`.
 *
 * T_0 is never applied here. Where heat.pdf (24)/(25) puts it inside a matrix
 * (C_thetachi, Q_theta_u) the caller folds it into `scale`, exactly as it does
 * for the T_0*C_utheta^T of row 3.
 */

/**
 * @brief solid thermo-mechanical coupling, force += scale * C_utheta * theta
 *
 * C_utheta = int_Omega_s gamma (grad . N_u)^T N_theta dOmega, heat.pdf (24).
 * Physically the isotropic thermal stress -gamma*theta*delta_ij of heat.pdf (9):
 * a temperature rise pushes the solid outwards.
 *
 * Row 1 of heat.pdf (21) reads M_uu*Udd + K_uu*U - C_utheta*Theta = F_u, so a
 * caller assembling the elastic force (which carries F_u - K_uu*U) adds this
 * with scale = +1.
 *
 * @param theta      temperature perturbation, global nodal field, shape(ndof)
 * @param conn_theta element -> `theta` dof, shape(nelmnts, N), mesh ielem
 * @param conn_u     element -> `force` dof, shape(nspec, N), material-local ispec
 * @param jacodet    jacobian determinant, shape(nelmnts, N)
 * @param jacomat    inverse jacobian d(xi_a)/d(x_i), shape(nelmnts, NDIM, NDIM, N)
 * @param kappa      bulk modulus, shape(nspec, N), material-local ispec
 * @param alpha_T    thermal expansion, shape(nelmnts, N), mesh ielem
 * @param scale      multiplier applied to the result
 * @param ispec_start first material-local element
 * @param nspec_used number of elements to process
 * @param offset     ielem = ispec + offset
 * @param force      accumulated, shape(ndof, NDIM)
 */
void add_thermal_stress_force(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_u,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,2> force,
    bool gpu_mode = false);

/**
 * @brief transpose of the above, load += scale * C_utheta^T * veloc
 *
 * (C_utheta^T v)_b = int gamma N_b (grad . v) dOmega. Under GLL collocation
 * N_b(x_q) = delta_bq, so the result is nodal: w_q*J_q*gamma_q*(div v)_q. This
 * is an exact discrete transpose of add_thermal_stress_force -- both evaluate
 * the same d(N_a)/d(x_i) through the same differentiation matrix -- which is
 * what the adjoint identity test checks.
 *
 * Row 3 of heat.pdf (21) carries +T_0*C_utheta^T*Udot on the left, so a caller
 * assembling the thermal load uses scale = -T_0.
 *
 * @param veloc      solid velocity, shape(ndof_u, NDIM)
 * @param conn_u     element -> `veloc` dof, shape(nspec, N), material-local ispec
 * @param conn_theta element -> `load` dof, shape(nelmnts, N), mesh ielem
 * @param load       accumulated, shape(ndof_theta)
 */
void add_strain_rate_heat_solid(
    View<const Real,2> veloc,
    View<const int,2> conn_u,
    View<const int,2> conn_theta,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> load,
    bool gpu_mode = false);

/**
 * @brief fluid thermo-acoustic coupling, out += scale * C_chitheta * theta
 *
 * C_chitheta = int_Omega_f kappa_f^-1 gamma_f N_chi^T N_theta dOmega,
 * heat.pdf (24). Both test and trial space are the same scalar nodal space, so
 * under GLL collocation this matrix is DIAGONAL: no derivative is taken and the
 * element loop reduces to a per-point multiply, and is its own transpose. With
 * gamma_f = 3*kappa_f*alpha the bulk modulus cancels, leaving the weight
 * 3*alpha, so the routine needs only alpha_T.
 *
 * Row 2 of heat.pdf (21) carries +C_chitheta*Theta on the left, so a caller
 * assembling the acoustic force uses scale = -1.
 *
 * @param theta      temperature, shape(ndof_theta)
 * @param conn_theta element -> `theta` dof, shape(nelmnts, N), mesh ielem
 * @param conn_chi   element -> `out` dof, shape(nspec, N), material-local ispec
 * @param alpha_T    thermal expansion, shape(nelmnts, N), mesh ielem
 * @param out        accumulated, shape(ndof_chi)
 */
void add_thermo_acoustic_coupling(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_chi,
    View<const Real,2> jacodet,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> out,
    bool gpu_mode = false);

/**
 * @brief fluid strain-rate heating, out += scale * (C_thetachi / T_0) * chi
 *
 * C_thetachi = int_Omega_f (gamma_f T_0 / rho_f) (grad N_theta)^T (grad N_chi)
 * dOmega, heat.pdf (24). Same grad-grad structure as the conduction operator
 * K_theta, with an isotropic scalar coefficient in place of the conductivity
 * tensor, so it is symmetric.
 *
 * The routine applies C_thetachi / T_0, with coefficient
 * gamma_f/rho_f = 3*kappa_f*alpha/rho_f; the caller supplies the T_0. Row 3 of
 * heat.pdf (21) carries -C_thetachi*Xdot on the left, so a caller assembling the
 * thermal load uses scale = +T_0.
 *
 * @param chi        acoustic potential (rate), shape(ndof_chi)
 * @param conn_chi   element -> `chi` dof, shape(nspec, N), material-local ispec
 * @param conn_theta element -> `out` dof, shape(nelmnts, N), mesh ielem
 * @param kappa      fluid bulk modulus, shape(nspec, N), material-local ispec
 * @param rho        fluid density, shape(nspec, N), material-local ispec
 * @param alpha_T    thermal expansion, shape(nelmnts, N), mesh ielem
 * @param out        accumulated, shape(ndof_theta)
 */
void add_strain_rate_heat_fluid(
    View<const Real,1> chi,
    View<const int,2> conn_chi,
    View<const int,2> conn_theta,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> rho,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> out,
    bool gpu_mode = false);

/**
 * Interface operators of heat.pdf (25), integrated over the fluid-solid surface
 * Gamma_I. Both are scatter/gather pairs about the surface normal and are exact
 * discrete transposes of one another, which the adjoint test pins down.
 *
 * Each field is reached through its OWN side of the surface: the scalar field
 * through side 1 (face_ielem1/gll_nodes1, the fluid element) and the vector
 * field through side 2 (face_ielem2/gll_nodes2, the solid element). Each comes
 * with its connectivity and an offset turning the mesh element into a row of
 * it: row = face_ielem - offset. The mesher orders the two sides point by point
 * (get_discon.cpp), so igll2 names the same node on both.
 *
 * The optional coefficient is gamma_f = 3*kappa*alpha, read on side 1: `kappa`
 * at ispec = face_ielem1 - offset_kappa and `alpha_T` at the mesh element
 * face_ielem1. An empty `kappa` means a unit coefficient. Q_uchi carries none and
 * Q_theta_u carries gamma_f*T_0 (T_0 in `scale`), and that is the only
 * difference between the two -- hence one routine each way rather than four.
 *
 * `norm` points from side 1 to side 2, so the caller fixes the sign of the
 * coupling through `scale`, exactly as it does for the volume operators above.
 */

/**
 * @brief scatter a surface scalar along the normal, force += scale * Q_uchi * in
 *
 * Q_uchi = int_Gamma_I N_u^T n N_chi dGamma, heat.pdf (25). Under GLL surface
 * collocation the face-point contribution is w*J_Gamma * n_i * in, so this is a
 * pure scatter with no derivative.
 *
 * @param in           scalar field read on side 1, shape(ndof_scal)
 * @param face_ielem1  side-1 mesh element of each face, shape(nfaces)
 * @param gll_nodes1   side-1 element-local GLL index, shape(nfaces, NGLLSF)
 * @param face_ielem2  side-2 mesh element of each face, shape(nfaces)
 * @param gll_nodes2   side-2 element-local GLL index, shape(nfaces, NGLLSF)
 * @param norm         unit normal, side 1 -> side 2, shape(nfaces, NGLLSF, NDIM)
 * @param jacoSFw      surface jacobian * quadrature weight, shape(nfaces, NGLLSF)
 * @param conn_scal    element -> `in` dof, row = face_ielem1 - offset_scal
 * @param offset_scal  mesh element of conn_scal's row 0
 * @param conn_vec     element -> `force` dof, row = face_ielem2 - offset_vec
 * @param offset_vec   mesh element of conn_vec's row 0
 * @param kappa        fluid bulk modulus, shape(nspec_f, N); empty means coefficient 1
 * @param alpha_T      thermal expansion, shape(nelmnts, N); unused when kappa is empty
 * @param offset_kappa ispec = face_ielem1 - offset_kappa, for `kappa`
 * @param force        written on side 2, accumulated, shape(ndof_vec, NDIM)
 */
void add_interface_normal_scatter(
    View<const Real,1> in,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal,
    int offset_scal,
    View<const int,2> conn_vec,
    int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    int offset_kappa,
    Real scale,
    View<Real,2> force,
    bool gpu_mode = false);

/**
 * @brief gather the normal component of a vector field, out += scale * Q_uchi^T * displ
 *
 * The exact discrete transpose of add_interface_normal_scatter: the face-point
 * contribution is w*J_Gamma * (n . displ). With the gamma_f coefficient and
 * scale carrying T_0 this is Q_theta_u of heat.pdf (25); with kappa empty it is
 * Q_uchi^T. Arguments as for the scatter, with the data flow reversed.
 *
 * @param displ       vector field read on side 2, shape(ndof_vec, NDIM)
 * @param out         written on side 1, accumulated, shape(ndof_scal)
 */
void add_interface_normal_gather(
    View<const Real,2> displ,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal,
    int offset_scal,
    View<const int,2> conn_vec,
    int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    int offset_kappa,
    Real scale,
    View<Real,1> out,
    bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
