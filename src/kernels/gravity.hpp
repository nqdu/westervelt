#ifndef _WSEM_KERNELS_GRAVITY_HPP
#define _WSEM_KERNELS_GRAVITY_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * Gravity (Poisson) kernels for the elasto-gravity weak form of
 * docs/theory/Elasto_Gravity.pdf, Eq. (107):
 *
 *     int grad(phi) . grad(psi) dV + 4 pi G int rho s . grad(psi) dV
 *                                 + 4 pi G int (grad(chi)+u) . grad(psi) dV = 0
 *
 * The potential phi lives on the mesh-level node numbering (mesh.conn), so
 * every kernel scatters through conn directly; shared nodes across MPI ranks
 * are assembled afterwards. Every kernel with a `gpu_mode` flag has a device
 * variant in gpu/gravity.cu; Metal has abort stubs (gravity is refused there).
 */

/**
 * @brief y += K_phi x with K_phi = sum_e int grad(x).grad(psi) dV.
 *
 * @param x          nodal scalar, shape(ndof)
 * @param conn       mesh connectivity, shape(nspec,NGLLEM)
 * @param jacodet    jacobian determinant, shape(nspec,NGLLEM)
 * @param jacomat    jacobian matrix, shape(nspec,NDIM,NDIM,NGLLEM)
 * @param y          nodal accumulation, shape(ndof)
 * @param is_inf_elem per-element flag, shape(nspec); non-zero selects the GRL
 *                   radial basis. REQUIRED and indexed without a bounds check,
 *                   so it must cover every element the call touches.
 */
void add_poisson_stiffness(
    View<const Real,1> x,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, bool gpu_mode = false);

/**
 * @brief y += -4 pi G sum_e int rho psi dV, the reference-gravity load
 *        (nabla^2 phi0 = 4 pi G rho0 in weak form).
 *
 * At GLL collocation the mass load is diagonal: int rho psi_i = w_i J_i rho_i.
 *
 * @param rho        density at GLL points, shape(nspec,NGLLEM)
 * @param four_pi_G  4 pi G in nondimensional units
 */
void assemble_poisson_mass_source(
    View<const Real,2> rho,
    Real four_pi_G,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, bool gpu_mode = false);

/**
 * @brief y += -4 pi G sum_e int v . grad(psi) dV, the wave-field load of
 *        Eq. (107) on the fluid batch, with v = grad(chi) + u.
 *
 * ispec_start and nspec_used are in mesh numbering; v is read at
 * ispec - v_offset, so a batch-sized array can be passed directly.
 *
 * @param v          vector at GLL points, shape(nspec_v,NDIM,NGLLEM)
 * @param four_pi_G  4 pi G in nondimensional units
 * @param v_offset   mesh index of element 0 of v
 */
void assemble_poisson_grad_source(
    View<const Real,3> v,
    Real four_pi_G,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, int v_offset, bool gpu_mode = false);

/**
 * @brief The same load on the solid batch, with v = rho s formed on the fly so
 *        that no element-sized buffer is needed.
 *
 * ispec_start and nspec_used are in mesh numbering.
 *
 * @param displ         solid displacement, shape(ndof_el,NDIM)
 * @param conn_el       solid connectivity, indexed by ispec - solid_offset
 * @param solid_offset  mesh index of the first solid element
 */
void assemble_poisson_solid_source(
    View<const Real,2> rho,
    View<const Real,2> displ,
    View<const int,2>  conn_el,
    Real four_pi_G,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, int solid_offset, bool gpu_mode = false);

/**
 * @brief y += sum_e int v . grad(psi) dV, the pressure least-squares source
 *        of Elasto_Gravity.pdf Eq. (88).
 *
 * Same contraction as assemble_poisson_grad_source but with a POSITIVE sign and
 * no -4 pi G factor: this is exactly int rho0 g . grad(psi) dV with
 * v = rho0 g. Used to solve grad^2 p0 = div(rho0 g) with a natural (Neumann)
 * boundary condition.
 *
 * v is formed inside the kernel from the element density and the nodal gravity,
 * so no element-sized vector field is staged for it.
 *
 * @param rho        density at GLL points, shape(nspec,NGLLEM)
 * @param g_node     nodal reference gravity, shape(ndof,NDIM)
 */
void assemble_pressure_source(
    View<const Real,2> rho,
    View<const Real,2> g_node,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, bool gpu_mode = false);

/**
 * @brief physical gradient of a nodal scalar field at every GLL point,
 *        grad_c = d x / d X_c.
 *
 * @param x          nodal scalar, shape(ndof)
 * @param grad       output, shape(nspec,NDIM,NGLLEM)
 */
void compute_scalar_gradient(
    View<const Real,1> x,
    View<const int,2>  conn,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,3>       grad,
    int ispec_start, int nspec_used, bool gpu_mode = false);

/**
 * @brief One pass from the reference potential to the nodal L2 projection of
 *        the reference gravity, Elasto_Gravity.pdf Eq. 78.
 *
 * Fuses what used to be three passes -- the physical gradient of phi0, the
 * centrifugal term, and the lumped-weight nodal accumulation -- so the
 * element-wise gradient never leaves the per-element stack and no nspec-sized
 * scratch is allocated. Per GLL point it forms
 *
 *   g = -(grad phi0 + grad Psi),   grad Psi_i = -|Omega|^2 x_i + (Omega.x) Omega_i
 *
 * and accumulates the lumped-weight numerator and denominator of
 *
 *   g_node = sum_e int g psi_node dV / sum_e int psi_node dV
 *
 * into two NODAL arrays. Both accumulate with +=, so the caller zeroes them
 * first and assembles them across ranks afterwards; the quotient is the
 * caller's to form.
 *
 * @param phi0       reference potential, nodal, shape(ndof)
 * @param globcoord  node coordinates, shape(ndof,NDIM)
 * @param omega_x/y/z  rotation vector, nondimensional
 * @param g_num      numerator accumulation, shape(ndof,NDIM)
 * @param vol        denominator accumulation (lumped nodal volume), shape(ndof)
 */
void project_reference_gravity(
    View<const Real,1> phi0,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> globcoord,
    Real omega_x, Real omega_y, Real omega_z,
    View<const uint8_t,1> is_inf_elem,
    View<Real,2>       g_num,
    View<Real,1>       vol,
    int ispec_start, int nspec_used, bool gpu_mode = false);

/**
 * @brief H_ij = d_j g_i at every GLL point, straight from the NODAL reference
 *        gravity (Elasto_Gravity.pdf Eq. 79).
 *
 * Gathers each component of g at the element's nodes, differentiates it and
 * writes the result into H in one pass, so the per-component scalar and its
 * gradient never leave the per-element stack. H may jump across density
 * discontinuities, which is why it stays element-wise rather than being
 * projected back onto the nodes.
 *
 * @param g_node  nodal reference gravity, shape(ndof,NDIM)
 * @param H       output, shape(nspec,NDIM,NDIM,N); H(e,i,j,q) = d_j g_i
 */
void compute_gravity_gradient(
    View<const Real,2> g_node,
    View<const int,2>  conn,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,4>       H,
    int ispec_start, int nspec_used, bool gpu_mode = false);

/**
 * @brief Eq. 91 diagnostic: the squared norms of r_h = rho0 g - grad(p0) and of
 *        rho0 g, integrated over the elements in [ispec_start, +nspec_used).
 *
 * Takes the gradient of p0 on the per-element stack rather than through an
 * element-sized buffer, so the caller allocates nothing. `num` and `den`
 * ACCUMULATE, so the caller zeroes them and reduces them across ranks; the
 * quotient's square root is the reported residual. The caller also chooses the
 * element range, which is how the vacuum is left out.
 *
 * @param num  accumulates int |rho0 g - grad p0|^2 dV
 * @param den  accumulates int |rho0 g|^2 dV
 */
void hydrostatic_residual(
    View<const Real,1> p0,
    View<const Real,2> rho,
    View<const Real,2> g_node,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    double &num, double &den,
    int ispec_start, int nspec_used, bool gpu_mode = false);

/**
 * @brief Form the element-wise fluid vector q = grad(chi) + u = rho0 s, which
 *        every fluid gravity term consumes (Elasto_Gravity.pdf Eq. 94).
 *
 * grad(chi) is taken from the acoustic displacement, rho0^-1 grad(chi), so
 * q = rho0 * ac_displ + u. u is ELEMENT-LOCAL (Eq. 99 has no spatial
 * derivative of u), with the same layout as fluid_q.
 *
 * @param rho      density in MESH element order, shape(nspec_mesh,N)
 * @param ac_displ acoustic displacement rho^-1 grad(chi), (nspec_ac,NDIM,N)
 * @param w        auxiliary field u, (nspec_ac,NDIM,N)
 * @param fluid_q  output, indexed by the ACOUSTIC element, (nspec_ac,NDIM,N)
 */
void gasi_fluid_source(
    View<const Real,2> rho,
    View<const Real,3> ac_displ,
    View<const Real,3> w,
    View<Real,3>       fluid_q,
    int fluid_offset, int nspec_ac, bool gpu_mode = false);

/**
 * @brief Host-only setup of the fluid coefficients of Elasto_Gravity.pdf
 *        Eqs. (95), (98)-(99), at every fluid GLL point:
 *
 *          kg = kappa^-1 g,     A = grad(ln rho) - b g = grad(ln rho) - rho kg,
 *
 *        with b = rho/kappa (so b g = rho kg). grad(ln rho) is differentiated
 *        inside each element, i.e. materialwise: a density jump on an element
 *        face never enters A.
 *
 * @param rho_ac, kappa_ac  fluid density and bulk modulus, ACOUSTIC element
 *                          order, shape(nspec_ac,NGLLEM), host
 * @param g_node     nodal reference gravity, shape(ndof,NDIM), host
 * @param mesh_conn  host mesh connectivity, shape(nspec_mesh,NGLLEM)
 * @param jacomat    host jacobian, shape(nspec_mesh,NDIM,NDIM,NGLLEM)
 * @param kg, A      output, shape(nspec_ac,NDIM,NGLLEM), host
 */
void gasi_fluid_coefficients(
    View<const Real,2> rho_ac,
    View<const Real,2> kappa_ac,
    View<const Real,2> g_node,
    View<const int,2>  mesh_conn,
    View<const Real,4> jacomat,
    View<Real,3>       kg,
    View<Real,3>       A,
    int fluid_offset, int nspec_ac);

/**
 * @brief The gravity half of the fluid scalar equation, Elasto_Gravity.pdf
 *        Eq. (105):
 *
 *   0 = M chi.. + int rho^-1 (grad(chi) + u).grad(psi) - int kappa^-1 (q.g) psi
 *       - <s_n, psi>,      q = grad(chi) + u.
 *
 * AcousticSolver::compute_forces supplies the grad(chi) part of the second
 * term. This adds the rest, with the accumulator's sign (it holds the
 * negative of the weak-form terms, so that ddchi = rmassinv * force):
 *
 *   force -= int rho^-1 u . grad(psi) dV,
 *   force += int (kappa^-1 g) . (grad(chi) + u) psi dV.
 *
 * grad(chi) is formed here from the nodal chi, so the kernel does not depend
 * on when AcousticSolver fills its displacement.
 *
 * @param chi      chi at the predicted positions, shape(ndof_ac)
 * @param w        element-local u, shape(nspec_ac,NDIM,N)
 * @param rho      density in MESH element order, shape(nspec_mesh,N)
 * @param kg       kappa^-1 g at the fluid GLL points, shape(nspec_ac,NDIM,N)
 * @param conn_ac  acoustic connectivity, shape(nspec_ac,NGLLEM)
 * @param jacodet,jacomat  geometry in MESH element order
 * @param force    acoustic force accumulator, shape(ndof_ac)
 * @param ispec_start, nspec_used  ACOUSTIC element range
 * @param offset   mesh index of the first fluid element
 */
void add_fluid_scalar_gravity_force(
    View<const Real,1> chi,
    View<const Real,3> w,
    View<const Real,2> rho,
    View<const Real,3> kg,
    View<const int,2>  conn_ac,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief Acceleration of the element-local auxiliary field u,
 *        Elasto_Gravity.pdf Eqs. (106), (169)-(171). Node-local:
 *
 *   r   = -2 Omega x (grad(chi_dot_{n+1}) + v*) - b g chi_ddot_{n+1}
 *         - g (A . q_{n+1}) - rho grad(phi_{n+1}),
 *   u.. = (I + dt [Omega]x)^-1 r,
 *
 * with chi_dot_{n+1} = dchi + half_dt * ddchi (dchi still holds the
 * predictor when this runs), v* the predictor velocity of u, b g = rho kg.
 * The lumped vector mass is unweighted and identical on both sides, so it
 * cancels: no mass division, no assembly.
 *
 * @param dchi, ddchi  predictor chi_dot and the new chi_ddot, shape(ndof_ac)
 * @param half_dt      dt/2 (signed for backward stepping)
 * @param w_dot        predictor velocity v* of u, shape(nspec_ac,NDIM,N)
 * @param fluid_q      q_{n+1}, shape(nspec_ac,NDIM,N)
 * @param kg, A        from gasi_fluid_coefficients, shape(nspec_ac,NDIM,N)
 * @param rho          density in MESH element order
 * @param g            NODAL reference gravity, shape(ndof,NDIM)
 * @param grad_phi     grad(phi_{n+1}) in MESH element order, (nspec_mesh,NDIM,N)
 * @param w_ddot       output, shape(nspec_ac,NDIM,N)
 */
void gasi_aux_acceleration(
    View<const Real,1> dchi,
    View<const Real,1> ddchi,
    Real half_dt,
    View<const Real,3> w_dot,
    View<const Real,3> fluid_q,
    View<const Real,3> kg,
    View<const Real,3> A,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const Real,3> grad_phi,
    View<const int,2>  conn_ac,
    View<const int,2>  mesh_conn,
    View<const Real,4> jacomat,
    const Real omega[3],
    Real dt,
    View<Real,3>       w_ddot,
    int fluid_offset, int nspec_ac, bool gpu_mode = false);

/**
 * @brief Gravity part of the fluid traction on the solid,
 *        Elasto_Gravity.pdf Eqs. (68), (104):
 *
 *   <chi_ddot n - rho_F (n.s_S) g, psi_s>_{Sigma_FS}  on the left,
 *
 * of which the chi_ddot n half is add_coupling_forces_ac2el's. This adds the
 * other half to the solid force accumulator (right-hand side):
 *
 *   force_el += rho_F (n . s_S) g jacow.
 *
 * It reads only the SOLID displacement: q_n = rho_F s_n is substituted, so the
 * auxiliary field u has no trace in the solid equation.
 *
 * @param faces      fluid-side element (mesh index) of each coupling face
 * @param gll_nodes  face -> volume GLL index
 * @param norm       normals from fluid into solid, (nfaces,NGLLSF,NDIM)
 * @param jacoSFw    surface jacobian * weight, (nfaces,NGLLSF)
 * @param ibool      mesh connectivity (global node at the GLL point)
 * @param ig2local_el  global node -> solid local dof
 * @param displ_el   solid displacement, shape(ndof_el,NDIM)
 * @param rho        density in MESH element order (read on the fluid side)
 * @param g          NODAL reference gravity, shape(ndof,NDIM)
 * @param force_el   solid force accumulator, shape(ndof_el,NDIM)
 */
void add_interface_gravity_force_ac2el(
    View<const int,1>  faces,
    View<const int,2>  gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2>  ibool,
    View<const int,1>  ig2local_el,
    View<const Real,2> displ_el,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<Real,2>       force_el,
    int nfaces, bool gpu_mode = false);

/**
 * @brief Element-wise fluid observables for the receivers: q.g, and
 *        optionally u / rho.
 *
 * The acoustic receivers record -chi_ddot = p_E (Eq. 94) and rho^-1 grad(chi).
 * The Lagrangian pressure is p = p_E + q.g, and the fluid displacement is
 * rho^-1 (grad(chi) + u); these two fields are what has to be added.
 *
 * @param qg          output q.g, shape(nspec_ac,1,N)
 * @param u_over_rho  output u/rho, shape(nspec_ac,NDIM,N); skipped when empty
 */
void gasi_fluid_observables(
    View<const Real,3> fluid_q,
    View<const Real,3> w,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const int,2>  mesh_conn,
    View<Real,3>       qg,
    View<Real,3>       u_over_rho,
    int fluid_offset, int nspec_ac, bool gpu_mode = false);

/**
 * @brief Solid gravity loads of Elasto_Gravity.pdf Eq. (107): accumulate
 *
 *          + int rho s_j H_ji psi_i dV          (H = grad(g))
 *          - int rho d_i phi psi_i dV
 *
 *        into `force` (shape ndof x NDIM), which carries M s.. on the right of
 *        the elastic solver. Both are diagonal at the GLL nodes. The
 *        gravity-prestress divergence is NOT added here: see
 *        add_prestress_force_el, which assembles Gamma_p,S of Eq. (55).
 *
 * @param displ     nodal displacement, shape(ndof,NDIM)
 * @param rho       density, shape(nspec,NGLLEM) in mesh element order
 * @param H         gravity gradient, shape(nspec,NDIM*NDIM,NGLLEM),
 *                  H(ispec,i,j,q) = H_ij = d_j g_i
 * @param grad_phi  gradient of the potential, shape(nspec,NDIM,NGLLEM)
 * @param conn      mesh connectivity, shape(nspec,NGLLEM)
 * @param jacodet   jacobian determinant, shape(nspec,NGLLEM)
 * @param offset    element offset of this solver batch in the mesh
 */
void add_gravity_force_el(
    View<const Real,2> displ,
    View<const Real,2> rho,
    View<const Real,4> H,
    View<const Real,3> grad_phi,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief Reference-pressure prestress force, Elasto_Gravity.pdf Eq. (91)/(92):
 *
 *   Gamma_p,S_ji = (s . grad p0S) delta_ji - rhoS s_j g_i,
 *
 * whose weak divergence `-int Gamma_p,S_ji d_j psi_i dV` is added to the solid
 * force. It reuses the stress-divergence contraction of
 * compute_internal_force_from_strain_el with sigma = Gamma^T, and is the only solid
 * Gamma term: where grad(p0S) = rhoS g it is the hydrostatic
 * rho[(s.g)I - s(x)g]. The rho s.H load is add_gravity_force_el's.
 *
 * @param displ    nodal displacement, shape(ndof,NDIM)
 * @param rho      density, shape(nspec,NGLLEM) in mesh element order
 * @param grad_p0  element-wise grad(p0S), shape(nspec,NDIM,NGLLEM)
 * @param g        NODAL reference gravity in the MESH numbering, shape(mesh ndof,NDIM)
 * @param conn     solver connectivity of displ/force, shape(nspec,NGLLEM)
 * @param mesh_conn mesh connectivity, for g: shape(nelmnts,NGLLEM)
 */
void add_prestress_force_el(
    View<const Real,2> displ,
    View<const Real,2> rho,
    View<const Real,3> grad_p0,
    View<const Real,2> g,
    View<const int,2>  conn,
    View<const int,2>  mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief Apply (I + dt [Omega]x)^-1 to every 3-vector node-wise, the exact
 *        mass-lumped Coriolis inverse of Elasto_Gravity.pdf Eq. (171):
 *
 *          (I + dt[Omega]x)^-1 = (I - dt[Omega]x + dt^2 Omega Omega^T)/(1+dt^2|Omega|^2)
 *
 *        The solid acceleration uses this with the mass-lumped M; the fluid
 *        auxiliary vector uses the same 3x3 block. `dt` may be signed (backward
 *        stepping). No-op when |Omega| = 0, so the original scheme is recovered.
 *
 * @param a      field transformed in place, shape(ndof,NDIM)
 * @param ncomp  3 (the only case used, but kept explicit for clarity)
 */
void apply_coriolis_block_inverse(
    View<Real,2> a,
    const Real omega[3],
    Real dt,
    bool gpu_mode = false);

/**
 * @brief Explicit Coriolis load -2 weight (Omega x v) added to `force`.
 *
 * @param v       nodal velocity, shape(ndof,NDIM) -- gathered through conn, so
 *                the same layout as ElasticSolver::veloc and AcousticSolver::du
 * @param weight  per-GLL weight, shape(nspec,NGLLEM) in mesh element order
 *                (rho for the solid, 1 for the fluid momentum)
 */
void add_coriolis_force_el(
    View<const Real,2> v,
    View<const Real,2> weight,
    const Real omega[3],
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

// ===========================================================================
//  Reversed continuous adjoint of the GASI system, Elasto_Gravity.pdf
//  Eqs. (172)-(174): the Euclidean transposes of the forward blocks above.
//  Each is the exact transpose of its forward kernel (same quadrature, same
//  discrete gradients), which tests/unit_tests/gravity_poisson.cpp checks with
//  dot products. Every one has a device variant (gpu/gravity.cu), checked
//  against this host code by tests/unit_tests/gasi_adjoint_device.cpp.
// ===========================================================================

/**
 * @brief transpose of add_prestress_force_el: for the adjoint displacement lam,
 *        force_l -= int [ d_l p0 div(lam) - rho g_i d_l lam_i ] psi_l dV
 *        (the Gamma part of b_S, Eq. 118). Arguments as add_prestress_force_el.
 */
void add_prestress_force_el_adjoint(
    View<const Real,2> displ,
    View<const Real,2> rho,
    View<const Real,3> grad_p0,
    View<const Real,2> g,
    View<const int,2>  conn,
    View<const int,2>  mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief transpose of add_interface_gravity_force_ac2el: the solid face load
 *        + int rho_F (g.lam) n.psi dS. Arguments as the forward kernel.
 */
void add_interface_gravity_force_ac2el_adjoint(
    View<const int,1>  faces,
    View<const int,2>  gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2>  ibool,
    View<const int,1>  ig2local_el,
    View<const Real,2> displ_el,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<Real,2>       force_el,
    int nfaces, bool gpu_mode = false);

/**
 * @brief adjoint auxiliary acceleration, Eq. (173) second line, node-local:
 *
 *   mu_ddot = (I - dt[Omega]x)^-1 [ -rho^-1 grad(eta) + kg eta - A (g.mu)
 *                                   - grad(psi) + 2 Omega x mu_dot* ]
 *
 * the transposes of K_chi_u, K_uu and C_phi_u, with the Coriolis block of the
 * reversed adjoint (Omega -> -Omega in Eq. 171). `omega` is the FORWARD
 * rotation; the sign change is made here. grad_psi is the gradient of the
 * adjoint potential as the forward Poisson routine returns it (4 pi G psi).
 *
 * @param eta     adjoint scalar (acoustic dofs), predicted, shape(ndof_ac)
 * @param mu_dot  predicted adjoint auxiliary velocity, shape(nspec_ac,NDIM,N)
 * @param mu      predicted adjoint auxiliary field, shape(nspec_ac,NDIM,N)
 * @param mu_ddot output, shape(nspec_ac,NDIM,N)
 */
void gasi_aux_adjoint_acceleration(
    View<const Real,1> eta,
    View<const Real,3> mu_dot,
    View<const Real,3> mu,
    View<const Real,3> kg,
    View<const Real,3> A,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const Real,3> grad_psi,
    View<const int,2>  conn_ac,
    View<const int,2>  mesh_conn,
    View<const Real,4> jacomat,
    const Real omega[3], Real dt,
    View<Real,3>       mu_ddot,
    int fluid_offset, int nspec_ac, bool gpu_mode = false);

/**
 * @brief adjoint gravity part of the scalar equation, Eq. (174):
 *
 *   force += int [ kg eta - (g.mu) A - grad(psi) + 2 Omega x mu_dot ] . grad(psi_chi) dV
 *            - int rho (kg . mu_ddot) psi_chi dV
 *
 * the transposes of the gravity part of K_chi_chi, of K_u_chi, C_phi_chi,
 * C_u_chi (with the minus of Eq. 174) and D_u_chi. mu_dot is the CORRECTED
 * adjoint auxiliary velocity, mu_ddot the one just computed. `omega` is the
 * forward rotation. Element range as add_fluid_scalar_gravity_force.
 */
void add_fluid_scalar_gravity_force_adjoint(
    View<const Real,1> eta,
    View<const Real,3> mu,
    View<const Real,3> mu_dot,
    View<const Real,3> mu_ddot,
    View<const Real,2> rho,
    View<const Real,3> kg,
    View<const Real,3> A,
    View<const Real,2> g,
    View<const Real,3> grad_psi,
    const Real omega[3],
    View<const int,2>  conn_ac,
    View<const int,2>  mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief adjoint loads of the q.g part of the Lagrangian pressure receivers
 *
 * The forward fluid receivers record p = q.g - chi_ddot with
 * q.g = sum_q l_q(x_r) g_q . (grad(chi)_q + u_q) (gasi_fluid_observables and
 * compute_seismogram_elemwise). With r_i the pressure residual of receiver i
 * (solver units, the adjoint run's sign), the transpose of that map is
 *
 *   u part:    mu_ddot_q += (I - dt[Omega]x)^-1 [ r l_q g_q / (J_q w_q) ]
 *   chi part:  force     += D^T ( r l_q g_q )        (element gradient transposed)
 *
 * (j_u and j_chi of Eq. 137). Either output may be empty, so the two parts can be
 * added at different points of the step.
 *
 * @param r             residual of every local fluid receiver, host, shape(nrecvs)
 * @param recv_elemnts  acoustic element of each receiver, host, shape(nrecvs)
 * @param recv_terms    Lagrange weights, host, shape(nrecvs,NGLLEM)
 */
void gasi_adjoint_pressure_load(
    View<const Real,1> r,
    View<const int,1>  recv_elemnts,
    View<const Real,2> recv_terms,
    View<const Real,2> g,
    View<const int,2>  conn_ac,
    View<const int,2>  mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    const Real omega[3], Real dt,
    View<Real,1>       force,
    View<Real,3>       mu_ddot,
    int fluid_offset, bool gpu_mode = false);

/**
 * @brief the fluid ln(kappa) kernel of GASI, Eq. (155) at fixed rho:
 *
 *   kappa_kl += w kappa^-1 (chi_ddot - q.g) (eta + rho g.mu)
 *
 * per GLL point, with the forward chi_ddot, q = grad(chi) + u (fluid_q) and the
 * adjoint eta, mu of the code's adjoint run. Reduces to the acoustic
 * K_kappa = int kappa^-1 chi_ddot eta dt when g = 0.
 */
void gasi_kappa_kernel_ac(
    Real w,
    View<const Real,1> ddchi,
    View<const Real,3> fluid_q,
    View<const Real,1> eta,
    View<const Real,3> mu,
    View<const Real,2> rho,
    View<const Real,2> kappa,
    View<const Real,2> g,
    View<const int,2>  conn_ac,
    View<const int,2>  mesh_conn,
    View<Real,2>       kappa_kl,
    int fluid_offset, int nspec_ac, bool gpu_mode = false);

/**
 * @brief the solid ln(rho) kernel of GASI at frozen reference fields
 *        (Elasto_Gravity.pdf Eq. 155 without delta g, delta H, delta p0):
 *
 *   rho_kl -= w rho [ s.lam_ddot + (2 Omega x s).lam_dot - s_j H_ji lam_i
 *                     + grad(phi).lam - s_j g_i d_j lam_i + s.grad(psi~) ]
 *
 * s, grad(phi) of the reconstruction, lam = a_displ (and its velocity and
 * acceleration in the adjoint run's own time), psi~ = 4 pi G psi of the adjoint
 * run. The first term is ElasticKernel's -rho s.lam_ddot; the Coriolis one is
 * (2 Omega x s_dot, lam) integrated by parts in time and taken to reversed time.
 */
void gasi_rho_kernel_el(
    Real w,
    View<const Real,2> b_displ,
    View<const Real,2> a_displ,
    View<const Real,2> a_veloc,
    View<const Real,2> a_accel,
    View<const Real,3> b_grad_phi,
    View<const Real,3> a_grad_psi,
    View<const Real,2> rho,
    View<const Real,4> H,
    View<const Real,2> g,
    View<const int,2>  conn,
    View<const int,2>  mesh_conn,
    View<const Real,4> jacomat,
    const Real omega[3],
    View<Real,2>       rho_kl,
    int solid_offset, int nspec_el, bool gpu_mode = false);

/**
 * @brief the fluid ln(rho) kernel of GASI at frozen reference fields:
 *
 *   rho_kl += w [ rho^-1 q.grad(eta) - b (g.mu)(chi_ddot - g.q) - rho grad(phi).mu ]
 *             - w (J w)^-1 D^T( J w (g.mu) q )
 *
 * with b = rho/kappa; the last term is the grad(delta rho/rho) part of delta A
 * (E5), transposed through the same element derivative gasi_fluid_coefficients
 * takes grad(ln rho) with. The Sigma_FS term is gasi_rho_kernel_interface's.
 */
void gasi_rho_kernel_ac(
    Real w,
    View<const Real,1> ddchi,
    View<const Real,3> fluid_q,
    View<const Real,1> eta,
    View<const Real,3> mu,
    View<const Real,3> b_grad_phi,
    View<const Real,2> rho,
    View<const Real,2> kappa,
    View<const Real,2> g,
    View<const int,2>  conn_ac,
    View<const int,2>  mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       rho_kl,
    int fluid_offset, int nspec_ac, bool gpu_mode = false);

/**
 * @brief the Sigma_FS part of the fluid ln(rho) kernel, from -rho_F (n.s) g:
 *        rho_kl(fluid face node) += w rho_F (n.s)(g.lam) jacoSFw / (J w)
 *
 * Face arrays as add_interface_gravity_force_ac2el (fluid side, ielem1); rho_kl
 * in acoustic element order.
 */
void gasi_rho_kernel_interface(
    Real w,
    View<const int,1>  faces,
    View<const int,2>  gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2>  ibool,
    View<const int,1>  ig2local_el,
    View<const Real,2> b_displ_el,
    View<const Real,2> a_displ_el,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const Real,2> jacodet,
    View<Real,2>       rho_kl,
    int fluid_offset, int nfaces, bool gpu_mode = false);

// ---------------------------------------------------------------------------
//  Total density derivative (stage 4): the sensitivities of the GASI residual to
//  the reference fields, accumulated over the adjoint run, and the transposes of
//  the reference-field steps they are pulled back through
//  (GravitySolver::reference_adjoint). In the code's adjoint sign, every one
//  accumulates  Lam_X += w d/dX [ <adjoint, force accumulator> ]  (minus the
//  derivative of the residual), so that dJ = sum Lam_X delta X.
// ---------------------------------------------------------------------------

/**
 * @brief solid: Lam_g (mesh nodes) from rho s_j g_i of Gamma_p,S, Lam_H(ispec,j,i,q)
 *        from the rho s_j H_ji lam_i load (H in its storage order H(e,j,i,q)), and
 *        Lam_P(ispec,c,q) from the s.grad(p0) of Gamma_p,S.
 */
void gasi_reference_sensitivity_el(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ, View<const Real,2> rho,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> lam_g, View<Real,4> lam_H, View<Real,3> lam_P,
    int solid_offset, int nspec_el, bool gpu_mode = false);

/**
 * @brief fluid: Lam_g from kappa^-1 q.g in the scalar equation and from
 *        b g chi_ddot + g(A.q) (with A's own -b g) in the auxiliary one
 */
void gasi_reference_sensitivity_ac(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,3> A, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<Real,2> lam_g,
    int fluid_offset, int nspec_ac, bool gpu_mode = false);

/// Sigma_FS: Lam_g from rho_F (n.s) g . lam
void gasi_reference_sensitivity_interface(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<Real,2> lam_g, int nfaces, bool gpu_mode = false);

/// the explicit d/dg of the q.g pressure misfit: Lam_g += w r l_q q_q
void gasi_reference_sensitivity_receivers(
    Real w, View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,3> fluid_q, View<const int,2> mesh_conn, View<Real,2> lam_g, int fluid_offset,
    bool gpu_mode = false);

// The two transposes below run once, in GASIKernel::finalize, on HOST arrays in
// both builds (see .claude/plans/gasi-gpu-adjoint.md 2.3); they have no device
// variant.

/**
 * @brief pull Lam_H and Lam_P of the solid elements back to the nodes: the
 *        transposes of compute_gravity_gradient (H = grad g) and
 *        compute_scalar_gradient (grad p0); into lam_g, lam_p0 (mesh nodes, not
 *        assembled across ranks)
 */
void gasi_reference_gradients_transpose(
    View<const Real,4> lam_H, View<const Real,3> lam_P, View<const int,2> mesh_conn,
    View<const Real,4> jacomat, View<Real,2> lam_g, View<Real,1> lam_p0,
    int solid_offset, int nspec_el);

/**
 * @brief transpose of project_reference_gravity's numerator in phi0:
 *        lam_phi(m) -= sum_e sum_q w3d J v(conn q) . grad(l_m)(q), v = Lam_g / vol
 *        (GRL radially in an infinite element, like the forward)
 */
void project_reference_gravity_adjoint(
    View<const Real,2> v, View<const int,2> conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<const uint8_t,1> is_inf_elem, View<Real,1> lam_phi,
    int ispec_start, int nspec_used);

} // namespace kernels
} // namespace WaveSem3D

#endif
