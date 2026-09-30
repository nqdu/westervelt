#ifndef _WAVESEM_KERNELS_GRAVITY_HPP
#define _WAVESEM_KERNELS_GRAVITY_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * Gravity (Poisson) kernels for the elasto-gravity weak form of
 * docs/theory/Elasto_Gravity.pdf, Eq. (118):
 *
 *     int grad(phi) . grad(psi) dV + 4 pi G int rho s . grad(psi) dV
 *                                 + 4 pi G int (grad(chi)+u) . grad(psi) dV = 0
 *
 * The potential phi lives on the mesh-level node numbering (mesh.conn), so
 * every kernel scatters through conn directly; shared nodes across MPI ranks
 * are assembled afterwards with Mesh::synchronize(). All kernels are host-only
 * for now; they abort under gpu_mode rather than silently run the wrong thing.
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
 *        Eq. (118) with v = rho s (solid) or grad(chi)+u (fluid).
 *
 * @param v          vector at GLL points, shape(nspec,NDIM,NGLLEM)
 * @param four_pi_G  4 pi G in nondimensional units
 */
void assemble_poisson_grad_source(
    View<const Real,3> v,
    Real four_pi_G,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, bool gpu_mode = false);

/**
 * @brief y += sum_e int v . grad(psi) dV, the pressure least-squares source
 *        of Elasto_Gravity.pdf Eq. (74).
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
 *        the reference gravity, Elasto_Gravity.pdf Eqs. 68-69.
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
 *        gravity (Elasto_Gravity.pdf Eq. 69).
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
 * @brief Eq. 76 diagnostic: the squared norms of r_h = rho0 g - grad(p0) and of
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
 * @brief Build the solid half of the Eq. 97/104 potential load, v = rho0 s.
 *
 * @param v  mesh-order output, shape(nelmnts,NDIM,N); written, not accumulated
 */
void gasi_solid_source(
    View<const Real,2> rho,
    View<const Real,2> displ,
    View<const int,2>  conn_el,
    View<Real,3>       v,
    int solid_offset, int nspec_el, bool gpu_mode = false);

/**
 * @brief Build the fluid half, v = grad(chi) + w, and keep grad(chi) = rho0 u.
 *
 * grad_chi is indexed by the ACOUSTIC element, v by the mesh element.
 */
void gasi_fluid_source(
    View<const Real,2> rho,
    View<const Real,3> ac_displ,
    View<const int,2>  conn_ac,
    View<const Real,2> w,
    View<Real,3>       grad_chi,
    View<Real,3>       v,
    int fluid_offset, int nspec_ac, bool gpu_mode = false);

/**
 * @brief grad_chi += w, gathered through the acoustic connectivity: turns the
 *        stored grad(chi) into the q = grad(chi) + w the interface force needs.
 */
void gasi_add_w_to_grad_chi(
    View<const Real,2> w,
    View<const int,2>  conn_ac,
    View<Real,3>       grad_chi,
    int nspec_ac, bool gpu_mode = false);

/**
 * @brief Solid gravity force of Elasto_Gravity.pdf Eq. (115): accumulate the
 *        right-hand side terms
 *
 *          - int Gamma_ji d_j psi_i dV          (GammaS = rho[(s.g)I - s(x)g])
 *          + int rho s_j H_ji psi_i dV          (H = grad(g))
 *          - int rho d_i phi psi_i dV
 *
 *        into `force` (shape ndof x NDIM), which carries M s.. on the right of
 *        the elastic solver. The Gamma term reuses the stress-divergence
 *        contraction of compute_internal_force_el with sigma = Gamma^T; the
 *        other two are diagonal at the GLL nodes.
 *
 * @param displ     nodal displacement, shape(ndof,NDIM)
 * @param rho       density, shape(nspec,NGLLEM) in mesh element order
 * @param g         NODAL reference gravity, shape(ndof,NDIM); gathered at each
 *                  GLL point through conn so the field is continuous across
 *                  element (and density) boundaries
 * @param H         gravity gradient, shape(nspec,NDIM*NDIM,NGLLEM),
 *                  H(ispec,i,j,q) = H_ij = d_j g_i
 * @param grad_phi  gradient of the potential, shape(nspec,NDIM,NGLLEM)
 * @param conn      mesh connectivity, shape(nspec,NGLLEM)
 * @param jacodet   jacobian determinant, shape(nspec,NGLLEM)
 * @param jacomat   jacobian matrix, shape(nspec,NDIM,NDIM,NGLLEM)
 * @param offset    element offset of this solver batch in the mesh
 */
void add_gravity_force_el(
    View<const Real,2> displ,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const Real,4> H,
    View<const Real,3> grad_phi,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief Reference-pressure prestress force, Elasto_Gravity.pdf Eq. (77)/(78):
 *
 *   Gamma_p,S_ji = (s . grad p0S) delta_ji - rhoS s_j g_i,
 *
 * whose weak divergence `-int Gamma_p,S_ji d_j psi_i dV` is added to the solid
 * force. Same assembly as the GammaS term of add_gravity_force_el, with the
 * diagonal driver rho(s.g) replaced by s.grad(p0S); no rho s.H load.
 *
 * @param displ    nodal displacement, shape(ndof,NDIM)
 * @param rho      density, shape(nspec,NGLLEM) in mesh element order
 * @param grad_p0  element-wise grad(p0S), shape(nspec,NDIM,NGLLEM)
 * @param g        NODAL reference gravity, shape(ndof,NDIM)
 */
void add_prestress_force_el(
    View<const Real,2> displ,
    View<const Real,2> rho,
    View<const Real,3> grad_p0,
    View<const Real,2> g,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief Fluid gravity force of Elasto_Gravity.pdf Eq. (117), evaluated on the
 *        acoustic displacement s = rho^-1 (grad(chi) + u).
 *
 * The acoustic displacement is ELEMENT-WISE (nspec,NDIM,NGLLEM), the layout
 * AcousticSolver::displ has, so it is read at the GLL points directly rather
 * than gathered through conn (unlike the solid displacement). Forming
 * q = rho*s makes the terms the solid ones,
 *   GammaF_ij = (q.g) delta_ij - q_i g_j = rho[(s.g) delta_ij - s_i g_j],
 *   q_j H_ji  = rho s_j H_ji,   body = rho d_i phi,
 * but q is assembled point-wise here from the element-wise s.
 *
 * @param displ   acoustic displacement s, shape(nspec,NDIM,N) element order
 * @param rho     fluid density, shape(nspec,N) element order
 * @param g       NODAL reference gravity, shape(ndof,NDIM); gathered through
 *                conn at each GLL point
 * @param H,grad_phi  reference gravity fields, element order
 * @param force   accumulated right-hand side, shape(ndof,NDIM)
 */
void add_gravity_force_fluid_u(
    View<const Real,3> displ,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const Real,4> H,
    View<const Real,3> grad_phi,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief The u-half of the fluid scalar equation, Elasto_Gravity.pdf Eq. (95).
 *
 * Eq. (95) is
 *   0 = int kappa^-1 chi.. psi + int rho^-1 (d_j chi + u_j) d_j psi
 *       - int_{Sigma_FS} n_j s_j psi,
 * and AcousticSolver::compute_forces supplies only the `d_j chi` half of the
 * middle term. This adds the `u_j` half,
 *   force -= int rho^-1 u_j d_j psi dV,
 * with the sign the acoustic force accumulator uses (it holds the negative of
 * the weak-form terms, so that ddchi = rmassinv * force). Without it the
 * auxiliary field w never acts back on chi and the fluid coupling is one-way.
 *
 * @param w        nodal auxiliary field u, shape(ndof_ac,NDIM)
 * @param rho      density in MESH element order, shape(nspec_mesh,NGLLEM)
 * @param conn_ac  acoustic dof of each GLL point, shape(nspec_ac,NGLLEM)
 * @param jacodet,jacomat  geometry in MESH element order
 * @param force    acoustic force accumulator (ddchi before the mass solve),
 *                 shape(ndof_ac)
 * @param offset   mesh index of the first fluid element
 */
void add_fluid_chi_u_force(
    View<const Real,2> w,
    View<const Real,2> rho,
    View<const int,2>  conn_ac,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief Auxiliary fluid-vector gravity force, Elasto_Gravity.pdf Eq. (96):
 *
 *   f_w = - int GammaF_ji d_j psi + int (q . H) psi - int rho d_i phi psi,
 *   q = grad(chi) + w,   GammaF_ji = (q.g) delta_ji - q_j g_i.
 *
 * The reference gravity g is NODAL on the mesh nodes (gathered through
 * `mesh_conn` at the fluid element `ispec + offset`); the auxiliary field `w` is
 * NODAL on the acoustic dofs (gathered through `ac_conn`); `grad_chi` is the
 * element-wise acoustic gradient rho * displ. The force is scattered into the
 * acoustic dofs. The Sigma_FS boundary flux is added by the interface kernel.
 */
void add_aux_fluid_gravity_force(
    View<const Real,3> grad_chi,
    View<const Real,2> w,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const Real,4> H,
    View<const Real,3> grad_phi,
    View<const int,2>  ac_conn,
    View<const int,2>  mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief GammaF part of the fluid-solid interface traction,
 *        Elasto_Gravity.pdf Eq. (94).
 *
 * Eq. (94) is  chi_ddot n_i + n_j GammaF_ji, with
 *   n_j GammaF_ji = (q . g) n_i - q_i (n . g),   q = grad(chi) + w,
 * and it enters the solid weak form on the LEFT, so the force accumulator gets
 * its negative.
 *
 * This kernel adds ONLY the GammaF half. The chi_ddot n_i half is the ordinary
 * acoustic pressure traction and is already supplied by
 * add_coupling_forces_ac2el, which writes -chi_ddot n_i jacow on these very
 * faces; adding it here too once cancelled that term exactly, so switching
 * gravity on silently removed the fluid pressure traction on the solid.
 *
 * @param faces      acoustic-side element of each coupling face
 * @param gll_nodes  face -> volume GLL index
 * @param norm       outward normals, (nfaces,NGLLSF,NDIM)
 * @param jacoSFw    surface jacobian * weight, (nfaces,NGLLSF)
 * @param ibool      mesh connectivity (global node at the GLL point)
 * @param ig2local_el     global node -> solid local dof
 * @param q_elem     element-wise q on the acoustic batch, (nspec_ac,NDIM,NGLLEM)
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
    View<const Real,3> q_elem,
    View<const Real,2> g,
    View<Real,2>       force_el,
    int fluid_offset, int nfaces, bool gpu_mode = false);

/**
 * @brief Apply (I + dt [Omega]x)^-1 to every 3-vector node-wise, the exact
 *        mass-lumped Coriolis inverse of Elasto_Gravity.pdf Eq. (136):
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

/**
 * @brief Coriolis load of the fluid auxiliary equation, Eq. (96).
 *
 * Adds -2 (Omega x [grad(chi_dot) + w_dot]) to the auxiliary residual, i.e.
 * the explicit -C_uchi chi_dot - C_uu u_dot pair of Eq. (115). The implicit
 * half of the Coriolis operator is supplied separately by
 * apply_coriolis_block_inverse; this is the part that acts on the PREDICTOR
 * velocities and cannot be folded into that 3x3 solve.
 *
 * Unlike the solid Coriolis term there is no density weight: M_uu is the plain
 * lumped mass int psi psi dV, matching the undensitied int u_ddot psi dV of
 * Eq. (96).
 *
 * grad(chi_dot) is formed element-wise here rather than taken from
 * AcousticSolver::displ, which holds rho^-1 grad(chi) and not grad(chi_dot).
 *
 * @param dchi     chi_dot on ACOUSTIC dofs, shape(ndof_ac)
 * @param w_dot    auxiliary velocity, shape(ndof_ac,NDIM)
 * @param ac_conn  acoustic connectivity, shape(nspec_ac,NGLLEM)
 * @param force    auxiliary force accumulator, shape(ndof_ac,NDIM)
 */
void add_aux_coriolis_force(
    View<const Real,1> dchi,
    View<const Real,2> w_dot,
    const Real omega[3],
    View<const int,2>  ac_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode = false);

/**
 * @brief Fluid-side GammaF interface trace of the auxiliary equation, Eq. (96).
 *
 * The auxiliary weak form retains its own fluid-side n.GammaF boundary
 * integral -- "included in Kuu and Kuchi" in the notation of Eq. (99) -- which
 * is evaluated entirely from fluid unknowns and introduces no solid traction
 * block. This is the counterpart of add_interface_gravity_force_ac2el, over the
 * same faces and with the same integrand, but scattered onto the ACOUSTIC dofs
 * and with the opposite sign: the fluid outward normal is +n while the solid
 * one is -n.
 *
 * @param ac_conn   acoustic connectivity, used to reach the auxiliary dof
 * @param q_elem    element-wise grad(chi), (nspec_ac,NDIM,NGLLEM)
 * @param w         auxiliary field, added to q_elem to form q
 * @param g         NODAL reference gravity, shape(ndof,NDIM)
 * @param ibool     mesh connectivity, used only to sample g
 * @param force_ac  auxiliary force accumulator, shape(ndof_ac,NDIM)
 */
void add_interface_gravity_force_ac2ac(
    View<const int,1>  faces,
    View<const int,2>  gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2>  ac_conn,
    View<const Real,3> q_elem,
    View<const Real,2> w,
    View<const Real,2> g,
    View<const int,2>  ibool,
    View<Real,2>       force_ac,
    int fluid_offset, int nfaces, bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
