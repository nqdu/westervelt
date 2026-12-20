// Metal counterpart of kernels/gpu/gravity.cu (gpu-portability plan 4.10).
// Not ported: every launcher aborts. Reason: GASI / Krylov gravity solvers only (refused at init on Metal); fp64 atomics.

#if defined(__METAL_VERSION__)

// no MSL kernels

#else // the launchers

#include "kernels/metal/common.h"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "constants.hpp"

namespace WaveSem3D
{
namespace kernels
{

void add_poisson_stiffness_gpu(
    View<const Real,1> x, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used)
{ mpi::abort("add_poisson_stiffness_gpu: not available on the Metal backend"); }

void assemble_poisson_mass_source_gpu(
    View<const Real,2> rho, Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const uint8_t,1> is_inf_elem,
    View<Real,1> y, int ispec_start, int nspec_used)
{ mpi::abort("assemble_poisson_mass_source_gpu: not available on the Metal backend"); }

void assemble_poisson_grad_source_gpu(
    View<const Real,3> v, Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used, int v_offset)
{ mpi::abort("assemble_poisson_grad_source_gpu: not available on the Metal backend"); }

void assemble_poisson_solid_source_gpu(
    View<const Real,2> rho, View<const Real,2> displ, View<const int,2> conn_el,
    Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used, int solid_offset)
{ mpi::abort("assemble_poisson_solid_source_gpu: not available on the Metal backend"); }

void assemble_pressure_source_gpu(
    View<const Real,2> rho, View<const Real,2> g_node, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used)
{ mpi::abort("assemble_pressure_source_gpu: not available on the Metal backend"); }

void compute_scalar_gradient_gpu(
    View<const Real,1> x, View<const int,2> conn, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,3> grad,
    int ispec_start, int nspec_used)
{ mpi::abort("compute_scalar_gradient_gpu: not available on the Metal backend"); }

void project_reference_gravity_gpu(
    View<const Real,1> phi0, View<const int,2> conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<const Real,2> globcoord,
    Real omega_x, Real omega_y, Real omega_z,
    View<const uint8_t,1> is_inf_elem, View<Real,2> g_num, View<Real,1> vol,
    int ispec_start, int nspec_used)
{ mpi::abort("project_reference_gravity_gpu: not available on the Metal backend"); }

void compute_gravity_gradient_gpu(
    View<const Real,2> g_node, View<const int,2> conn, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,4> H,
    int ispec_start, int nspec_used)
{ mpi::abort("compute_gravity_gradient_gpu: not available on the Metal backend"); }

void hydrostatic_residual_gpu(
    View<const Real,1> p0, View<const Real,2> rho, View<const Real,2> g_node,
    View<const int,2> conn, View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, double &num, double &den,
    int ispec_start, int nspec_used)
{ mpi::abort("hydrostatic_residual_gpu: not available on the Metal backend"); }

void add_gravity_force_el_gpu(
    View<const Real,2> displ, View<const Real,2> rho,
    View<const Real,4> H, View<const Real,3> grad_phi, View<const int,2> conn,
    View<const Real,2> jacodet, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{ mpi::abort("add_gravity_force_el_gpu: not available on the Metal backend"); }

void add_prestress_force_el_gpu(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{ mpi::abort("add_prestress_force_el_gpu: not available on the Metal backend"); }

void apply_coriolis_block_inverse_gpu(
    View<Real,2> a, Real ox, Real oy, Real oz, Real dt, Real denom)
{ mpi::abort("apply_coriolis_block_inverse_gpu: not available on the Metal backend"); }

void add_coriolis_force_el_gpu(
    View<const Real,2> v, View<const Real,2> weight,
    Real ox, Real oy, Real oz, View<const int,2> conn,
    View<const Real,2> jacodet, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{ mpi::abort("add_coriolis_force_el_gpu: not available on the Metal backend"); }

void gasi_fluid_source_gpu(
    View<const Real,2> rho, View<const Real,3> ac_displ, View<const Real,3> w,
    View<Real,3> fluid_q, int fluid_offset, int nspec_ac)
{ mpi::abort("gasi_fluid_source_gpu: not available on the Metal backend"); }

void add_fluid_scalar_gravity_force_gpu(
    View<const Real,1> chi, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,3> kg, View<const int,2> conn_ac, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,1> force,
    int ispec_start, int nspec_used, int offset)
{ mpi::abort("add_fluid_scalar_gravity_force_gpu: not available on the Metal backend"); }

void gasi_aux_acceleration_gpu(
    View<const Real,1> dchi, View<const Real,1> ddchi, Real half_dt,
    View<const Real,3> w_dot, View<const Real,3> fluid_q, View<const Real,3> kg,
    View<const Real,3> A, View<const Real,2> rho, View<const Real,2> g,
    View<const Real,3> grad_phi, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,4> jacomat, Real ox, Real oy, Real oz, Real dt,
    View<Real,3> w_ddot, int fluid_offset, int nspec_ac)
{ mpi::abort("gasi_aux_acceleration_gpu: not available on the Metal backend"); }

void add_interface_gravity_force_ac2el_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces)
{ mpi::abort("add_interface_gravity_force_ac2el_gpu: not available on the Metal backend"); }

void gasi_fluid_observables_gpu(
    View<const Real,3> fluid_q, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,2> g, View<const int,2> mesh_conn, View<Real,3> qg,
    View<Real,3> u_over_rho, int fluid_offset, int nspec_ac)
{ mpi::abort("gasi_fluid_observables_gpu: not available on the Metal backend"); }

void add_prestress_force_el_adjoint_gpu(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{ mpi::abort("add_prestress_force_el_adjoint_gpu: not available on the Metal backend"); }

void add_interface_gravity_force_ac2el_adjoint_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces)
{ mpi::abort("add_interface_gravity_force_ac2el_adjoint_gpu: not available on the Metal backend"); }

void gasi_aux_adjoint_acceleration_gpu(
    View<const Real,1> eta, View<const Real,3> mu_dot, View<const Real,3> mu,
    View<const Real,3> kg, View<const Real,3> A, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,3> grad_psi, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,4> jacomat,
    Real ox, Real oy, Real oz, Real dt, View<Real,3> mu_ddot,
    int fluid_offset, int nspec_ac)
{ mpi::abort("gasi_aux_adjoint_acceleration_gpu: not available on the Metal backend"); }

void add_fluid_scalar_gravity_force_adjoint_gpu(
    View<const Real,1> eta, View<const Real,3> mu, View<const Real,3> mu_dot,
    View<const Real,3> mu_ddot, View<const Real,2> rho, View<const Real,3> kg,
    View<const Real,3> A, View<const Real,2> g, View<const Real,3> grad_psi,
    Real ox, Real oy, Real oz, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,1> force,
    int ispec_start, int nspec_used, int offset)
{ mpi::abort("add_fluid_scalar_gravity_force_adjoint_gpu: not available on the Metal backend"); }

void gasi_adjoint_pressure_load_gpu(
    View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    Real ox, Real oy, Real oz, Real dt, View<Real,1> force, View<Real,3> mu_ddot,
    int fluid_offset)
{ mpi::abort("gasi_adjoint_pressure_load_gpu: not available on the Metal backend"); }

void gasi_kappa_kernel_ac_gpu(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<Real,2> kappa_kl, int fluid_offset, int nspec_ac)
{ mpi::abort("gasi_kappa_kernel_ac_gpu: not available on the Metal backend"); }

void gasi_rho_kernel_el_gpu(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ,
    View<const Real,2> a_veloc, View<const Real,2> a_accel,
    View<const Real,3> b_grad_phi, View<const Real,3> a_grad_psi,
    View<const Real,2> rho, View<const Real,4> H, View<const Real,2> g,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,4> jacomat,
    Real ox, Real oy, Real oz, View<Real,2> rho_kl, int solid_offset, int nspec_el)
{ mpi::abort("gasi_rho_kernel_el_gpu: not available on the Metal backend"); }

void gasi_rho_kernel_ac_gpu(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,3> b_grad_phi, View<const Real,2> rho,
    View<const Real,2> kappa, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<Real,2> rho_kl, int fluid_offset, int nspec_ac)
{ mpi::abort("gasi_rho_kernel_ac_gpu: not available on the Metal backend"); }

void gasi_rho_kernel_interface_gpu(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,2> jacodet, View<Real,2> rho_kl,
    int fluid_offset, int nfaces)
{ mpi::abort("gasi_rho_kernel_interface_gpu: not available on the Metal backend"); }

void gasi_reference_sensitivity_el_gpu(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ, View<const Real,2> rho,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> lam_g, View<Real,4> lam_H, View<Real,3> lam_P,
    int solid_offset, int nspec_el)
{ mpi::abort("gasi_reference_sensitivity_el_gpu: not available on the Metal backend"); }

void gasi_reference_sensitivity_ac_gpu(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,3> A, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<Real,2> lam_g,
    int fluid_offset, int nspec_ac)
{ mpi::abort("gasi_reference_sensitivity_ac_gpu: not available on the Metal backend"); }

void gasi_reference_sensitivity_interface_gpu(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<Real,2> lam_g, int nfaces)
{ mpi::abort("gasi_reference_sensitivity_interface_gpu: not available on the Metal backend"); }

void gasi_reference_sensitivity_receivers_gpu(
    Real w, View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,3> fluid_q, View<const int,2> mesh_conn, View<Real,2> lam_g,
    int fluid_offset)
{ mpi::abort("gasi_reference_sensitivity_receivers_gpu: not available on the Metal backend"); }

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
