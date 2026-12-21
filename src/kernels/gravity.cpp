#include "kernels/gravity.hpp"
#include "constants.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/mpi/mpi.hpp"
#include "kernels/mxm.hpp"

#include <cmath>
#include <vector>

namespace WaveSem3D {
namespace kernels {

// ---------------------------------------------------------------------------
//  Device counterparts. The real kernels live in gpu/gravity.cu; without
//  WSEM_USE_GPU these are unreachable stubs so the dispatch below can be written
//  unconditionally. Each one mirrors the host signature minus `gpu_mode`.
// ---------------------------------------------------------------------------
#ifdef WSEM_USE_GPU
#define WSEM_GRAV_GPU_DECL ;
#else
#define WSEM_GRAV_GPU_DECL {}
#endif

void add_poisson_stiffness_gpu(
    View<const Real,1> x, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used) WSEM_GRAV_GPU_DECL

void assemble_poisson_mass_source_gpu(
    View<const Real,2> rho, Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const uint8_t,1> is_inf_elem,
    View<Real,1> y, int ispec_start, int nspec_used) WSEM_GRAV_GPU_DECL

void assemble_poisson_grad_source_gpu(
    View<const Real,3> v, Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used, int v_offset) WSEM_GRAV_GPU_DECL

void assemble_poisson_solid_source_gpu(
    View<const Real,2> rho, View<const Real,2> displ, View<const int,2> conn_el,
    Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used, int solid_offset) WSEM_GRAV_GPU_DECL

void assemble_pressure_source_gpu(
    View<const Real,2> rho, View<const Real,2> g_node, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used) WSEM_GRAV_GPU_DECL

void compute_scalar_gradient_gpu(
    View<const Real,1> x, View<const int,2> conn, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,3> grad,
    int ispec_start, int nspec_used) WSEM_GRAV_GPU_DECL

void project_reference_gravity_gpu(
    View<const Real,1> phi0, View<const int,2> conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<const Real,2> globcoord,
    Real omega_x, Real omega_y, Real omega_z,
    View<const uint8_t,1> is_inf_elem, View<Real,2> g_num, View<Real,1> vol,
    int ispec_start, int nspec_used) WSEM_GRAV_GPU_DECL

void compute_gravity_gradient_gpu(
    View<const Real,2> g_node, View<const int,2> conn, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,4> H,
    int ispec_start, int nspec_used) WSEM_GRAV_GPU_DECL

void hydrostatic_residual_gpu(
    View<const Real,1> p0, View<const Real,2> rho, View<const Real,2> g_node,
    View<const int,2> conn, View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, double &num, double &den,
    int ispec_start, int nspec_used) WSEM_GRAV_GPU_DECL

void add_gravity_force_el_gpu(
    View<const Real,2> displ, View<const Real,2> rho,
    View<const Real,4> H, View<const Real,3> grad_phi, View<const int,2> conn,
    View<const Real,2> jacodet, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void add_prestress_force_el_gpu(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void apply_coriolis_block_inverse_gpu(
    View<Real,2> a, Real ox, Real oy, Real oz, Real dt, Real denom) WSEM_GRAV_GPU_DECL

void add_coriolis_force_el_gpu(
    View<const Real,2> v, View<const Real,2> weight,
    Real ox, Real oy, Real oz, View<const int,2> conn,
    View<const Real,2> jacodet, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void gasi_fluid_source_gpu(
    View<const Real,2> rho, View<const Real,3> ac_displ, View<const Real,3> w,
    View<Real,3> fluid_q, int fluid_offset, int nspec_ac) WSEM_GRAV_GPU_DECL

void add_fluid_scalar_gravity_force_gpu(
    View<const Real,1> chi, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,3> kg, View<const int,2> conn_ac, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,1> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void gasi_aux_acceleration_gpu(
    View<const Real,1> dchi, View<const Real,1> ddchi, Real half_dt,
    View<const Real,3> w_dot, View<const Real,3> fluid_q, View<const Real,3> kg,
    View<const Real,3> A, View<const Real,2> rho, View<const Real,2> g,
    View<const Real,3> grad_phi, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,4> jacomat, Real ox, Real oy, Real oz, Real dt,
    View<Real,3> w_ddot, int fluid_offset, int nspec_ac) WSEM_GRAV_GPU_DECL

void add_interface_gravity_force_ac2el_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces) WSEM_GRAV_GPU_DECL

void gasi_fluid_observables_gpu(
    View<const Real,3> fluid_q, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,2> g, View<const int,2> mesh_conn, View<Real,3> qg,
    View<Real,3> u_over_rho, int fluid_offset, int nspec_ac) WSEM_GRAV_GPU_DECL

// the reversed adjoint (Eqs. 172-174) and its kernel accumulators
void add_prestress_force_el_adjoint_gpu(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void add_interface_gravity_force_ac2el_adjoint_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces) WSEM_GRAV_GPU_DECL

void gasi_aux_adjoint_acceleration_gpu(
    View<const Real,1> eta, View<const Real,3> mu_dot, View<const Real,3> mu,
    View<const Real,3> kg, View<const Real,3> A, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,3> grad_psi, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,4> jacomat,
    Real ox, Real oy, Real oz, Real dt, View<Real,3> mu_ddot,
    int fluid_offset, int nspec_ac) WSEM_GRAV_GPU_DECL

void add_fluid_scalar_gravity_force_adjoint_gpu(
    View<const Real,1> eta, View<const Real,3> mu, View<const Real,3> mu_dot,
    View<const Real,3> mu_ddot, View<const Real,2> rho, View<const Real,3> kg,
    View<const Real,3> A, View<const Real,2> g, View<const Real,3> grad_psi,
    Real ox, Real oy, Real oz, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,1> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void gasi_adjoint_pressure_load_gpu(
    View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    Real ox, Real oy, Real oz, Real dt, View<Real,1> force, View<Real,3> mu_ddot,
    int fluid_offset) WSEM_GRAV_GPU_DECL

void gasi_kappa_kernel_ac_gpu(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<Real,2> kappa_kl, int fluid_offset, int nspec_ac) WSEM_GRAV_GPU_DECL

void gasi_rho_kernel_el_gpu(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ,
    View<const Real,2> a_veloc, View<const Real,2> a_accel,
    View<const Real,3> b_grad_phi, View<const Real,3> a_grad_psi,
    View<const Real,2> rho, View<const Real,4> H, View<const Real,2> g,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,4> jacomat,
    Real ox, Real oy, Real oz, View<Real,2> rho_kl, int solid_offset, int nspec_el) WSEM_GRAV_GPU_DECL

void gasi_rho_kernel_ac_gpu(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,3> b_grad_phi, View<const Real,2> rho,
    View<const Real,2> kappa, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<Real,2> rho_kl, int fluid_offset, int nspec_ac) WSEM_GRAV_GPU_DECL

void gasi_rho_kernel_interface_gpu(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,2> jacodet, View<Real,2> rho_kl,
    int fluid_offset, int nfaces) WSEM_GRAV_GPU_DECL

void gasi_reference_sensitivity_el_gpu(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ, View<const Real,2> rho,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> lam_g, View<Real,4> lam_H, View<Real,3> lam_P,
    int solid_offset, int nspec_el) WSEM_GRAV_GPU_DECL

void gasi_reference_sensitivity_ac_gpu(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,3> A, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<Real,2> lam_g,
    int fluid_offset, int nspec_ac) WSEM_GRAV_GPU_DECL

void gasi_reference_sensitivity_interface_gpu(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<Real,2> lam_g, int nfaces) WSEM_GRAV_GPU_DECL

void gasi_reference_sensitivity_receivers_gpu(
    Real w, View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,3> fluid_q, View<const int,2> mesh_conn, View<Real,2> lam_g,
    int fluid_offset) WSEM_GRAV_GPU_DECL

#undef WSEM_GRAV_GPU_DECL

// Tensor-product reference derivative with a separate radial derivative matrix:
// GLL tangentially (i, j) and either GLL or GRL radially (k). Mirrors
// detail::compute_du_3comps for the finite case (h_z == h_xy).
static void compute_du_3comps_radial(
    const Real* __restrict u,
    const Real* __restrict h_xy,
    const Real* __restrict h_z,
    Real* __restrict du1,
    Real* __restrict du2,
    Real* __restrict du3)
{
    using namespace constants;
    constexpr int NG = NGLL;
    constexpr int NG2 = NG * NG;

    for(int k = 0; k < NG; ++k) {
    for(int j = 0; j < NG; ++j) {
    for(int i = 0; i < NG; ++i) {
        const int base_x = k * NG2 + j * NG;
        const int base_y = k * NG2 + i;
        const int base_z = j * NG + i;
        const int out = k * NG2 + j * NG + i;
        const Real* __restrict hp_x = h_xy + i * NG;
        const Real* __restrict hp_y = h_xy + j * NG;
        const Real* __restrict hp_z = h_z  + k * NG;

        Real s1 = 0, s2 = 0, s3 = 0;
        for(int p = 0; p < NG; ++p) {
            s1 += u[base_x + p]          * hp_x[p];
            s2 += u[base_y + p * NG]     * hp_y[p];
            s3 += u[base_z + p * NG2]    * hp_z[p];
        }
        du1[out] = s1;
        du2[out] = s2;
        du3[out] = s3;
    }}}
}

/**
 * @brief y += K_phi x with K_phi = sum_e int grad(x).grad(psi) dV.
 *
 * Mirrors compute_forces_heat() with a unit conductivity, but keeps the
 * positive sign: this routine returns +K x.
 */
void add_poisson_stiffness(
    View<const Real,1> x,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, bool gpu_mode)
{
    if(gpu_mode) {
        add_poisson_stiffness_gpu(x, conn, jacodet, jacomat, is_inf_elem, y,
                                  ispec_start, nspec_used);
        return;
    }

    using namespace constants;
    const Real* __restrict hp = libgll::hprime.data();
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();
    const Real* __restrict hp_grl = libgrl::hprime.data();
    const Real* __restrict wgrl3D = libgrl::wgrl_elem.data();

    alignas(32) Real u[NGLLEM], grad[NDIM][NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const bool inf = is_inf_elem(ispec) != 0;
        const Real* __restrict hp_z  = inf ? hp_grl  : hp;
        const Real* __restrict w3d   = inf ? wgrl3D : wgll3D;

        for(int q = 0; q < NGLLEM; ++q) {
            u[q] = x(conn(ispec,q));
        }

        // reference-coordinate derivatives, then to physical space. The
        // jacobian of an infinite element is already expressed w.r.t. the GRL
        // radial coordinate, so the radial derivative uses the GRL matrix.
        compute_du_3comps_radial(u, hp, hp_z, tempx, tempy, tempz);

        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ispec, 0, 0, 0));
        for(int q = 0; q < NGLLEM; ++q) {
            Real dudx = tempx[q], dudy = tempy[q], dudz = tempz[q];
            tempx[q] = dudx * jm(0,0,q) + dudy * jm(1,0,q) + dudz * jm(2,0,q);
            tempy[q] = dudx * jm(0,1,q) + dudy * jm(1,1,q) + dudz * jm(2,1,q);
            tempz[q] = dudx * jm(0,2,q) + dudy * jm(1,2,q) + dudz * jm(2,2,q);
        }

        // weight the flux and transform the test-function derivative
        for(int q = 0; q < NGLLEM; ++q) {
            Real J = w3d[q] * jacodet(ispec, q);
            Real u0[NDIM] = { tempx[q], tempy[q], tempz[q] };
            for(int a = 0; a < NDIM; ++a) {
                grad[a][q] = J * (u0[0] * jm(a, 0, q) +
                                  u0[1] * jm(a, 1, q) +
                                  u0[2] * jm(a, 2, q));
            }
        }

        detail::compute_dchidxi_single(grad[0], hpT, 0, tempx);
        detail::compute_dchidxi_single(grad[1], hpT, 1, tempy);
        detail::compute_dchidxi_single(grad[2], inf ? libgrl::hprimeT.data() : hpT, 2, tempz);

        for(int q = 0; q < NGLLEM; ++q) {
            y(conn(ispec, q)) += tempx[q] + tempy[q] + tempz[q];
        }
    }
}

/**
 * @brief y += -4 pi G sum_e int rho psi dV; diagonal at the GLL nodes.
 */
void assemble_poisson_mass_source(
    View<const Real,2> rho,
    Real four_pi_G,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, bool gpu_mode)
{
    if(gpu_mode) {
        assemble_poisson_mass_source_gpu(rho, four_pi_G, conn, jacodet,
                                         is_inf_elem, y, ispec_start, nspec_used);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3D = libgll::wgll_elem.data();
    const Real* __restrict wgrl3D = libgrl::wgrl_elem.data();

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const Real* __restrict w3d = is_inf_elem(ispec) != 0 ? wgrl3D : wgll3D;
        for(int q = 0; q < NGLLEM; ++q) {
            Real Jw = w3d[q] * jacodet(ispec, q);
            y(conn(ispec, q)) += -four_pi_G * rho(ispec, q) * Jw;
        }
    }
}

/**
 * @brief y += -4 pi G sum_e int v . grad(psi) dV.
 *
 * The vector v is a physical vector at the GLL points; the assembly mirrors the
 * heat flux path with v in place of k grad(theta).
 */
// Contraction shared by the two halves of the wave-field load; they differ only
// in how v is obtained at a GLL point. v_at(ispec, q, v0) writes it into v0.
template<class SourceAt>
static void poisson_grad_source_core_(
    const SourceAt &v_at,
    Real four_pi_G,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used)
{
    using namespace constants;
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();
    const Real* __restrict hpT_grl = libgrl::hprimeT.data();
    const Real* __restrict wgrl3D = libgrl::wgrl_elem.data();

    alignas(32) Real grad[NDIM][NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const bool inf = is_inf_elem(ispec) != 0;
        const Real* __restrict hpT_z = inf ? hpT_grl : hpT;
        const Real* __restrict w3d   = inf ? wgrl3D : wgll3D;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ispec, 0, 0, 0));

        for(int q = 0; q < NGLLEM; ++q) {
            Real J = w3d[q] * jacodet(ispec, q);
            Real v0[NDIM];
            v_at(ispec, q, v0);
            for(int a = 0; a < NDIM; ++a) {
                grad[a][q] = J * (v0[0] * jm(a, 0, q) +
                                  v0[1] * jm(a, 1, q) +
                                  v0[2] * jm(a, 2, q));
            }
        }

        detail::compute_dchidxi_single(grad[0], hpT, 0, tempx);
        detail::compute_dchidxi_single(grad[1], hpT, 1, tempy);
        detail::compute_dchidxi_single(grad[2], hpT_z, 2, tempz);

        for(int q = 0; q < NGLLEM; ++q) {
            y(conn(ispec, q)) += -four_pi_G * (tempx[q] + tempy[q] + tempz[q]);
        }
    }
}

void assemble_poisson_grad_source(
    View<const Real,3> v,
    Real four_pi_G,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, int v_offset, bool gpu_mode)
{
    if(gpu_mode) {
        assemble_poisson_grad_source_gpu(v, four_pi_G, conn, jacodet, jacomat,
                                         is_inf_elem, y, ispec_start, nspec_used,
                                         v_offset);
        return;
    }

    poisson_grad_source_core_(
        [&](int ispec, int q, Real *v0) {
            const int iv = ispec - v_offset;
            for(int i = 0; i < constants::NDIM; ++i) v0[i] = v(iv, i, q);
        },
        four_pi_G, conn, jacodet, jacomat, is_inf_elem, y, ispec_start, nspec_used);
}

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
    int ispec_start, int nspec_used, int solid_offset, bool gpu_mode)
{
    if(gpu_mode) {
        assemble_poisson_solid_source_gpu(rho, displ, conn_el, four_pi_G, conn,
                                          jacodet, jacomat, is_inf_elem, y,
                                          ispec_start, nspec_used, solid_offset);
        return;
    }

    poisson_grad_source_core_(
        [&](int ispec, int q, Real *v0) {
            const Real r = rho(ispec, q);
            const int d = conn_el(ispec - solid_offset, q);
            for(int i = 0; i < constants::NDIM; ++i) v0[i] = r * displ(d, i);
        },
        four_pi_G, conn, jacodet, jacomat, is_inf_elem, y, ispec_start, nspec_used);
}

/**
 * @brief y += sum_e int v . grad(psi) dV, the pressure LS source of Eq. (88).
 *
 * Byte-for-byte the assemble_poisson_grad_source contraction with two changes:
 * the sign is positive and the -4 pi G factor is dropped, because v already
 * carries rho0 g.
 */
void assemble_pressure_source(
    View<const Real,2> rho,
    View<const Real,2> g_node,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, bool gpu_mode)
{
    if(gpu_mode) {
        assemble_pressure_source_gpu(rho, g_node, conn, jacodet, jacomat,
                                     is_inf_elem, y, ispec_start, nspec_used);
        return;
    }

    using namespace constants;
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();
    const Real* __restrict hpT_grl = libgrl::hprimeT.data();
    const Real* __restrict wgrl3D = libgrl::wgrl_elem.data();

    alignas(32) Real grad[NDIM][NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const bool inf = is_inf_elem(ispec) != 0;
        const Real* __restrict hpT_z = inf ? hpT_grl : hpT;
        const Real* __restrict w3d   = inf ? wgrl3D : wgll3D;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ispec, 0, 0, 0));

        for(int q = 0; q < NGLLEM; ++q) {
            Real J = w3d[q] * jacodet(ispec, q);
            // v = rho0 g, formed here rather than staged through an
            // element-sized buffer
            const int inode = conn(ispec, q);
            const Real r = rho(ispec, q);
            Real v0[NDIM] = { r * g_node(inode,0),
                              r * g_node(inode,1),
                              r * g_node(inode,2) };
            for(int a = 0; a < NDIM; ++a) {
                grad[a][q] = J * (v0[0] * jm(a, 0, q) +
                                  v0[1] * jm(a, 1, q) +
                                  v0[2] * jm(a, 2, q));
            }
        }

        detail::compute_dchidxi_single(grad[0], hpT, 0, tempx);
        detail::compute_dchidxi_single(grad[1], hpT, 1, tempy);
        detail::compute_dchidxi_single(grad[2], hpT_z, 2, tempz);

        for(int q = 0; q < NGLLEM; ++q) {
            y(conn(ispec, q)) += tempx[q] + tempy[q] + tempz[q];
        }
    }
}

/**
 * @brief core of both gradient routines: element values f(ispec,q) -> d f/d X_c.
 */
static void elem_gradient_(
    View<const Real,2> f,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,3>       grad,
    int ispec_start, int nspec_used)
{
    using namespace constants;
    const Real* __restrict hp = libgll::hprime.data();
    const Real* __restrict hp_grl = libgrl::hprime.data();

    alignas(32) Real u[NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const Real* __restrict hp_z = is_inf_elem(ispec) != 0 ? hp_grl : hp;

        for(int q = 0; q < NGLLEM; ++q) {
            u[q] = f(ispec, q);
        }

        compute_du_3comps_radial(u, hp, hp_z, tempx, tempy, tempz);

        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ispec, 0, 0, 0));
        for(int q = 0; q < NGLLEM; ++q) {
            Real dudx = tempx[q], dudy = tempy[q], dudz = tempz[q];
            grad(ispec,0,q) = dudx * jm(0,0,q) + dudy * jm(1,0,q) + dudz * jm(2,0,q);
            grad(ispec,1,q) = dudx * jm(0,1,q) + dudy * jm(1,1,q) + dudz * jm(2,1,q);
            grad(ispec,2,q) = dudx * jm(0,2,q) + dudy * jm(1,2,q) + dudz * jm(2,2,q);
        }
    }
}

void compute_scalar_gradient(
    View<const Real,1> x,
    View<const int,2>  conn,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,3>       grad,
    int ispec_start, int nspec_used, bool gpu_mode)
{
    if(gpu_mode) {
        compute_scalar_gradient_gpu(x, conn, jacomat, is_inf_elem, grad,
                                    ispec_start, nspec_used);
        return;
    }

    using namespace constants;
    alignas(32) Real f[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        for(int q = 0; q < NGLLEM; ++q) {
            f[q] = x(conn(ispec, q));
        }
        // elem_gradient_ works on a 2D view; rebuild one element at a time
        View<const Real,2> fe(f, 1, NGLLEM);
        View<Real,3> ge(&grad(ispec, 0, 0), 1, NDIM, NGLLEM);
        // pass a one-element flag view so the radial basis follows this element
        View<const uint8_t,1> inf1(is_inf_elem.data_handle() + ispec, 1);
        elem_gradient_(fe, View<const Real,4>(&jacomat(ispec,0,0,0), 1, NDIM, NDIM, NGLLEM),
                       inf1, ge, 0, 1);
    }
}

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
    int ispec_start, int nspec_used, bool gpu_mode)
{
    if(gpu_mode) {
        project_reference_gravity_gpu(phi0, conn, jacodet, jacomat, globcoord,
                                      omega_x, omega_y, omega_z, is_inf_elem,
                                      g_num, vol, ispec_start, nspec_used);
        return;
    }

    using namespace constants;
    const Real* __restrict hp     = libgll::hprime.data();
    const Real* __restrict hp_grl = libgrl::hprime.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();
    const Real* __restrict wgrl3D = libgrl::wgrl_elem.data();

    const Real O2 = omega_x*omega_x + omega_y*omega_y + omega_z*omega_z;
    const Real Om[NDIM] = { omega_x, omega_y, omega_z };

    alignas(32) Real u[NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        // infinite elements differentiate AND integrate the radial direction
        // with the GRL basis and weights
        const bool inf = is_inf_elem(ispec) != 0;
        const Real* __restrict hp_z = inf ? hp_grl : hp;
        const Real* __restrict w3d  = inf ? wgrl3D : wgll3D;

        for(int q = 0; q < NGLLEM; ++q) {
            u[q] = phi0(conn(ispec, q));
        }
        compute_du_3comps_radial(u, hp, hp_z, tempx, tempy, tempz);

        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ispec, 0, 0, 0));
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            const Real dudx = tempx[q], dudy = tempy[q], dudz = tempz[q];

            const Real xc[NDIM] = { globcoord(inode, 0),
                                    globcoord(inode, 1),
                                    globcoord(inode, 2) };
            const Real Odotx = omega_x*xc[0] + omega_y*xc[1] + omega_z*xc[2];
            const Real w = w3d[q] * jacodet(ispec, q);

            for(int i = 0; i < NDIM; ++i) {
                const Real dphi = dudx * jm(0,i,q) + dudy * jm(1,i,q) + dudz * jm(2,i,q);
                const Real gradPsi = -O2 * xc[i] + Odotx * Om[i];
                g_num(inode, i) += w * (-(dphi + gradPsi));
            }
            vol(inode) += w;
        }
    }
}

void compute_gravity_gradient(
    View<const Real,2> g_node,
    View<const int,2>  conn,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,4>       H,
    int ispec_start, int nspec_used, bool gpu_mode)
{
    if(gpu_mode) {
        compute_gravity_gradient_gpu(g_node, conn, jacomat, is_inf_elem, H,
                                     ispec_start, nspec_used);
        return;
    }

    using namespace constants;
    const Real* __restrict hp     = libgll::hprime.data();
    const Real* __restrict hp_grl = libgrl::hprime.data();

    alignas(32) Real u[NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const Real* __restrict hp_z = (is_inf_elem(ispec) != 0) ? hp_grl : hp;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ispec, 0, 0, 0));

        for(int c = 0; c < NDIM; ++c) {
            for(int q = 0; q < NGLLEM; ++q) {
                u[q] = g_node(conn(ispec, q), c);
            }
            compute_du_3comps_radial(u, hp, hp_z, tempx, tempy, tempz);

            for(int q = 0; q < NGLLEM; ++q) {
                const Real dudx = tempx[q], dudy = tempy[q], dudz = tempz[q];
                for(int j = 0; j < NDIM; ++j) {
                    H(ispec, c, j, q) = dudx * jm(0,j,q)
                                      + dudy * jm(1,j,q)
                                      + dudz * jm(2,j,q);
                }
            }
        }
    }
}

void hydrostatic_residual(
    View<const Real,1> p0,
    View<const Real,2> rho,
    View<const Real,2> g_node,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    double &num, double &den,
    int ispec_start, int nspec_used, bool gpu_mode)
{
    if(gpu_mode) {
        hydrostatic_residual_gpu(p0, rho, g_node, conn, jacodet, jacomat,
                                 is_inf_elem, num, den, ispec_start, nspec_used);
        return;
    }

    using namespace constants;
    const Real* __restrict hp     = libgll::hprime.data();
    const Real* __restrict hp_grl = libgrl::hprime.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();
    const Real* __restrict wgrl3D = libgrl::wgrl_elem.data();

    alignas(32) Real u[NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const bool inf = is_inf_elem(ispec) != 0;
        const Real* __restrict hp_z = inf ? hp_grl : hp;
        const Real* __restrict w3d  = inf ? wgrl3D : wgll3D;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ispec, 0, 0, 0));

        for(int q = 0; q < NGLLEM; ++q) {
            u[q] = p0(conn(ispec, q));
        }
        compute_du_3comps_radial(u, hp, hp_z, tempx, tempy, tempz);

        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            const Real w = w3d[q] * jacodet(ispec, q);
            const Real r = rho(ispec, q);
            const Real dudx = tempx[q], dudy = tempy[q], dudz = tempz[q];

            double n2 = 0.0, d2 = 0.0;
            for(int i = 0; i < NDIM; ++i) {
                const double gp = dudx * jm(0,i,q) + dudy * jm(1,i,q) + dudz * jm(2,i,q);
                const double rg = r * g_node(inode, i);
                const double res = rg - gp;
                n2 += res * res;
                d2 += rg * rg;
            }
            num += w * n2;
            den += w * d2;
        }
    }
}

/**
 * @brief Divergence of a gravity prestress tensor Gamma, into `force`.
 *
 *   Gamma_ji = diag delta_ji - rho s_j g_i      (Voigt [xx yy zz zy zx yx])
 *
 * with diag = s.grad(p0) for the reference-pressure prestress Gamma_p,S of
 * Eq. (55); diag = rho s.g is its hydrostatic special case. The weak term -int Gamma_ji d_j psi_i dV reuses
 * the elastic stress-divergence contraction with sigma = Gamma^T, accumulated
 * with the elastic kernel's minus sign.
 *
 * @param diagq  diagonal driver at the GLL points, shape(NGLLEM)
 */
static void gravity_divergence_core_(
    View<const Real,2> displ,
    View<const Real,2> rho,
    const Real* diagq,
    const Real* gxq, const Real* gyq, const Real* gzq,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       force,
    int ispec, int ielem)
{
    using namespace constants;
    const Real* __restrict hpT    = libgll::hprimeT.data();
    const Real* __restrict wgll3d = libgll::wgll_elem.data();

    // Gam[i][j] = Gamma_ji. Gamma_ji = dg delta_ji - rho s_j g_i is NOT
    // symmetric, so it cannot go through the Voigt-6 path the elastic kernel
    // uses for its symmetrised stress: all nine components are carried.
    alignas(32) Real Gam[NDIM][NDIM][NGLLEM];
    alignas(32) Real sh_force[NDIM][NGLLEM];
    alignas(32) Real sh_u[NDIM][NGLLEM];
    alignas(32) Real temp[NDIM][NGLLEM];
    alignas(32) Real wtmp[NGLLEM];
    alignas(32) Real sx[NGLLEM], sy[NGLLEM], sz[NGLLEM];

    // displacement at every GLL point, and Gamma^T
    for(int q = 0; q < NGLLEM; ++q) {
        const int inode = conn(ispec, q);
        sx[q] = displ(inode, 0);
        sy[q] = displ(inode, 1);
        sz[q] = displ(inode, 2);

        const Real r = rho(ielem, q);
        const Real gx = gxq[q], gy = gyq[q], gz = gzq[q];
        const Real dg = diagq[q];

        const Real gv[NDIM] = {gx, gy, gz};
        const Real sv[NDIM] = {sx[q], sy[q], sz[q]};
        for(int i = 0; i < NDIM; ++i)
            for(int j = 0; j < NDIM; ++j)
                Gam[i][j][q] = (i == j ? dg : Real(0)) - r * sv[j] * gv[i];

        sh_force[0][q] = 0; sh_force[1][q] = 0; sh_force[2][q] = 0;
    }

    const Real* __restrict Jd = &jacodet(ielem, 0);
    const Real* __restrict J  = &jacomat(ielem, 0, 0, 0);
    for(int q = 0; q < NGLLEM; ++q) wtmp[q] = Jd[q] * wgll3d[q];

    for(int ic = 0; ic < NDIM; ++ic) {
        const Real* __restrict jx = J + (ic*NDIM+0)*NGLLEM;
        const Real* __restrict jy = J + (ic*NDIM+1)*NGLLEM;
        const Real* __restrict jz = J + (ic*NDIM+2)*NGLLEM;

        // sh_u[i] = sum_j Gamma_ji * dxi_ic/dx_j
        for(int i = 0; i < NDIM; ++i)
            for(int q = 0; q < NGLLEM; ++q)
                sh_u[i][q] = (Gam[i][0][q]*jx[q] + Gam[i][1][q]*jy[q]
                            + Gam[i][2][q]*jz[q]) * wtmp[q];

        detail::compute_dudxi_single(sh_u[0], sh_u[1], sh_u[2], hpT, ic,
                                     temp[0], temp[1], temp[2]);
        for(int q = 0; q < NGLLEM; ++q) {
            sh_force[0][q] += temp[0][q];
            sh_force[1][q] += temp[1][q];
            sh_force[2][q] += temp[2][q];
        }
    }

    // scatter the Gamma divergence (with the elastic kernel's minus sign)
    for(int q = 0; q < NGLLEM; ++q) {
        const int inode = conn(ispec, q);
        force(inode,0) -= sh_force[0][q];
        force(inode,1) -= sh_force[1][q];
        force(inode,2) -= sh_force[2][q];
    }
}

/**
 * @brief Solid gravity loads of Elasto_Gravity.pdf Eq. (107) that are NOT a
 *        divergence: + int rho s_j H_ji psi_i dV - int rho d_i phi psi_i dV.
 *
 * Both are diagonal at the GLL nodes. The gravity-prestress tensor Gamma_p,S of
 * Eq. (55) is assembled by add_prestress_force_el, and only there: this routine
 * used to add the divergence of the hydrostatic rho[(s.g)I - s(x)g] as well,
 * which is the same tensor wherever grad(p0) = rho g, so the coupled step
 * applied it twice.
 */
void add_gravity_force_el(
    View<const Real,2> displ,
    View<const Real,2> rho,
    View<const Real,4> H,
    View<const Real,3> grad_phi,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_gravity_force_el_gpu(displ, rho, H, grad_phi, conn, jacodet,
                                 force, ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        const Real* __restrict Jd = &jacodet(ielem, 0);
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            const Real Jw = Jd[q] * wgll3d[q];
            const Real r = rho(ielem, q);
            const Real sx = displ(inode,0), sy = displ(inode,1), sz = displ(inode,2);

            for(int i = 0; i < NDIM; ++i) {
                // H_ji = d_j g_i is stored at H(ielem, j, i, q)
                const Real sH = sx*H(ielem, 0, i, q)
                              + sy*H(ielem, 1, i, q)
                              + sz*H(ielem, 2, i, q);
                force(inode,i) += Jw * r * (sH - grad_phi(ielem, i, q));
            }
        }
    }
}

/**
 * @brief Reference-pressure prestress force, Elasto_Gravity.pdf Eq. (91)/(92):
 *
 *   d_j Gamma_p,S_ji = d_i(s . grad p0S) - d_j(rhoS s_j g_i),
 *   Gamma_p,S_ji     = (s . grad p0S) delta_ji - rhoS s_j g_i.
 *
 * This is the only place the solid Gamma divergence is assembled; the
 * rho s.H / -rho grad(phi) loads are add_gravity_force_el's. `p0S` is nodal
 * and enters only through its element-wise gradient `grad_p0`.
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
    View<const int,2>  mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_prestress_force_el_gpu(displ, rho, grad_p0, g, conn, mesh_conn, jacodet,
                                   jacomat, force, ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        alignas(32) Real gx[NGLLEM], gy[NGLLEM], gz[NGLLEM];
        alignas(32) Real diag[NGLLEM];
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            // g is in the mesh numbering, displ in the solver's
            const int gnode = mesh_conn(ielem, q);
            gx[q] = g(gnode, 0);
            gy[q] = g(gnode, 1);
            gz[q] = g(gnode, 2);
            diag[q] = displ(inode,0)*grad_p0(ielem,0,q)
                    + displ(inode,1)*grad_p0(ielem,1,q)
                    + displ(inode,2)*grad_p0(ielem,2,q);
        }
        gravity_divergence_core_(displ, rho, diag, gx, gy, gz,
                                 conn, jacodet, jacomat, force, ispec, ielem);
    }
}

/**
 * @brief (I + dt [Omega]x)^-1 applied node-wise, Eq. (171).
 */
void apply_coriolis_block_inverse(
    View<Real,2> a,
    const Real omega[3],
    Real dt,
    bool gpu_mode)
{
    const Real O2 = omega[0]*omega[0] + omega[1]*omega[1] + omega[2]*omega[2];
    if(O2 == 0.0) return; // no rotation: identity, original scheme

    const Real denom = 1.0 + dt*dt*O2;
    if(gpu_mode) {
        apply_coriolis_block_inverse_gpu(a, omega[0], omega[1], omega[2], dt, denom);
        return;
    }
    const int ndof = static_cast<int>(a.extent(0));
    for(int n = 0; n < ndof; n ++) {
        const Real ax = a(n,0), ay = a(n,1), az = a(n,2);

        // cross = Omega x a
        const Real cx = omega[1]*az - omega[2]*ay;
        const Real cy = omega[2]*ax - omega[0]*az;
        const Real cz = omega[0]*ay - omega[1]*ax;
        const Real Odota = omega[0]*ax + omega[1]*ay + omega[2]*az;

        a(n,0) = (ax - dt*cx + dt*dt*Odota*omega[0]) / denom;
        a(n,1) = (ay - dt*cy + dt*dt*Odota*omega[1]) / denom;
        a(n,2) = (az - dt*cz + dt*dt*Odota*omega[2]) / denom;
    }
}

/**
 * @brief Explicit Coriolis load -2 weight (Omega x v).
 */
void add_coriolis_force_el(
    View<const Real,2> v,
    View<const Real,2> weight,
    const Real omega[3],
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(gpu_mode) {
        add_coriolis_force_el_gpu(v, weight, omega[0], omega[1], omega[2], conn,
                                  jacodet, force, ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            const Real Jw = wgll3d[q] * jacodet(ielem, q);
            const Real w = weight(ielem, q);
            const Real vx = v(inode,0), vy = v(inode,1), vz = v(inode,2);

            force(inode,0) += -2.0 * w * Jw * (omega[1]*vz - omega[2]*vy);
            force(inode,1) += -2.0 * w * Jw * (omega[2]*vx - omega[0]*vz);
            force(inode,2) += -2.0 * w * Jw * (omega[0]*vy - omega[1]*vx);
        }
    }
}

// ===========================================================================
//  GASI fluid kernels for the Eulerian-pressure potential of
//  Elasto_Gravity.pdf (2026-11-11): chi_ddot = -p_E, element-local u.
// ===========================================================================

/**
 * @brief physical gradient, on the plain GLL basis, of element values f[q]
 *        of the mesh element `ielem` (fluid elements are never infinite).
 */
static void fluid_elem_gradient_(
    const Real* __restrict f,
    View<const Real,4> jacomat,
    int ielem,
    Real (*grad)[constants::NGLLEM])
{
    using namespace constants;
    const Real* __restrict hp = libgll::hprime.data();
    alignas(32) Real tx[NGLLEM], ty[NGLLEM], tz[NGLLEM];
    compute_du_3comps_radial(f, hp, hp, tx, ty, tz);
    auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ielem, 0, 0, 0));
    for(int q = 0; q < NGLLEM; ++q) {
        for(int c = 0; c < NDIM; ++c) {
            grad[c][q] = tx[q] * jm(0,c,q) + ty[q] * jm(1,c,q) + tz[q] * jm(2,c,q);
        }
    }
}

void gasi_fluid_source(
    View<const Real,2> rho, View<const Real,3> ac_displ, View<const Real,3> w,
    View<Real,3> fluid_q, int fluid_offset, int nspec_ac, bool gpu_mode)
{
    if(nspec_ac <= 0) return;
    if(gpu_mode) {
        gasi_fluid_source_gpu(rho, ac_displ, w, fluid_q, fluid_offset, nspec_ac);
        return;
    }
    using namespace constants;
    for(int fs = 0; fs < nspec_ac; ++fs) {
        const int ie = fluid_offset + fs;
        for(int q = 0; q < NGLLEM; ++q) {
            const Real r = rho(ie,q);
            for(int i = 0; i < NDIM; ++i) {
                fluid_q(fs,i,q) = r * ac_displ(fs,i,q) + w(fs,i,q);
            }
        }
    }
}

void gasi_fluid_coefficients(
    View<const Real,2> rho_ac, View<const Real,2> kappa_ac,
    View<const Real,2> g_node, View<const int,2> mesh_conn,
    View<const Real,4> jacomat, View<Real,3> kg, View<Real,3> A,
    int fluid_offset, int nspec_ac)
{
    using namespace constants;
    alignas(32) Real lnr[NGLLEM];
    alignas(32) Real glnr[NDIM][NGLLEM];
    for(int fs = 0; fs < nspec_ac; ++fs) {
        const int ielem = fluid_offset + fs;
        for(int q = 0; q < NGLLEM; ++q) {
            const Real r = rho_ac(fs,q);
            if(!(r > 0)) {
                mpi::abort("gasi_fluid_coefficients: non-positive fluid density\n");
            }
            lnr[q] = std::log(r);
        }
        fluid_elem_gradient_(lnr, jacomat, ielem, glnr);
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = mesh_conn(ielem, q);
            const Real kinv = Real(1) / kappa_ac(fs,q);
            const Real r = rho_ac(fs,q);
            for(int i = 0; i < NDIM; ++i) {
                kg(fs,i,q) = kinv * g_node(inode,i);
                A(fs,i,q)  = glnr[i][q] - r * kg(fs,i,q);
            }
        }
    }
}

void add_fluid_scalar_gravity_force(
    View<const Real,1> chi, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,3> kg, View<const int,2> conn_ac,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<Real,1> force, int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_fluid_scalar_gravity_force_gpu(chi, w, rho, kg, conn_ac, jacodet, jacomat,
                                           force, ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();

    alignas(32) Real f[NGLLEM];
    alignas(32) Real gchi[NDIM][NGLLEM];
    alignas(32) Real flux[NDIM][NGLLEM];
    alignas(32) Real src[NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int fs = ispec_start; fs < ispec_start + nspec_used; ++fs) {
        const int ielem = offset + fs;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ielem, 0, 0, 0));

        for(int q = 0; q < NGLLEM; ++q) f[q] = chi(conn_ac(fs, q));
        fluid_elem_gradient_(f, jacomat, ielem, gchi);

        for(int q = 0; q < NGLLEM; ++q) {
            const Real r = rho(ielem, q);
            const Real rinv = (r > 0) ? Real(1) / r : Real(0);
            const Real J = wgll3D[q] * jacodet(ielem, q);
            const Real u0 = w(fs,0,q), u1 = w(fs,1,q), u2 = w(fs,2,q);
            for(int a = 0; a < NDIM; ++a) {
                flux[a][q] = J * rinv * (u0 * jm(a, 0, q) + u1 * jm(a, 1, q) + u2 * jm(a, 2, q));
            }
            src[q] = J * (kg(fs,0,q) * (gchi[0][q] + u0)
                        + kg(fs,1,q) * (gchi[1][q] + u1)
                        + kg(fs,2,q) * (gchi[2][q] + u2));
        }

        detail::compute_dchidxi_single(flux[0], hpT, 0, tempx);
        detail::compute_dchidxi_single(flux[1], hpT, 1, tempy);
        detail::compute_dchidxi_single(flux[2], hpT, 2, tempz);

        for(int q = 0; q < NGLLEM; ++q) {
            force(conn_ac(fs, q)) += src[q] - (tempx[q] + tempy[q] + tempz[q]);
        }
    }
}

void gasi_aux_acceleration(
    View<const Real,1> dchi, View<const Real,1> ddchi, Real half_dt,
    View<const Real,3> w_dot, View<const Real,3> fluid_q,
    View<const Real,3> kg, View<const Real,3> A,
    View<const Real,2> rho, View<const Real,2> g, View<const Real,3> grad_phi,
    View<const int,2> conn_ac, View<const int,2> mesh_conn, View<const Real,4> jacomat,
    const Real omega[3], Real dt, View<Real,3> w_ddot,
    int fluid_offset, int nspec_ac, bool gpu_mode)
{
    if(nspec_ac <= 0) return;
    if(gpu_mode) {
        gasi_aux_acceleration_gpu(dchi, ddchi, half_dt, w_dot, fluid_q, kg, A, rho, g,
                                  grad_phi, conn_ac, mesh_conn, jacomat,
                                  omega[0], omega[1], omega[2], dt, w_ddot,
                                  fluid_offset, nspec_ac);
        return;
    }

    using namespace constants;
    const Real ox = omega[0], oy = omega[1], oz = omega[2];
    const Real denom = Real(1) + dt*dt*(ox*ox + oy*oy + oz*oz);

    alignas(32) Real f[NGLLEM];
    alignas(32) Real gdc[NDIM][NGLLEM];

    for(int fs = 0; fs < nspec_ac; ++fs) {
        const int ielem = fluid_offset + fs;

        // chi_dot_{n+1} = predictor + dt/2 chi_ddot_{n+1}, then its gradient
        for(int q = 0; q < NGLLEM; ++q) {
            const int adof = conn_ac(fs, q);
            f[q] = dchi(adof) + half_dt * ddchi(adof);
        }
        fluid_elem_gradient_(f, jacomat, ielem, gdc);

        for(int q = 0; q < NGLLEM; ++q) {
            const int adof  = conn_ac(fs, q);
            const int inode = mesh_conn(ielem, q);
            const Real r  = rho(ielem, q);
            const Real cdd = ddchi(adof);
            const Real gv[NDIM] = {g(inode,0), g(inode,1), g(inode,2)};

            const Real vx = gdc[0][q] + w_dot(fs,0,q);
            const Real vy = gdc[1][q] + w_dot(fs,1,q);
            const Real vz = gdc[2][q] + w_dot(fs,2,q);
            const Real cor[NDIM] = {oy*vz - oz*vy, oz*vx - ox*vz, ox*vy - oy*vx};

            const Real Aq = A(fs,0,q) * fluid_q(fs,0,q)
                          + A(fs,1,q) * fluid_q(fs,1,q)
                          + A(fs,2,q) * fluid_q(fs,2,q);

            Real rr[NDIM];
            for(int i = 0; i < NDIM; ++i) {
                rr[i] = Real(-2) * cor[i] - r * kg(fs,i,q) * cdd - gv[i] * Aq
                      - r * grad_phi(ielem,i,q);
            }

            // (I + dt [Omega]x)^-1 rr, Eq. (171) with the mass cancelled
            const Real cx = oy*rr[2] - oz*rr[1];
            const Real cy = oz*rr[0] - ox*rr[2];
            const Real cz = ox*rr[1] - oy*rr[0];
            const Real Od = ox*rr[0] + oy*rr[1] + oz*rr[2];
            w_ddot(fs,0,q) = (rr[0] - dt*cx + dt*dt*Od*ox) / denom;
            w_ddot(fs,1,q) = (rr[1] - dt*cy + dt*dt*Od*oy) / denom;
            w_ddot(fs,2,q) = (rr[2] - dt*cz + dt*dt*Od*oz) / denom;
        }
    }
}

void add_interface_gravity_force_ac2el(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces, bool gpu_mode)
{
    if(nfaces <= 0) return;
    if(gpu_mode) {
        add_interface_gravity_force_ac2el_gpu(faces, gll_nodes, norm, jacoSFw, ibool,
                                              ig2local_el, displ_el, rho, g,
                                              force_el, nfaces);
        return;
    }

    using namespace constants;
    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem = faces(iface);
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int igll3 = gll_nodes(iface, igll2);
            const Real jacow = jacoSFw(iface, igll2);
            const int ig = ibool(ielem, igll3);
            const int inode_el = ig2local_el(ig);

            const Real ns = norm(iface,igll2,0) * displ_el(inode_el,0)
                          + norm(iface,igll2,1) * displ_el(inode_el,1)
                          + norm(iface,igll2,2) * displ_el(inode_el,2);
            const Real c = jacow * rho(ielem, igll3) * ns;
            // the LHS term -rho_F s_n g enters the force accumulator as +
            force_el(inode_el,0) += c * g(ig,0);
            force_el(inode_el,1) += c * g(ig,1);
            force_el(inode_el,2) += c * g(ig,2);
        }
    }
}

void gasi_fluid_observables(
    View<const Real,3> fluid_q, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,2> g, View<const int,2> mesh_conn,
    View<Real,3> qg, View<Real,3> u_over_rho, int fluid_offset, int nspec_ac,
    bool gpu_mode)
{
    if(nspec_ac <= 0) return;
    if(gpu_mode) {
        gasi_fluid_observables_gpu(fluid_q, w, rho, g, mesh_conn, qg, u_over_rho,
                                   fluid_offset, nspec_ac);
        return;
    }

    using namespace constants;
    const bool want_u = u_over_rho.size() > 0;
    for(int fs = 0; fs < nspec_ac; ++fs) {
        const int ielem = fluid_offset + fs;
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = mesh_conn(ielem, q);
            qg(fs,0,q) = fluid_q(fs,0,q) * g(inode,0)
                       + fluid_q(fs,1,q) * g(inode,1)
                       + fluid_q(fs,2,q) * g(inode,2);
            if(want_u) {
                const Real rinv = Real(1) / rho(ielem, q);
                for(int i = 0; i < NDIM; ++i) u_over_rho(fs,i,q) = rinv * w(fs,i,q);
            }
        }
    }
}


// ===========================================================================
//  Reversed continuous adjoint, Elasto_Gravity.pdf Eqs. (172)-(174)
// ===========================================================================

namespace {

// (I + dt[O]x)^-1 v for the rotation O, Eq. (171) with the mass cancelled
inline void coriolis_inverse_(const Real O[3], Real dt, Real v[3])
{
    const Real denom = Real(1) + dt*dt*(O[0]*O[0] + O[1]*O[1] + O[2]*O[2]);
    const Real cx = O[1]*v[2] - O[2]*v[1];
    const Real cy = O[2]*v[0] - O[0]*v[2];
    const Real cz = O[0]*v[1] - O[1]*v[0];
    const Real Od = O[0]*v[0] + O[1]*v[1] + O[2]*v[2];
    const Real x = (v[0] - dt*cx + dt*dt*Od*O[0]) / denom;
    const Real y = (v[1] - dt*cy + dt*dt*Od*O[1]) / denom;
    const Real z = (v[2] - dt*cz + dt*dt*Od*O[2]) / denom;
    v[0] = x; v[1] = y; v[2] = z;
}

// force(conn(fs,.)) += sign * D^T flux, flux[c][q] a physical vector per GLL
// point: the transpose of fluid_elem_gradient_ (the same contraction the forward
// add_fluid_scalar_gravity_force uses for its rho^-1 u . grad(psi) term)
void add_gradient_transpose_(
    Real (*v)[constants::NGLLEM], View<const Real,4> jacomat, int ielem,
    Real sign, const int *nodes, View<Real,1> force)
{
    using namespace constants;
    const Real* __restrict hpT = libgll::hprimeT.data();
    auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ielem, 0, 0, 0));
    alignas(32) Real flux[NDIM][NGLLEM];
    alignas(32) Real tx[NGLLEM], ty[NGLLEM], tz[NGLLEM];
    for(int q = 0; q < NGLLEM; ++q) {
        for(int a = 0; a < NDIM; ++a) {
            flux[a][q] = v[0][q] * jm(a,0,q) + v[1][q] * jm(a,1,q) + v[2][q] * jm(a,2,q);
        }
    }
    detail::compute_dchidxi_single(flux[0], hpT, 0, tx);
    detail::compute_dchidxi_single(flux[1], hpT, 1, ty);
    detail::compute_dchidxi_single(flux[2], hpT, 2, tz);
    for(int q = 0; q < NGLLEM; ++q) force(nodes[q]) += sign * (tx[q] + ty[q] + tz[q]);
}

} // namespace

void add_prestress_force_el_adjoint(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_prestress_force_el_adjoint_gpu(displ, rho, grad_p0, g, conn, mesh_conn, jacodet,
                                           jacomat, force, ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    alignas(32) Real f[NGLLEM];
    alignas(32) Real dl[NDIM][NDIM][NGLLEM];   // dl[i][l] = d_l lam_i

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        for(int i = 0; i < NDIM; ++i) {
            for(int q = 0; q < NGLLEM; ++q) f[q] = displ(conn(ispec, q), i);
            fluid_elem_gradient_(f, jacomat, ielem, dl[i]);
        }
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            const int gnode = mesh_conn(ielem, q);
            const Real Jw = jacodet(ielem, q) * wgll3d[q];
            const Real r = rho(ielem, q);
            const Real div = dl[0][0][q] + dl[1][1][q] + dl[2][2][q];
            for(int l = 0; l < NDIM; ++l) {
                const Real gdl = g(gnode,0) * dl[0][l][q] + g(gnode,1) * dl[1][l][q]
                               + g(gnode,2) * dl[2][l][q];
                force(inode, l) -= Jw * (grad_p0(ielem, l, q) * div - r * gdl);
            }
        }
    }
}

void add_interface_gravity_force_ac2el_adjoint(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces, bool gpu_mode)
{
    if(nfaces <= 0) return;
    if(gpu_mode) {
        add_interface_gravity_force_ac2el_adjoint_gpu(faces, gll_nodes, norm, jacoSFw, ibool,
                                                      ig2local_el, displ_el, rho, g,
                                                      force_el, nfaces);
        return;
    }

    using namespace constants;
    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem = faces(iface);
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int igll3 = gll_nodes(iface, igll2);
            const int ig = ibool(ielem, igll3);
            const int inode_el = ig2local_el(ig);
            const Real gl = g(ig,0) * displ_el(inode_el,0) + g(ig,1) * displ_el(inode_el,1)
                          + g(ig,2) * displ_el(inode_el,2);
            const Real c = jacoSFw(iface, igll2) * rho(ielem, igll3) * gl;
            for(int i = 0; i < NDIM; ++i) force_el(inode_el, i) += c * norm(iface, igll2, i);
        }
    }
}

void gasi_aux_adjoint_acceleration(
    View<const Real,1> eta, View<const Real,3> mu_dot, View<const Real,3> mu,
    View<const Real,3> kg, View<const Real,3> A, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,3> grad_psi, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,4> jacomat,
    const Real omega[3], Real dt, View<Real,3> mu_ddot,
    int fluid_offset, int nspec_ac, bool gpu_mode)
{
    if(nspec_ac <= 0) return;
    if(gpu_mode) {
        gasi_aux_adjoint_acceleration_gpu(eta, mu_dot, mu, kg, A, rho, g, grad_psi, conn_ac,
                                          mesh_conn, jacomat, omega[0], omega[1], omega[2],
                                          dt, mu_ddot, fluid_offset, nspec_ac);
        return;
    }

    using namespace constants;
    // the reversed adjoint's Coriolis block is the forward one with -Omega
    const Real Oa[3] = {-omega[0], -omega[1], -omega[2]};
    alignas(32) Real f[NGLLEM];
    alignas(32) Real ge[NDIM][NGLLEM];

    for(int fs = 0; fs < nspec_ac; ++fs) {
        const int ielem = fluid_offset + fs;
        for(int q = 0; q < NGLLEM; ++q) f[q] = eta(conn_ac(fs, q));
        fluid_elem_gradient_(f, jacomat, ielem, ge);

        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = mesh_conn(ielem, q);
            const Real r = rho(ielem, q);
            const Real rinv = (r > 0) ? Real(1) / r : Real(0);
            const Real e = f[q];
            const Real gm = g(inode,0) * mu(fs,0,q) + g(inode,1) * mu(fs,1,q)
                          + g(inode,2) * mu(fs,2,q);
            const Real v[NDIM] = {mu_dot(fs,0,q), mu_dot(fs,1,q), mu_dot(fs,2,q)};
            // -2 Oa x v = +2 Omega x v, the -C_uu^T v* of Eq. (173)
            const Real cor[NDIM] = {Oa[1]*v[2] - Oa[2]*v[1], Oa[2]*v[0] - Oa[0]*v[2],
                                    Oa[0]*v[1] - Oa[1]*v[0]};
            Real rr[NDIM];
            for(int i = 0; i < NDIM; ++i) {
                rr[i] = -rinv * ge[i][q] + kg(fs,i,q) * e - A(fs,i,q) * gm
                      - grad_psi(ielem,i,q) - Real(2) * cor[i];
            }
            coriolis_inverse_(Oa, dt, rr);
            for(int i = 0; i < NDIM; ++i) mu_ddot(fs,i,q) = rr[i];
        }
    }
}

void add_fluid_scalar_gravity_force_adjoint(
    View<const Real,1> eta, View<const Real,3> mu, View<const Real,3> mu_dot,
    View<const Real,3> mu_ddot, View<const Real,2> rho, View<const Real,3> kg,
    View<const Real,3> A, View<const Real,2> g, View<const Real,3> grad_psi,
    const Real omega[3], View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,1> force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_fluid_scalar_gravity_force_adjoint_gpu(eta, mu, mu_dot, mu_ddot, rho, kg, A, g,
                                                   grad_psi, omega[0], omega[1], omega[2],
                                                   conn_ac, mesh_conn, jacodet, jacomat, force,
                                                   ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    const Real ox = omega[0], oy = omega[1], oz = omega[2];
    alignas(32) Real v[NDIM][NGLLEM];
    int nodes[NGLLEM];

    for(int fs = ispec_start; fs < ispec_start + nspec_used; ++fs) {
        const int ielem = offset + fs;
        for(int q = 0; q < NGLLEM; ++q) {
            nodes[q] = conn_ac(fs, q);
            const int inode = mesh_conn(ielem, q);
            const Real Jw = jacodet(ielem, q) * wgll3d[q];
            const Real e = eta(nodes[q]);
            const Real gm = g(inode,0) * mu(fs,0,q) + g(inode,1) * mu(fs,1,q)
                          + g(inode,2) * mu(fs,2,q);
            const Real md[NDIM] = {mu_dot(fs,0,q), mu_dot(fs,1,q), mu_dot(fs,2,q)};
            const Real cor[NDIM] = {oy*md[2] - oz*md[1], oz*md[0] - ox*md[2],
                                    ox*md[1] - oy*md[0]};
            for(int i = 0; i < NDIM; ++i) {
                v[i][q] = Jw * (kg(fs,i,q) * e - gm * A(fs,i,q) - grad_psi(ielem,i,q)
                                + Real(2) * cor[i]);
            }
            // -D_u_chi^T mu_ddot: the diagonal -(rho kg . mu_ddot, psi_chi)
            const Real kmu = kg(fs,0,q) * mu_ddot(fs,0,q) + kg(fs,1,q) * mu_ddot(fs,1,q)
                           + kg(fs,2,q) * mu_ddot(fs,2,q);
            force(nodes[q]) -= Jw * rho(ielem, q) * kmu;
        }
        add_gradient_transpose_(v, jacomat, ielem, Real(1), nodes, force);
    }
}

void gasi_adjoint_pressure_load(
    View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    const Real omega[3], Real dt, View<Real,1> force, View<Real,3> mu_ddot,
    int fluid_offset, bool gpu_mode)
{
    const int nrecvs = static_cast<int>(r.extent(0));
    if(nrecvs <= 0) return;
    if(gpu_mode) {
        gasi_adjoint_pressure_load_gpu(r, recv_elemnts, recv_terms, g, conn_ac, mesh_conn,
                                       jacodet, jacomat, omega[0], omega[1], omega[2], dt,
                                       force, mu_ddot, fluid_offset);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    const Real Oa[3] = {-omega[0], -omega[1], -omega[2]};
    alignas(32) Real v[NDIM][NGLLEM];
    int nodes[NGLLEM];

    for(int ir = 0; ir < nrecvs; ++ir) {
        const int fs = recv_elemnts(ir);
        const int ielem = fluid_offset + fs;
        for(int q = 0; q < NGLLEM; ++q) {
            nodes[q] = conn_ac(fs, q);
            const int inode = mesh_conn(ielem, q);
            const Real c = r(ir) * recv_terms(ir, q);
            for(int i = 0; i < NDIM; ++i) v[i][q] = c * g(inode, i);
        }
        if(mu_ddot.size() > 0) {
            for(int q = 0; q < NGLLEM; ++q) {
                const Real Jw = jacodet(ielem, q) * wgll3d[q];
                Real a[NDIM] = {v[0][q] / Jw, v[1][q] / Jw, v[2][q] / Jw};
                coriolis_inverse_(Oa, dt, a);
                for(int i = 0; i < NDIM; ++i) mu_ddot(fs,i,q) += a[i];
            }
        }
        if(force.size() > 0) {
            add_gradient_transpose_(v, jacomat, ielem, Real(1), nodes, force);
        }
    }
}

void gasi_kappa_kernel_ac(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<Real,2> kappa_kl, int fluid_offset, int nspec_ac, bool gpu_mode)
{
    if(nspec_ac <= 0) return;
    if(gpu_mode) {
        gasi_kappa_kernel_ac_gpu(w, ddchi, fluid_q, eta, mu, rho, kappa, g, conn_ac,
                                 mesh_conn, kappa_kl, fluid_offset, nspec_ac);
        return;
    }

    using namespace constants;
    for(int fs = 0; fs < nspec_ac; ++fs) {
        const int ielem = fluid_offset + fs;
        for(int q = 0; q < NGLLEM; ++q) {
            const int adof = conn_ac(fs, q);
            const int inode = mesh_conn(ielem, q);
            const Real gv[NDIM] = {g(inode,0), g(inode,1), g(inode,2)};
            const Real qg = fluid_q(fs,0,q) * gv[0] + fluid_q(fs,1,q) * gv[1]
                          + fluid_q(fs,2,q) * gv[2];
            const Real gm = mu(fs,0,q) * gv[0] + mu(fs,1,q) * gv[1] + mu(fs,2,q) * gv[2];
            kappa_kl(fs, q) += w / kappa(fs, q) * (ddchi(adof) - qg)
                             * (eta(adof) + rho(ielem, q) * gm);
        }
    }
}

void gasi_rho_kernel_el(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ,
    View<const Real,2> a_veloc, View<const Real,2> a_accel,
    View<const Real,3> b_grad_phi, View<const Real,3> a_grad_psi,
    View<const Real,2> rho, View<const Real,4> H, View<const Real,2> g,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,4> jacomat,
    const Real omega[3], View<Real,2> rho_kl, int solid_offset, int nspec_el, bool gpu_mode)
{
    if(nspec_el <= 0) return;
    if(gpu_mode) {
        gasi_rho_kernel_el_gpu(w, b_displ, a_displ, a_veloc, a_accel, b_grad_phi, a_grad_psi,
                               rho, H, g, conn, mesh_conn, jacomat,
                               omega[0], omega[1], omega[2], rho_kl, solid_offset, nspec_el);
        return;
    }

    using namespace constants;
    const Real ox = omega[0], oy = omega[1], oz = omega[2];
    alignas(32) Real f[NGLLEM];
    alignas(32) Real dl[NDIM][NDIM][NGLLEM];   // dl[i][j] = d_j lam_i

    for(int ispec = 0; ispec < nspec_el; ++ispec) {
        const int ielem = solid_offset + ispec;
        for(int i = 0; i < NDIM; ++i) {
            for(int q = 0; q < NGLLEM; ++q) f[q] = a_displ(conn(ispec, q), i);
            fluid_elem_gradient_(f, jacomat, ielem, dl[i]);
        }
        for(int q = 0; q < NGLLEM; ++q) {
            const int n = conn(ispec, q);
            const int gn = mesh_conn(ielem, q);
            const Real s[NDIM] = {b_displ(n,0), b_displ(n,1), b_displ(n,2)};
            const Real l[NDIM] = {a_displ(n,0), a_displ(n,1), a_displ(n,2)};
            const Real oxs[NDIM] = {oy*s[2] - oz*s[1], oz*s[0] - ox*s[2], ox*s[1] - oy*s[0]};
            Real sum = 0;
            for(int i = 0; i < NDIM; ++i) {
                Real sH = 0, sgd = 0;
                for(int j = 0; j < NDIM; ++j) {
                    sH += s[j] * H(ielem, j, i, q);
                    sgd += s[j] * dl[i][j][q];
                }
                sum += s[i] * a_accel(n,i) + Real(2) * oxs[i] * a_veloc(n,i)
                     - sH * l[i] + b_grad_phi(ielem,i,q) * l[i]
                     - g(gn,i) * sgd + s[i] * a_grad_psi(ielem,i,q);
            }
            rho_kl(ispec, q) -= w * rho(ielem, q) * sum;
        }
    }
}

void gasi_rho_kernel_ac(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,3> b_grad_phi, View<const Real,2> rho,
    View<const Real,2> kappa, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<Real,2> rho_kl, int fluid_offset, int nspec_ac, bool gpu_mode)
{
    if(nspec_ac <= 0) return;
    if(gpu_mode) {
        gasi_rho_kernel_ac_gpu(w, ddchi, fluid_q, eta, mu, b_grad_phi, rho, kappa, g,
                               conn_ac, mesh_conn, jacodet, jacomat, rho_kl,
                               fluid_offset, nspec_ac);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    alignas(32) Real f[NGLLEM];
    alignas(32) Real ge[NDIM][NGLLEM];
    alignas(32) Real v[NDIM][NGLLEM];
    alignas(32) Real dt_v[NGLLEM];
    int ident[NGLLEM];
    for(int q = 0; q < NGLLEM; ++q) ident[q] = q;

    for(int fs = 0; fs < nspec_ac; ++fs) {
        const int ielem = fluid_offset + fs;
        for(int q = 0; q < NGLLEM; ++q) f[q] = eta(conn_ac(fs, q));
        fluid_elem_gradient_(f, jacomat, ielem, ge);

        for(int q = 0; q < NGLLEM; ++q) {
            const int gn = mesh_conn(ielem, q);
            const Real r = rho(ielem, q);
            const Real Jw = jacodet(ielem, q) * wgll3d[q];
            const Real gv[NDIM] = {g(gn,0), g(gn,1), g(gn,2)};
            const Real qv[NDIM] = {fluid_q(fs,0,q), fluid_q(fs,1,q), fluid_q(fs,2,q)};
            const Real gm = gv[0]*mu(fs,0,q) + gv[1]*mu(fs,1,q) + gv[2]*mu(fs,2,q);
            const Real gq = gv[0]*qv[0] + gv[1]*qv[1] + gv[2]*qv[2];
            const Real qge = qv[0]*ge[0][q] + qv[1]*ge[1][q] + qv[2]*ge[2][q];
            const Real pm = b_grad_phi(ielem,0,q)*mu(fs,0,q) + b_grad_phi(ielem,1,q)*mu(fs,1,q)
                          + b_grad_phi(ielem,2,q)*mu(fs,2,q);
            const Real b = r / kappa(fs, q);
            rho_kl(fs, q) += w * (qge / r - b * gm * (ddchi(conn_ac(fs, q)) - gq) - r * pm);
            for(int i = 0; i < NDIM; ++i) v[i][q] = Jw * gm * qv[i];
            dt_v[q] = 0;
        }
        add_gradient_transpose_(v, jacomat, ielem, Real(1), ident, View<Real,1>(dt_v, NGLLEM));
        for(int q = 0; q < NGLLEM; ++q) {
            const Real Jw = jacodet(ielem, q) * wgll3d[q];
            rho_kl(fs, q) -= w * dt_v[q] / Jw;
        }
    }
}

void gasi_rho_kernel_interface(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,2> jacodet, View<Real,2> rho_kl,
    int fluid_offset, int nfaces, bool gpu_mode)
{
    if(nfaces <= 0) return;
    if(gpu_mode) {
        gasi_rho_kernel_interface_gpu(w, faces, gll_nodes, norm, jacoSFw, ibool, ig2local_el,
                                      b_displ_el, a_displ_el, rho, g, jacodet, rho_kl,
                                      fluid_offset, nfaces);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem = faces(iface);
        const int fs = ielem - fluid_offset;
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int igll3 = gll_nodes(iface, igll2);
            const int ig = ibool(ielem, igll3);
            const int n = ig2local_el(ig);
            Real ns = 0, gl = 0;
            for(int i = 0; i < NDIM; ++i) {
                ns += norm(iface, igll2, i) * b_displ_el(n, i);
                gl += g(ig, i) * a_displ_el(n, i);
            }
            const Real Jw = jacodet(ielem, igll3) * wgll3d[igll3];
            rho_kl(fs, igll3) += w * rho(ielem, igll3) * ns * gl * jacoSFw(iface, igll2) / Jw;
        }
    }
}

// ---------------------------------------------------------------------------
//  Total density derivative (stage 4)
// ---------------------------------------------------------------------------

void gasi_reference_sensitivity_el(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ, View<const Real,2> rho,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> lam_g, View<Real,4> lam_H, View<Real,3> lam_P,
    int solid_offset, int nspec_el, bool gpu_mode)
{
    if(nspec_el <= 0) return;
    if(gpu_mode) {
        gasi_reference_sensitivity_el_gpu(w, b_displ, a_displ, rho, conn, mesh_conn, jacodet,
                                          jacomat, lam_g, lam_H, lam_P, solid_offset, nspec_el);
        return;
    }
    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    alignas(32) Real f[NGLLEM];
    alignas(32) Real dl[NDIM][NDIM][NGLLEM];   // dl[i][j] = d_j lam_i
    for(int ispec = 0; ispec < nspec_el; ++ispec) {
        const int ielem = solid_offset + ispec;
        for(int i = 0; i < NDIM; ++i) {
            for(int q = 0; q < NGLLEM; ++q) f[q] = a_displ(conn(ispec, q), i);
            fluid_elem_gradient_(f, jacomat, ielem, dl[i]);
        }
        for(int q = 0; q < NGLLEM; ++q) {
            const int n = conn(ispec, q), gn = mesh_conn(ielem, q);
            const Real Jw = jacodet(ielem, q) * wgll3d[q];
            const Real r = rho(ielem, q);
            const Real s[NDIM] = {b_displ(n,0), b_displ(n,1), b_displ(n,2)};
            const Real l[NDIM] = {a_displ(n,0), a_displ(n,1), a_displ(n,2)};
            const Real div = dl[0][0][q] + dl[1][1][q] + dl[2][2][q];
            for(int i = 0; i < NDIM; ++i) {
                // force -= Jw[(s.P) div - rho s_j g_i d_j lam_i]
                Real sd = 0;
                for(int j = 0; j < NDIM; ++j) sd += s[j] * dl[i][j][q];
                lam_g(gn, i) += w * Jw * r * sd;
                lam_P(ispec, i, q) -= w * Jw * s[i] * div;
                // force += Jw rho s_j H(e,j,i) lam_i
                for(int j = 0; j < NDIM; ++j) lam_H(ispec, j, i, q) += w * Jw * r * s[j] * l[i];
            }
        }
    }
}

void gasi_reference_sensitivity_ac(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,3> A, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<Real,2> lam_g,
    int fluid_offset, int nspec_ac, bool gpu_mode)
{
    if(nspec_ac <= 0) return;
    if(gpu_mode) {
        gasi_reference_sensitivity_ac_gpu(w, ddchi, fluid_q, eta, mu, rho, kappa, A, g, conn_ac,
                                          mesh_conn, jacodet, lam_g, fluid_offset, nspec_ac);
        return;
    }
    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    for(int fs = 0; fs < nspec_ac; ++fs) {
        const int ielem = fluid_offset + fs;
        for(int q = 0; q < NGLLEM; ++q) {
            const int adof = conn_ac(fs, q), gn = mesh_conn(ielem, q);
            const Real Jw = jacodet(ielem, q) * wgll3d[q];
            const Real c = Real(1) / kappa(fs, q);
            const Real b = rho(ielem, q) * c;
            const Real gv[NDIM] = {g(gn,0), g(gn,1), g(gn,2)};
            const Real qv[NDIM] = {fluid_q(fs,0,q), fluid_q(fs,1,q), fluid_q(fs,2,q)};
            const Real mv[NDIM] = {mu(fs,0,q), mu(fs,1,q), mu(fs,2,q)};
            const Real gm = gv[0]*mv[0] + gv[1]*mv[1] + gv[2]*mv[2];
            const Real Aq = A(fs,0,q)*qv[0] + A(fs,1,q)*qv[1] + A(fs,2,q)*qv[2];
            const Real e = eta(adof);
            for(int i = 0; i < NDIM; ++i) {
                // scalar force += Jw c (q.g) eta; aux force -= Jw [b chi.. g + g (A.q)].mu,
                // A = grad ln rho - b g
                lam_g(gn, i) += w * Jw * (c * e * qv[i]
                              - (b * ddchi(adof) * mv[i] + Aq * mv[i] - b * gm * qv[i]));
            }
        }
    }
}

void gasi_reference_sensitivity_interface(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<Real,2> lam_g, int nfaces, bool gpu_mode)
{
    if(nfaces <= 0) return;
    if(gpu_mode) {
        gasi_reference_sensitivity_interface_gpu(w, faces, gll_nodes, norm, jacoSFw, ibool,
                                                 ig2local_el, b_displ_el, a_displ_el, rho,
                                                 lam_g, nfaces);
        return;
    }
    using namespace constants;
    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem = faces(iface);
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int igll3 = gll_nodes(iface, igll2);
            const int ig = ibool(ielem, igll3);
            const int n = ig2local_el(ig);
            Real ns = 0;
            for(int i = 0; i < NDIM; ++i) ns += norm(iface, igll2, i) * b_displ_el(n, i);
            const Real c = w * jacoSFw(iface, igll2) * rho(ielem, igll3) * ns;
            for(int i = 0; i < NDIM; ++i) lam_g(ig, i) += c * a_displ_el(n, i);
        }
    }
}

void gasi_reference_sensitivity_receivers(
    Real w, View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,3> fluid_q, View<const int,2> mesh_conn, View<Real,2> lam_g, int fluid_offset,
    bool gpu_mode)
{
    if(r.extent(0) == 0) return;
    if(gpu_mode) {
        gasi_reference_sensitivity_receivers_gpu(w, r, recv_elemnts, recv_terms, fluid_q,
                                                 mesh_conn, lam_g, fluid_offset);
        return;
    }
    using namespace constants;
    for(int ir = 0; ir < (int)r.extent(0); ++ir) {
        const int fs = recv_elemnts(ir);
        for(int q = 0; q < NGLLEM; ++q) {
            const int gn = mesh_conn(fluid_offset + fs, q);
            const Real c = w * r(ir) * recv_terms(ir, q);
            for(int i = 0; i < NDIM; ++i) lam_g(gn, i) += c * fluid_q(fs, i, q);
        }
    }
}

void gasi_reference_gradients_transpose(
    View<const Real,4> lam_H, View<const Real,3> lam_P, View<const int,2> mesh_conn,
    View<const Real,4> jacomat, View<Real,2> lam_g, View<Real,1> lam_p0,
    int solid_offset, int nspec_el)
{
    using namespace constants;
    alignas(32) Real v[NDIM][NGLLEM];
    alignas(32) Real t[NGLLEM];
    int ident[NGLLEM];
    for(int q = 0; q < NGLLEM; ++q) ident[q] = q;
    for(int ispec = 0; ispec < nspec_el; ++ispec) {
        const int ielem = solid_offset + ispec;
        // H(e,a,b) = d_b g_a: component a of g gets D^T of lam_H(e,a,:)
        for(int a = 0; a < NDIM; ++a) {
            for(int q = 0; q < NGLLEM; ++q) {
                for(int b = 0; b < NDIM; ++b) v[b][q] = lam_H(ispec, a, b, q);
                t[q] = 0;
            }
            add_gradient_transpose_(v, jacomat, ielem, Real(1), ident, View<Real,1>(t, NGLLEM));
            for(int q = 0; q < NGLLEM; ++q) lam_g(mesh_conn(ielem, q), a) += t[q];
        }
        for(int q = 0; q < NGLLEM; ++q) {
            for(int b = 0; b < NDIM; ++b) v[b][q] = lam_P(ispec, b, q);
            t[q] = 0;
        }
        add_gradient_transpose_(v, jacomat, ielem, Real(1), ident, View<Real,1>(t, NGLLEM));
        for(int q = 0; q < NGLLEM; ++q) lam_p0(mesh_conn(ielem, q)) += t[q];
    }
}

void project_reference_gravity_adjoint(
    View<const Real,2> v, View<const int,2> conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<const uint8_t,1> is_inf_elem, View<Real,1> lam_phi,
    int ispec_start, int nspec_used)
{
    using namespace constants;
    const Real* __restrict hpT     = libgll::hprimeT.data();
    const Real* __restrict hpT_grl = libgrl::hprimeT.data();
    const Real* __restrict wgll3D  = libgll::wgll_elem.data();
    const Real* __restrict wgrl3D  = libgrl::wgrl_elem.data();
    alignas(32) Real flux[NDIM][NGLLEM];
    alignas(32) Real tx[NGLLEM], ty[NGLLEM], tz[NGLLEM];
    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const bool inf = is_inf_elem(ispec) != 0;
        const Real* __restrict hpT_z = inf ? hpT_grl : hpT;
        const Real* __restrict w3d = inf ? wgrl3D : wgll3D;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ispec, 0, 0, 0));
        for(int q = 0; q < NGLLEM; ++q) {
            const int n = conn(ispec, q);
            const Real J = w3d[q] * jacodet(ispec, q);
            for(int a = 0; a < NDIM; ++a) {
                flux[a][q] = J * (v(n,0) * jm(a,0,q) + v(n,1) * jm(a,1,q) + v(n,2) * jm(a,2,q));
            }
        }
        detail::compute_dchidxi_single(flux[0], hpT, 0, tx);
        detail::compute_dchidxi_single(flux[1], hpT, 1, ty);
        detail::compute_dchidxi_single(flux[2], hpT_z, 2, tz);
        for(int q = 0; q < NGLLEM; ++q) lam_phi(conn(ispec, q)) -= tx[q] + ty[q] + tz[q];
    }
}

} // namespace kernels
} // namespace WaveSem3D