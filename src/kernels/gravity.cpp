#include "kernels/gravity.hpp"
#include "constants.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/mpi/mpi.hpp"
#include "kernels/mxm.hpp"

#include <vector>

namespace WaveSem3D {
namespace kernels {

// The gravity kernels are host-only while the physics is brought up. Running
// them under gpu_mode would silently do nothing (the field lives on the device),
// so refuse instead.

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
    int ispec_start, int nspec_used) WSEM_GRAV_GPU_DECL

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
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,2> g,
    View<const Real,4> H, View<const Real,3> grad_phi, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void add_prestress_force_el_gpu(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void add_aux_fluid_gravity_force_gpu(
    View<const Real,3> grad_chi, View<const Real,2> w, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,4> H, View<const Real,3> grad_phi,
    View<const int,2> ac_conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void add_fluid_chi_u_force_gpu(
    View<const Real,2> w, View<const Real,2> rho, View<const int,2> conn_ac,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,1> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void add_interface_gravity_force_ac2el_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,3> q_elem, View<const Real,2> g, View<Real,2> force_el,
    int fluid_offset, int nfaces) WSEM_GRAV_GPU_DECL

void apply_coriolis_block_inverse_gpu(
    View<Real,2> a, Real ox, Real oy, Real oz, Real dt, Real denom) WSEM_GRAV_GPU_DECL

void gasi_solid_source_gpu(
    View<const Real,2> rho, View<const Real,2> displ, View<const int,2> conn_el,
    View<Real,3> v, int solid_offset, int nspec_el) WSEM_GRAV_GPU_DECL

void gasi_fluid_source_gpu(
    View<const Real,2> rho, View<const Real,3> ac_displ, View<const int,2> conn_ac,
    View<const Real,2> w, View<Real,3> grad_chi, View<Real,3> v,
    int fluid_offset, int nspec_ac) WSEM_GRAV_GPU_DECL

void gasi_add_w_to_grad_chi_gpu(
    View<const Real,2> w, View<const int,2> conn_ac, View<Real,3> grad_chi,
    int nspec_ac) WSEM_GRAV_GPU_DECL

void add_gravity_force_fluid_u_gpu(
    View<const Real,3> displ, View<const Real,2> rho, View<const Real,2> g,
    View<const Real,4> H, View<const Real,3> grad_phi, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void add_coriolis_force_el_gpu(
    View<const Real,2> v, View<const Real,2> weight,
    Real ox, Real oy, Real oz, View<const int,2> conn,
    View<const Real,2> jacodet, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void add_aux_coriolis_force_gpu(
    View<const Real,1> dchi, View<const Real,2> w_dot,
    Real ox, Real oy, Real oz, View<const int,2> ac_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,2> force,
    int ispec_start, int nspec_used, int offset) WSEM_GRAV_GPU_DECL

void add_interface_gravity_force_ac2ac_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes,
    View<const Real,3> norm, View<const Real,2> jacoSFw,
    View<const int,2> ac_conn, View<const Real,3> q_elem,
    View<const Real,2> w, View<const Real,2> g, View<const int,2> ibool,
    View<Real,2> force_ac, int fluid_offset, int nfaces) WSEM_GRAV_GPU_DECL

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
void assemble_poisson_grad_source(
    View<const Real,3> v,
    Real four_pi_G,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,1>       y,
    int ispec_start, int nspec_used, bool gpu_mode)
{
    if(gpu_mode) {
        assemble_poisson_grad_source_gpu(v, four_pi_G, conn, jacodet, jacomat,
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
            Real v0[NDIM] = { v(ispec,0,q), v(ispec,1,q), v(ispec,2,q) };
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

/**
 * @brief y += sum_e int v . grad(psi) dV, the pressure LS source of Eq. (74).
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
 * @brief v = rho0 s on the solid batch (Eq. 97/104 load, solid half).
 */
void gasi_solid_source(
    View<const Real,2> rho, View<const Real,2> displ, View<const int,2> conn_el,
    View<Real,3> v, int solid_offset, int nspec_el, bool gpu_mode)
{
    if(nspec_el <= 0) return;
    if(gpu_mode) {
        gasi_solid_source_gpu(rho, displ, conn_el, v, solid_offset, nspec_el);
        return;
    }
    using namespace constants;
    for(int es = 0; es < nspec_el; ++es) {
        const int ie = solid_offset + es;
        for(int q = 0; q < NGLLEM; ++q) {
            const int d = conn_el(es,q);
            for(int i = 0; i < NDIM; ++i) v(ie,i,q) = rho(ie,q) * displ(d,i);
        }
    }
}

/**
 * @brief v = grad(chi) + w on the fluid batch, keeping grad(chi) = rho0 u.
 */
void gasi_fluid_source(
    View<const Real,2> rho, View<const Real,3> ac_displ, View<const int,2> conn_ac,
    View<const Real,2> w, View<Real,3> grad_chi, View<Real,3> v,
    int fluid_offset, int nspec_ac, bool gpu_mode)
{
    if(nspec_ac <= 0) return;
    if(gpu_mode) {
        gasi_fluid_source_gpu(rho, ac_displ, conn_ac, w, grad_chi, v,
                              fluid_offset, nspec_ac);
        return;
    }
    using namespace constants;
    for(int fs = 0; fs < nspec_ac; ++fs) {
        const int ie = fluid_offset + fs;
        for(int q = 0; q < NGLLEM; ++q) {
            const Real r = rho(ie,q);
            const int adof = conn_ac(fs,q);
            for(int i = 0; i < NDIM; ++i) {
                const Real gc = r * ac_displ(fs,i,q);
                grad_chi(fs,i,q) = gc;
                v(ie,i,q) = gc + w(adof,i);
            }
        }
    }
}

/**
 * @brief grad_chi += w, so the stored gradient becomes q = grad(chi) + w.
 */
void gasi_add_w_to_grad_chi(
    View<const Real,2> w, View<const int,2> conn_ac, View<Real,3> grad_chi,
    int nspec_ac, bool gpu_mode)
{
    if(nspec_ac <= 0) return;
    if(gpu_mode) {
        gasi_add_w_to_grad_chi_gpu(w, conn_ac, grad_chi, nspec_ac);
        return;
    }
    using namespace constants;
    for(int fs = 0; fs < nspec_ac; ++fs) {
        for(int q = 0; q < NGLLEM; ++q) {
            const int adof = conn_ac(fs,q);
            for(int i = 0; i < NDIM; ++i) grad_chi(fs,i,q) += w(adof,i);
        }
    }
}

/**
 * @brief Solid gravity force, Eq. (115).
 *
 * The Gamma divergence is assembled exactly like the elastic stress divergence
 * (compute_internal_force_el), with the Voigt slots filled from Gamma^T so the
 * contraction of the symmetric-stress path reproduces sum_ij Gamma_ji d_j psi_i:
 *
 *   sigma[0]=Gamma_xx, sigma[1]=Gamma_yy, sigma[2]=Gamma_zz,
 *   sigma[3]=Gamma_zy, sigma[4]=Gamma_zx, sigma[5]=Gamma_yx.
 *
 * The scatter keeps that routine's minus sign, i.e. it contributes
 * -int Gamma_ji d_j psi_i, which is the term on the right of M s.. .
 *
 * This core works on one element and takes g already evaluated at the GLL
 * points, so both the nodal (gathered through conn) and the element-wise g
 * entry points share it.
 */
/**
 * @brief Divergence of a gravity prestress tensor Gamma, into `force`.
 *
 *   Gamma_ji = diag delta_ji - rho s_j g_i      (Voigt [xx yy zz zy zx yx])
 *
 * which is the common structure of the solid gravity prestress GammaS
 * (diag = rho s.g, Eq. 78) and the reference-pressure prestress Gamma_p,S
 * (diag = s.grad(p0), Eq. 77). The weak term -int Gamma_ji d_j psi_i dV reuses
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

static void gravity_force_el_core_(
    View<const Real,2> displ,
    View<const Real,2> rho,
    const Real* gxq, const Real* gyq, const Real* gzq,
    View<const Real,4> H,
    View<const Real,3> grad_phi,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,2>       force,
    int ispec, int ielem)
{
    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();

    // GammaS diagonal driver: rho * (s.g)
    alignas(32) Real diag[NGLLEM];
    for(int q = 0; q < NGLLEM; ++q) {
        const int inode = conn(ispec, q);
        diag[q] = rho(ielem,q) * (displ(inode,0)*gxq[q]
                                + displ(inode,1)*gyq[q]
                                + displ(inode,2)*gzq[q]);
    }
    gravity_divergence_core_(displ, rho, diag, gxq, gyq, gzq,
                             conn, jacodet, jacomat, force, ispec, ielem);

    // diagonal rho s.H and -rho grad(phi) loads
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

/**
 * @brief Solid gravity force with a NODAL gravity field (ndof,NDIM).
 *
 * g is continuous at shared nodes, so it is gathered through conn at each GLL
 * point before the element assembly. This is the entry point the coupled
 * solver uses; H and grad(phi) stay element-wise.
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
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_gravity_force_el_gpu(displ, rho, g, H, grad_phi, conn, jacodet,
                                 jacomat, force, ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        alignas(32) Real gx[NGLLEM], gy[NGLLEM], gz[NGLLEM];
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            gx[q] = g(inode, 0);
            gy[q] = g(inode, 1);
            gz[q] = g(inode, 2);
        }
        gravity_force_el_core_(displ, rho, gx, gy, gz, H, grad_phi,
                               conn, jacodet, jacomat, force, ispec, ielem);
    }
}

/**
 * @brief Reference-pressure prestress force, Elasto_Gravity.pdf Eq. (77)/(78):
 *
 *   d_j Gamma_p,S_ji = d_i(s . grad p0S) - d_j(rhoS s_j g_i),
 *   Gamma_p,S_ji     = (s . grad p0S) delta_ji - rhoS s_j g_i.
 *
 * Same divergence structure as GammaS with the diagonal driver rho(s.g)
 * replaced by s.grad(p0S); no rho s.H / -rho grad(phi) loads here. `p0S` is
 * nodal and enters only through its element-wise gradient `grad_p0`.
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
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_prestress_force_el_gpu(displ, rho, grad_p0, g, conn, jacodet,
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
            gx[q] = g(inode, 0);
            gy[q] = g(inode, 1);
            gz[q] = g(inode, 2);
            diag[q] = displ(inode,0)*grad_p0(ielem,0,q)
                    + displ(inode,1)*grad_p0(ielem,1,q)
                    + displ(inode,2)*grad_p0(ielem,2,q);
        }
        gravity_divergence_core_(displ, rho, diag, gx, gy, gz,
                                 conn, jacodet, jacomat, force, ispec, ielem);
    }
}

/**
 * @brief Fluid gravity force, Eq. (117), on the element-wise acoustic
 *        displacement s = rho^-1 (grad(chi) + u).
 *
 * q = rho*s is formed at each GLL point from the element-wise displacement, so
 * no conn gather is needed for the field (conn is used only to scatter the
 * force). The rest of the assembly is the solid one: GammaF divergence, the
 * rho s.H load and the -rho grad(phi) body force. Element-local stack buffers,
 * no allocation.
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
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_gravity_force_fluid_u_gpu(displ, rho, g, H, grad_phi, conn, jacodet,
                                      jacomat, force, ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;
    const Real* __restrict hpT    = libgll::hprimeT.data();
    const Real* __restrict wgll3d = libgll::wgll_elem.data();

    alignas(32) Real qx[NGLLEM], qy[NGLLEM], qz[NGLLEM];
    // Gam[i][j] = GammaF_ji. GammaF_ji = (q.g) delta_ji - q_j g_i is NOT
    // symmetric, so it cannot go through the Voigt-6 path the elastic kernel
    // uses for its symmetrised stress: all nine components are carried.
    alignas(32) Real Gam[NDIM][NDIM][NGLLEM];
    alignas(32) Real sh_force[NDIM][NGLLEM];
    alignas(32) Real sh_u[NDIM][NGLLEM];
    alignas(32) Real temp[NDIM][NGLLEM];
    alignas(32) Real wtmp[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;

        // q = rho*s, element-wise, and GammaF = (q.g)I - q(x)g in the Voigt
        // slots of GammaF^T (same convention as add_gravity_force_el).
        for(int q = 0; q < NGLLEM; ++q) {
            const Real r = rho(ielem, q);
            qx[q] = r * displ(ielem, 0, q);
            qy[q] = r * displ(ielem, 1, q);
            qz[q] = r * displ(ielem, 2, q);

            // nodal g, gathered through conn at this GLL point
            const int inode = conn(ispec, q);
            const Real g0 = g(inode, 0), g1 = g(inode, 1), g2 = g(inode, 2);
            const Real qg = qx[q]*g0 + qy[q]*g1 + qz[q]*g2;

            const Real gv[NDIM] = {g0, g1, g2};
            const Real qv[NDIM] = {qx[q], qy[q], qz[q]};
            for(int i = 0; i < NDIM; ++i)
                for(int j = 0; j < NDIM; ++j)
                    Gam[i][j][q] = (i == j ? qg : Real(0)) - qv[j]*gv[i];

            sh_force[0][q] = 0; sh_force[1][q] = 0; sh_force[2][q] = 0;
        }

        const Real* __restrict Jd = &jacodet(ielem, 0);
        const Real* __restrict J  = &jacomat(ielem, 0, 0, 0);
        for(int q = 0; q < NGLLEM; ++q) wtmp[q] = Jd[q] * wgll3d[q];

        for(int ic = 0; ic < NDIM; ++ic) {
            const Real* __restrict jx = J + (ic*NDIM+0)*NGLLEM;
            const Real* __restrict jy = J + (ic*NDIM+1)*NGLLEM;
            const Real* __restrict jz = J + (ic*NDIM+2)*NGLLEM;

            // sh_u[i] = sum_j GammaF_ji * dxi_ic/dx_j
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

        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            const Real Jw = Jd[q] * wgll3d[q];
            const Real r = rho(ielem, q);

            force(inode,0) -= sh_force[0][q];
            force(inode,1) -= sh_force[1][q];
            force(inode,2) -= sh_force[2][q];

            for(int i = 0; i < NDIM; ++i) {
                const Real qH = qx[q]*H(ielem, 0, i, q)
                              + qy[q]*H(ielem, 1, i, q)
                              + qz[q]*H(ielem, 2, i, q);
                force(inode,i) += Jw * (qH - r * grad_phi(ielem, i, q));
            }
        }
    }
}

/**
 * @brief Auxiliary fluid-vector gravity force, Elasto_Gravity.pdf Eq. (96).
 *
 * Weak right-hand side for the auxiliary field w (the paper's u):
 *
 *   f_w = - int GammaF_ji d_j psi - int n_j GammaF_ji psi
 *         + int (q . H) psi - int rho d_i phi psi,
 *
 * with q = grad(chi) + w and GammaF_ji = (q.g) delta_ji - q_j g_i. `grad_chi`
 * is the element-wise acoustic gradient (= rho * AcousticSolver::displ); `w` is
 * NODAL on the acoustic dofs and gathered through `ac_conn`. The reference
 * gravity g is NODAL on the mesh nodes and gathered through `mesh_conn` at the
 * fluid element `ielem = ispec + offset`. The boundary flux over Sigma_FS is
 * added separately by the interface kernel. The force is scattered into the
 * acoustic dofs for the mass-lumped update.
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
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_aux_fluid_gravity_force_gpu(grad_chi, w, rho, g, H, grad_phi, ac_conn,
                                        mesh_conn, jacodet, jacomat, force,
                                        ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;
    const Real* __restrict hpT    = libgll::hprimeT.data();
    const Real* __restrict wgll3d = libgll::wgll_elem.data();

    alignas(32) Real qx[NGLLEM], qy[NGLLEM], qz[NGLLEM];
    // Gam[i][j] = GammaF_ji. GammaF_ji = (q.g) delta_ji - q_j g_i is NOT
    // symmetric, so it cannot go through the Voigt-6 path the elastic kernel
    // uses for its symmetrised stress: all nine components are carried.
    alignas(32) Real Gam[NDIM][NDIM][NGLLEM];
    alignas(32) Real sh_force[NDIM][NGLLEM];
    alignas(32) Real sh_u[NDIM][NGLLEM];
    alignas(32) Real temp[NDIM][NGLLEM];
    alignas(32) Real wtmp[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;

        for(int q = 0; q < NGLLEM; ++q) {
            const int adof = ac_conn(ispec, q);
            // ispec, not ielem: grad_chi is sized (nspec_ac,...) and
            // gasi_fluid_source writes it under the ACOUSTIC element index.
            // Indexing it by the mesh element runs off the end as soon as the
            // fluid batch does not start at 0 -- latent only because FLUID is
            // material type 0 today, so offset happens to be 0.
            qx[q] = grad_chi(ispec, 0, q) + w(adof, 0);
            qy[q] = grad_chi(ispec, 1, q) + w(adof, 1);
            qz[q] = grad_chi(ispec, 2, q) + w(adof, 2);

            const int inode = mesh_conn(ielem, q);
            const Real g0 = g(inode, 0), g1 = g(inode, 1), g2 = g(inode, 2);
            const Real qg = qx[q]*g0 + qy[q]*g1 + qz[q]*g2;

            const Real gv[NDIM] = {g0, g1, g2};
            const Real qv[NDIM] = {qx[q], qy[q], qz[q]};
            for(int i = 0; i < NDIM; ++i)
                for(int j = 0; j < NDIM; ++j)
                    Gam[i][j][q] = (i == j ? qg : Real(0)) - qv[j]*gv[i];

            sh_force[0][q] = 0; sh_force[1][q] = 0; sh_force[2][q] = 0;
        }

        const Real* __restrict Jd = &jacodet(ielem, 0);
        const Real* __restrict J  = &jacomat(ielem, 0, 0, 0);
        for(int q = 0; q < NGLLEM; ++q) wtmp[q] = Jd[q] * wgll3d[q];

        for(int ic = 0; ic < NDIM; ++ic) {
            const Real* __restrict jx = J + (ic*NDIM+0)*NGLLEM;
            const Real* __restrict jy = J + (ic*NDIM+1)*NGLLEM;
            const Real* __restrict jz = J + (ic*NDIM+2)*NGLLEM;

            // sh_u[i] = sum_j GammaF_ji * dxi_ic/dx_j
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

        for(int q = 0; q < NGLLEM; ++q) {
            const int adof = ac_conn(ispec, q);
            const Real Jw = Jd[q] * wgll3d[q];
            const Real r = rho(ielem, q);

            force(adof,0) -= sh_force[0][q];
            force(adof,1) -= sh_force[1][q];
            force(adof,2) -= sh_force[2][q];

            for(int i = 0; i < NDIM; ++i) {
                const Real qH = qx[q]*H(ielem, 0, i, q)
                              + qy[q]*H(ielem, 1, i, q)
                              + qz[q]*H(ielem, 2, i, q);
                force(adof,i) += Jw * (qH - r * grad_phi(ielem, i, q));
            }
        }
    }
}

/**
 * @brief Fluid-solid interface gravity traction, Elasto_Gravity.pdf Eq. (94):
 *
 *   int_{Sigma_FS} [ chi_ddot n_i + n_j GammaF_ji ] psi_s,i dS,
 *   n_j GammaF_ji = (q . g) n_i - q_i (n . g),   q = grad(chi) + w.
 *
 * Added to the SOLID force. The face geometry is the fluid-solid coupling
 * surface; `faces`/`gll_nodes` index the acoustic-side element, `ibool` is the
 * mesh connectivity (global node at the face GLL point, for the NODAL g),
 * `ig2local_el`/`ig2local_ac` map that node to the solid / acoustic local dof,
 * and `q_elem` is the element-wise fluid vector q on the acoustic batch.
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
    int fluid_offset, int nfaces, bool gpu_mode)
{
    if(nfaces <= 0) return;
    if(gpu_mode) {
        add_interface_gravity_force_ac2el_gpu(faces, gll_nodes, norm, jacoSFw,
                                              ibool, ig2local_el, q_elem, g,
                                              force_el, fluid_offset, nfaces);
        return;
    }

    using namespace constants;

    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem = faces(iface);
        const int ispec_ac = ielem - fluid_offset;

        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int igll3 = gll_nodes(iface, igll2);
            const Real jacow = jacoSFw(iface, igll2);
            const int ig = ibool(ielem, igll3);

            Real n[NDIM];
            for(int d = 0; d < NDIM; ++d) n[d] = norm(iface, igll2, d);

            const Real g0 = g(ig,0), g1 = g(ig,1), g2 = g(ig,2);
            const Real qx = q_elem(ispec_ac,0,igll3);
            const Real qy = q_elem(ispec_ac,1,igll3);
            const Real qz = q_elem(ispec_ac,2,igll3);
            const Real qg = qx*g0 + qy*g1 + qz*g2;
            const Real nq = n[0]*qx + n[1]*qy + n[2]*qz;

            // -(n_j GammaF_ji): the LHS surface term of Eq. (94) enters the
            // force accumulator negated, the same convention
            // add_coupling_forces_ac2el uses for its -chi_ddot n_i.
            const int inode_el = ig2local_el(ig);
            // GammaF is not symmetric, so the trace contracts its FIRST index:
            // n_j GammaF_ji = (q.g) n_i - (n.q) g_i. The second term carries
            // (n.q) g_i, not q_i (n.g) -- they differ unless q || g.
            force_el(inode_el,0) -= jacow * (qg*n[0] - nq*g0);
            force_el(inode_el,1) -= jacow * (qg*n[1] - nq*g1);
            force_el(inode_el,2) -= jacow * (qg*n[2] - nq*g2);
        }
    }
}

/**
 * @brief u-half of the fluid scalar equation, Eq. (95). See gravity.hpp.
 */
void add_fluid_chi_u_force(
    View<const Real,2> w,
    View<const Real,2> rho,
    View<const int,2>  conn_ac,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(gpu_mode) {
        add_fluid_chi_u_force_gpu(w, rho, conn_ac, jacodet, jacomat, force,
                                  ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();

    alignas(32) Real grad[NDIM][NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    // fluid elements are never infinite elements (the exterior is the GRAVITY
    // batch), so this is the plain GLL path
    for(int fs = ispec_start; fs < ispec_start + nspec_used; ++fs) {
        const int ielem = offset + fs;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ielem, 0, 0, 0));

        for(int q = 0; q < NGLLEM; ++q) {
            const Real r = rho(ielem, q);
            const Real rinv = (r > 0) ? Real(1) / r : Real(0);
            const int adof = conn_ac(fs, q);
            const Real J = wgll3D[q] * jacodet(ielem, q);
            const Real v0[NDIM] = { rinv * w(adof,0), rinv * w(adof,1), rinv * w(adof,2) };
            for(int a = 0; a < NDIM; ++a) {
                grad[a][q] = J * (v0[0] * jm(a, 0, q) +
                                  v0[1] * jm(a, 1, q) +
                                  v0[2] * jm(a, 2, q));
            }
        }

        detail::compute_dchidxi_single(grad[0], hpT, 0, tempx);
        detail::compute_dchidxi_single(grad[1], hpT, 1, tempy);
        detail::compute_dchidxi_single(grad[2], hpT, 2, tempz);

        for(int q = 0; q < NGLLEM; ++q) {
            force(conn_ac(fs, q)) -= tempx[q] + tempy[q] + tempz[q];
        }
    }
}

/**
 * @brief (I + dt [Omega]x)^-1 applied node-wise, Eq. (136).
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

void add_aux_coriolis_force(
    View<const Real,1> dchi,
    View<const Real,2> w_dot,
    const Real omega[3],
    View<const int,2>  ac_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset, bool gpu_mode)
{
    if(nspec_used <= 0) return;
    if(gpu_mode) {
        add_aux_coriolis_force_gpu(dchi, w_dot, omega[0], omega[1], omega[2],
                                   ac_conn, jacodet, jacomat, is_inf_elem, force,
                                   ispec_start, nspec_used, offset);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3d = libgll::wgll_elem.data();
    alignas(32) Real f[NGLLEM];
    alignas(32) Real gradf[NDIM][NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;

        for(int q = 0; q < NGLLEM; ++q) f[q] = dchi(ac_conn(ispec, q));

        // grad(chi_dot) element-wise, the same one-element form
        // compute_scalar_gradient uses
        View<const Real,2> fe(f, 1, NGLLEM);
        View<Real,3> ge(&gradf[0][0], 1, NDIM, NGLLEM);
        View<const uint8_t,1> inf1(is_inf_elem.data_handle() + ielem, 1);
        elem_gradient_(fe, View<const Real,4>(&jacomat(ielem,0,0,0), 1, NDIM, NDIM, NGLLEM),
                       inf1, ge, 0, 1);

        for(int q = 0; q < NGLLEM; ++q) {
            const int adof = ac_conn(ispec, q);
            const Real Jw = wgll3d[q] * jacodet(ielem, q);

            // v = grad(chi_dot) + w_dot
            const Real vx = gradf[0][q] + w_dot(adof,0);
            const Real vy = gradf[1][q] + w_dot(adof,1);
            const Real vz = gradf[2][q] + w_dot(adof,2);

            force(adof,0) += -2.0 * Jw * (omega[1]*vz - omega[2]*vy);
            force(adof,1) += -2.0 * Jw * (omega[2]*vx - omega[0]*vz);
            force(adof,2) += -2.0 * Jw * (omega[0]*vy - omega[1]*vx);
        }
    }
}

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
    int fluid_offset, int nfaces, bool gpu_mode)
{
    if(nfaces <= 0) return;
    if(gpu_mode) {
        add_interface_gravity_force_ac2ac_gpu(faces, gll_nodes, norm, jacoSFw,
                                              ac_conn, q_elem, w, g, ibool,
                                              force_ac, fluid_offset, nfaces);
        return;
    }

    using namespace constants;

    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem = faces(iface);
        const int ispec_ac = ielem - fluid_offset;

        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int igll3 = gll_nodes(iface, igll2);
            const Real jacow = jacoSFw(iface, igll2);
            const int ig = ibool(ielem, igll3);

            Real n[NDIM];
            for(int d = 0; d < NDIM; ++d) n[d] = norm(iface, igll2, d);

            const int adof = ac_conn(ispec_ac, igll3);
            const Real g0 = g(ig,0), g1 = g(ig,1), g2 = g(ig,2);
            // q = grad(chi) + w, rebuilt here exactly as
            // add_aux_fluid_gravity_force does: grad_chi does not yet carry w
            // when the auxiliary residual is assembled.
            const Real qx = q_elem(ispec_ac,0,igll3) + w(adof,0);
            const Real qy = q_elem(ispec_ac,1,igll3) + w(adof,1);
            const Real qz = q_elem(ispec_ac,2,igll3) + w(adof,2);
            const Real qg = qx*g0 + qy*g1 + qz*g2;
            const Real nq = n[0]*qx + n[1]*qy + n[2]*qz;

            // +n_j GammaF_ji: the fluid outward normal is +n, so Eq. (96)'s
            // surface term enters the auxiliary residual with the OPPOSITE
            // sign to the solid trace in add_interface_gravity_force_ac2el.
            force_ac(adof,0) += jacow * (qg*n[0] - nq*g0);
            force_ac(adof,1) += jacow * (qg*n[1] - nq*g1);
            force_ac(adof,2) += jacow * (qg*n[2] - nq*g2);
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D