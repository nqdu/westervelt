#include "kernels/thermoelastic.hpp"

#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"

namespace WaveSem3D {
namespace kernels {

// Device counterparts of the routines below; the real kernels live in
// gpu/thermoelastic.cu. Without WSEM_USE_GPU these are no-op host stubs, so the
// gpu_mode dispatch can call them unconditionally. Each one mirrors its host
// wrapper argument for argument, minus the gpu_mode flag -- see the wrapper's
// doc comment for shapes and physical meaning.
void add_thermal_stress_force_gpu(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_u,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,2> force)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void add_strain_rate_heat_solid_gpu(
    View<const Real,2> veloc,
    View<const int,2> conn_u,
    View<const int,2> conn_theta,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> load)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void add_thermo_acoustic_coupling_gpu(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_chi,
    View<const Real,2> jacodet,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> out)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void add_strain_rate_heat_fluid_gpu(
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
    View<Real,1> out)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void add_interface_normal_scatter_gpu(
    View<const Real,1> in,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal, int offset_scal,
    View<const int,2> conn_vec, int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T, int offset_kappa,
    Real scale,
    View<Real,2> force)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void add_interface_normal_gather_gpu(
    View<const Real,2> displ,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal, int offset_scal,
    View<const int,2> conn_vec, int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T, int offset_kappa,
    Real scale,
    View<Real,1> out)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif


namespace {

// gamma = 3*kappa*alpha of heat.pdf (5): kappa by material-local ispec, alpha_T
// by mesh ielem
inline Real gamma_at(View<const Real,2> kappa, View<const Real,2> alpha_T,
                     int ispec, int ielem, int q)
{
    return 3 * kappa(ispec, q) * alpha_T(ielem, q);
}

// per-face-point gamma_f; an empty kappa is a unit coefficient
inline Real face_coef(View<const Real,2> kappa, View<const Real,2> alpha_T,
                      int offset, int ielem, int q)
{
    return kappa.extent(0) == 0 ? Real(1) : gamma_at(kappa, alpha_T, ielem - offset, ielem, q);
}

} // namespace


/**
 * @brief Solid thermal stress, force += scale * C_utheta * theta (heat.pdf 24).
 *
 * gamma = 3*kappa*alpha_T is formed per point; the result is the weak divergence
 * of the isotropic thermal pressure gamma*theta.
 *
 * @param theta array of shape (ndof_theta) of temperature perturbation (input)
 * @param conn_theta array of shape (nelmnts, NGLLEM) mapping (ielem, igll3) to temperature dof, indexed by mesh element (HeatSolver::conn)
 * @param conn_u array of shape (nspec_el, NGLLEM) mapping (ispec, igll3) to solid dof, indexed by material-local element (ElasticSolver::conn)
 * @param jacodet array of shape (nelmnts, NGLLEM) of jacobian determinants, indexed by mesh element
 * @param jacomat array of shape (nelmnts, NDIM, NDIM, NGLLEM) of inverse jacobians d(xi_a)/d(x_i), indexed by mesh element
 * @param kappa array of shape (nspec_el, NGLLEM) of solid bulk modulus, indexed by material-local element
 * @param alpha_T array of shape (nelmnts, NGLLEM) of thermal expansion coefficient, indexed by mesh element
 * @param scale scalar multiplier applied to the result (-1 for row 1 of heat.pdf 29)
 * @param ispec_start first material-local element processed
 * @param nspec_used number of elements processed, ispec in [ispec_start, ispec_start + nspec_used)
 * @param offset mesh element of ispec 0, ielem = ispec + offset
 * @param force array of shape (ndof_el, NDIM) of solid force, accumulated (output)
 * @param gpu_mode dispatch to the device kernel in gpu/thermoelastic.cu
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
    bool gpu_mode)
{
    if(gpu_mode) {
        add_thermal_stress_force_gpu(
            theta, conn_theta, conn_u, jacodet, jacomat, kappa, alpha_T,
            scale, ispec_start, nspec_used, offset, force);
        return;
    }

    using namespace constants;
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();

    alignas(32) Real wjg[NGLLEM];              // w * J * gamma * theta at each point
    alignas(32) Real grad[NDIM][NGLLEM];       // reference-space flux of one component
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ielem, 0, 0, 0));

        // the scalar the divergence acts on: the thermal pressure gamma*theta,
        // already carrying the quadrature weight and the caller's scale
        for(int q = 0; q < NGLLEM; ++q) {
            wjg[q] = scale * wgll3D[q] * jacodet(ielem, q) *
                     gamma_at(kappa, alpha_T, ispec, ielem, q) *
                     theta[conn_theta(ielem, q)];
        }

        // F_i(a) = sum_q w J gamma theta d(N_a)/d(x_i)
        //        = sum_alpha [D_alpha^T G^(i)]_a ,  G^(i)_alpha(q) = wJ gamma theta jm(alpha,i,q)
        // one pass per output component; the transpose derivative is the same
        // one the conduction kernel uses, which is what makes
        // add_strain_rate_heat_solid an exact discrete transpose of this.
        for(int i = 0; i < NDIM; ++i) {
            for(int q = 0; q < NGLLEM; ++q) {
                for(int a = 0; a < NDIM; ++a) {
                    grad[a][q] = wjg[q] * jm(a, i, q);
                }
            }

            detail::compute_dchidxi_single(grad[0], hpT, 0, tempx);
            detail::compute_dchidxi_single(grad[1], hpT, 1, tempy);
            detail::compute_dchidxi_single(grad[2], hpT, 2, tempz);

            for(int q = 0; q < NGLLEM; ++q) {
                force(conn_u(ispec, q), i) += tempx[q] + tempy[q] + tempz[q];
            }
        }
    }
}


/**
 * @brief Solid strain-rate heating, load += scale * C_utheta^T * veloc (heat.pdf 24).
 *
 * The exact discrete transpose of add_thermal_stress_force: under GLL
 * collocation the result is nodal, w*J*gamma*(div veloc) at each point.
 *
 * @param veloc array of shape (ndof_el, NDIM) of solid velocity-level field (input)
 * @param conn_u array of shape (nspec_el, NGLLEM) mapping (ispec, igll3) to solid dof, indexed by material-local element (ElasticSolver::conn)
 * @param conn_theta array of shape (nelmnts, NGLLEM) mapping (ielem, igll3) to temperature dof, indexed by mesh element (HeatSolver::conn)
 * @param jacodet array of shape (nelmnts, NGLLEM) of jacobian determinants, indexed by mesh element
 * @param jacomat array of shape (nelmnts, NDIM, NDIM, NGLLEM) of inverse jacobians d(xi_a)/d(x_i), indexed by mesh element
 * @param kappa array of shape (nspec_el, NGLLEM) of solid bulk modulus, indexed by material-local element
 * @param alpha_T array of shape (nelmnts, NGLLEM) of thermal expansion coefficient, indexed by mesh element
 * @param scale scalar multiplier applied to the result (carries T_0 and the Newmark factor)
 * @param ispec_start first material-local element processed
 * @param nspec_used number of elements processed, ispec in [ispec_start, ispec_start + nspec_used)
 * @param offset mesh element of ispec 0, ielem = ispec + offset
 * @param load array of shape (ndof_theta) of thermal load, accumulated (output)
 * @param gpu_mode dispatch to the device kernel in gpu/thermoelastic.cu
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
    bool gpu_mode)
{
    if(gpu_mode) {
        add_strain_rate_heat_solid_gpu(
            veloc, conn_u, conn_theta, jacodet, jacomat, kappa, alpha_T,
            scale, ispec_start, nspec_used, offset, load);
        return;
    }

    using namespace constants;
    const Real* __restrict hp = libgll::hprime.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();

    alignas(32) Real v[NGLLEM];
    alignas(32) Real dvx[NGLLEM], dvy[NGLLEM], dvz[NGLLEM];
    alignas(32) Real divv[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ielem, 0, 0, 0));

        for(int q = 0; q < NGLLEM; ++q) divv[q] = 0;

        // div v = sum_i d(v_i)/d(x_i) = sum_i sum_alpha jm(alpha,i,q) d(v_i)/d(xi_alpha)
        for(int i = 0; i < NDIM; ++i) {
            for(int q = 0; q < NGLLEM; ++q) {
                v[q] = veloc(conn_u(ispec, q), i);
            }
            detail::compute_du_3comps(v, hp, dvx, dvy, dvz);

            for(int q = 0; q < NGLLEM; ++q) {
                divv[q] += dvx[q] * jm(0, i, q) +
                           dvy[q] * jm(1, i, q) +
                           dvz[q] * jm(2, i, q);
            }
        }

        // collocation makes the test function nodal: no scatter beyond the point itself
        for(int q = 0; q < NGLLEM; ++q) {
            load[conn_theta(ielem, q)] += scale * wgll3D[q] * jacodet(ielem, q) *
                          gamma_at(kappa, alpha_T, ispec, ielem, q) * divv[q];
        }
    }
}


/**
 * @brief Fluid thermo-acoustic coupling, out += scale * C_chitheta * theta (heat.pdf 24).
 *
 * Diagonal under GLL collocation: w*J*(gamma_f/kappa_f) = w*J*3*alpha_T at each
 * point, so no derivative and no bulk modulus.
 *
 * @param theta array of shape (ndof_theta) of temperature perturbation (input)
 * @param conn_theta array of shape (nelmnts, NGLLEM) mapping (ielem, igll3) to temperature dof, indexed by mesh element (HeatSolver::conn)
 * @param conn_chi array of shape (nspec_ac, NGLLEM) mapping (ispec, igll3) to fluid dof, indexed by material-local element (AcousticSolver::conn)
 * @param jacodet array of shape (nelmnts, NGLLEM) of jacobian determinants, indexed by mesh element
 * @param alpha_T array of shape (nelmnts, NGLLEM) of thermal expansion coefficient, indexed by mesh element
 * @param scale scalar multiplier applied to the result (+1 for row 2 of heat.pdf 29)
 * @param ispec_start first material-local element processed
 * @param nspec_used number of elements processed, ispec in [ispec_start, ispec_start + nspec_used)
 * @param offset mesh element of ispec 0, ielem = ispec + offset
 * @param out array of shape (ndof_ac) of acoustic force, accumulated (output)
 * @param gpu_mode dispatch to the device kernel in gpu/thermoelastic.cu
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
    bool gpu_mode)
{
    if(gpu_mode) {
        add_thermo_acoustic_coupling_gpu(
            theta, conn_theta, conn_chi, jacodet, alpha_T,
            scale, ispec_start, nspec_used, offset, out);
        return;
    }

    using namespace constants;
    const Real* __restrict wgll3D = libgll::wgll_elem.data();

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        for(int q = 0; q < NGLLEM; ++q) {
            // gamma_f / kappa_f = 3*alpha
            out[conn_chi(ispec, q)] += scale * wgll3D[q] * jacodet(ielem, q) *
                                       3 * alpha_T(ielem, q) * theta[conn_theta(ielem, q)];
        }
    }
}


/**
 * @brief Fluid strain-rate heating, out += scale * (C_thetachi / T_0) * chi (heat.pdf 24).
 *
 * A grad-grad operator with the isotropic coefficient gamma_f/rho_f =
 * 3*kappa*alpha_T/rho; T_0 is left to `scale`.
 *
 * @param chi array of shape (ndof_ac) of acoustic potential-level field (input)
 * @param conn_chi array of shape (nspec_ac, NGLLEM) mapping (ispec, igll3) to fluid dof, indexed by material-local element (AcousticSolver::conn)
 * @param conn_theta array of shape (nelmnts, NGLLEM) mapping (ielem, igll3) to temperature dof, indexed by mesh element (HeatSolver::conn)
 * @param jacodet array of shape (nelmnts, NGLLEM) of jacobian determinants, indexed by mesh element
 * @param jacomat array of shape (nelmnts, NDIM, NDIM, NGLLEM) of inverse jacobians d(xi_a)/d(x_i), indexed by mesh element
 * @param kappa array of shape (nspec_ac, NGLLEM) of fluid bulk modulus, indexed by material-local element
 * @param rho array of shape (nspec_ac, NGLLEM) of fluid density, indexed by material-local element
 * @param alpha_T array of shape (nelmnts, NGLLEM) of thermal expansion coefficient, indexed by mesh element
 * @param scale scalar multiplier applied to the result (carries T_0, the sign and the Newmark factor)
 * @param ispec_start first material-local element processed
 * @param nspec_used number of elements processed, ispec in [ispec_start, ispec_start + nspec_used)
 * @param offset mesh element of ispec 0, ielem = ispec + offset
 * @param out array of shape (ndof_theta) of thermal load, accumulated (output)
 * @param gpu_mode dispatch to the device kernel in gpu/thermoelastic.cu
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
    bool gpu_mode)
{
    if(gpu_mode) {
        add_strain_rate_heat_fluid_gpu(
            chi, conn_chi, conn_theta, jacodet, jacomat, kappa, rho, alpha_T,
            scale, ispec_start, nspec_used, offset, out);
        return;
    }

    using namespace constants;
    const Real* __restrict hp = libgll::hprime.data();
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();

    alignas(32) Real u[NGLLEM], grad[NDIM][NGLLEM];
    alignas(32) Real tempx[NGLLEM], tempy[NGLLEM], tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ielem, 0, 0, 0));

        for(int q = 0; q < NGLLEM; ++q) {
            u[q] = chi[conn_chi(ispec, q)];
        }
        detail::compute_du_3comps(u, hp, tempx, tempy, tempz);

        // physical gradient, times the isotropic coefficient
        for(int q = 0; q < NGLLEM; ++q) {
            const Real du0 = tempx[q], du1 = tempy[q], du2 = tempz[q];
            const Real c = gamma_at(kappa, alpha_T, ispec, ielem, q) / rho(ispec, q);
            tempx[q] = c * (du0 * jm(0,0,q) + du1 * jm(1,0,q) + du2 * jm(2,0,q));
            tempy[q] = c * (du0 * jm(0,1,q) + du1 * jm(1,1,q) + du2 * jm(2,1,q));
            tempz[q] = c * (du0 * jm(0,2,q) + du1 * jm(1,2,q) + du2 * jm(2,2,q));
        }

        // weak divergence, back to reference space
        for(int q = 0; q < NGLLEM; ++q) {
            const Real J = scale * wgll3D[q] * jacodet(ielem, q);
            const Real f[NDIM] = { tempx[q], tempy[q], tempz[q] };
            for(int a = 0; a < NDIM; ++a) {
                grad[a][q] = J * (f[0] * jm(a,0,q) + f[1] * jm(a,1,q) + f[2] * jm(a,2,q));
            }
        }

        detail::compute_dchidxi_single(grad[0], hpT, 0, tempx);
        detail::compute_dchidxi_single(grad[1], hpT, 1, tempy);
        detail::compute_dchidxi_single(grad[2], hpT, 2, tempz);

        for(int q = 0; q < NGLLEM; ++q) {
            out[conn_theta(ielem, q)] += tempx[q] + tempy[q] + tempz[q];
        }
    }
}


/**
 * @brief Interface scatter along the normal, force += scale * Q_uchi * in (heat.pdf 25).
 *
 * Each face point adds w*J_Gamma * coef * in * n_i to the vector field; coef is
 * 3*kappa*alpha_T read on side 1, or 1 when kappa is empty.
 *
 * @param in array of shape (ndof_scal) of scalar field, read on side 1 (input)
 * @param face_ielem1 array of shape (nfaces) of side-1 (fluid) mesh element of each face
 * @param gll_nodes1 array of shape (nfaces, NGLLSF) of side-1 element-local GLL index of each face point
 * @param face_ielem2 array of shape (nfaces) of side-2 (solid) mesh element of each face
 * @param gll_nodes2 array of shape (nfaces, NGLLSF) of side-2 element-local GLL index; gll_nodes2(iface, igll2) is the same physical point as gll_nodes1(iface, igll2)
 * @param norm array of shape (nfaces, NGLLSF, NDIM) of unit normals pointing from side 1 (fluid) to side 2 (solid)
 * @param jacoSFw array of shape (nfaces, NGLLSF) of surface jacobian * quadrature weight
 * @param conn_scal array of shape (nrows_scal, NGLLEM) mapping (face_ielem1 - offset_scal, igll3) to scalar-field dof
 * @param offset_scal mesh element of conn_scal's row 0 (0 for HeatSolver::conn, the region start for AcousticSolver::conn)
 * @param conn_vec array of shape (nrows_vec, NGLLEM) mapping (face_ielem2 - offset_vec, igll3) to vector-field dof
 * @param offset_vec mesh element of conn_vec's row 0 (the region start for ElasticSolver::conn)
 * @param kappa array of shape (nspec_ac, NGLLEM) of fluid bulk modulus, indexed by material-local element; empty for a unit coefficient
 * @param alpha_T array of shape (nelmnts, NGLLEM) of thermal expansion coefficient, indexed by mesh element; unused when kappa is empty
 * @param offset_kappa material-local element of kappa is face_ielem1 - offset_kappa
 * @param scale scalar multiplier applied to the result
 * @param force array of shape (ndof_vec, NDIM) of vector field, written on side 2, accumulated (output)
 * @param gpu_mode dispatch to the device kernel in gpu/thermoelastic.cu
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
    bool gpu_mode)
{
    if(gpu_mode) {
        add_interface_normal_scatter_gpu(
            in, face_ielem1, gll_nodes1, face_ielem2, gll_nodes2, norm, jacoSFw,
            conn_scal, offset_scal, conn_vec, offset_vec,
            kappa, alpha_T, offset_kappa, scale, force);
        return;
    }

    using namespace constants;
    const int nfaces = static_cast<int>(face_ielem1.extent(0));

    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem1 = face_ielem1(iface), ielem2 = face_ielem2(iface);
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int q1 = gll_nodes1(iface, igll2);
            const int q2 = gll_nodes2(iface, igll2);
            const Real w = scale * jacoSFw(iface, igll2) *
                           face_coef(kappa, alpha_T, offset_kappa, ielem1, q1) *
                           in[conn_scal(ielem1 - offset_scal, q1)];
            const int idst = conn_vec(ielem2 - offset_vec, q2);
            for(int i = 0; i < NDIM; ++i) {
                force(idst, i) += w * norm(iface, igll2, i);
            }
        }
    }
}


/**
 * @brief Interface gather of the normal component, out += scale * Q_uchi^T * displ (heat.pdf 25).
 *
 * The exact discrete transpose of add_interface_normal_scatter: each face point
 * adds w*J_Gamma * coef * (n . displ) to the scalar field. With the gamma_f
 * coefficient and T_0 in `scale` this is Q_theta_u.
 *
 * @param displ array of shape (ndof_vec, NDIM) of vector field, read on side 2 (input)
 * @param face_ielem1 array of shape (nfaces) of side-1 (fluid) mesh element of each face
 * @param gll_nodes1 array of shape (nfaces, NGLLSF) of side-1 element-local GLL index of each face point
 * @param face_ielem2 array of shape (nfaces) of side-2 (solid) mesh element of each face
 * @param gll_nodes2 array of shape (nfaces, NGLLSF) of side-2 element-local GLL index; gll_nodes2(iface, igll2) is the same physical point as gll_nodes1(iface, igll2)
 * @param norm array of shape (nfaces, NGLLSF, NDIM) of unit normals pointing from side 1 (fluid) to side 2 (solid)
 * @param jacoSFw array of shape (nfaces, NGLLSF) of surface jacobian * quadrature weight
 * @param conn_scal array of shape (nrows_scal, NGLLEM) mapping (face_ielem1 - offset_scal, igll3) to scalar-field dof
 * @param offset_scal mesh element of conn_scal's row 0 (0 for HeatSolver::conn, the region start for AcousticSolver::conn)
 * @param conn_vec array of shape (nrows_vec, NGLLEM) mapping (face_ielem2 - offset_vec, igll3) to vector-field dof
 * @param offset_vec mesh element of conn_vec's row 0 (the region start for ElasticSolver::conn)
 * @param kappa array of shape (nspec_ac, NGLLEM) of fluid bulk modulus, indexed by material-local element; empty for a unit coefficient
 * @param alpha_T array of shape (nelmnts, NGLLEM) of thermal expansion coefficient, indexed by mesh element; unused when kappa is empty
 * @param offset_kappa material-local element of kappa is face_ielem1 - offset_kappa
 * @param scale scalar multiplier applied to the result
 * @param out array of shape (ndof_scal) of scalar field, written on side 1, accumulated (output)
 * @param gpu_mode dispatch to the device kernel in gpu/thermoelastic.cu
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
    bool gpu_mode)
{
    if(gpu_mode) {
        add_interface_normal_gather_gpu(
            displ, face_ielem1, gll_nodes1, face_ielem2, gll_nodes2, norm, jacoSFw,
            conn_scal, offset_scal, conn_vec, offset_vec,
            kappa, alpha_T, offset_kappa, scale, out);
        return;
    }

    using namespace constants;
    const int nfaces = static_cast<int>(face_ielem1.extent(0));

    for(int iface = 0; iface < nfaces; ++iface) {
        const int ielem1 = face_ielem1(iface), ielem2 = face_ielem2(iface);
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int q1 = gll_nodes1(iface, igll2);
            const int isrc = conn_vec(ielem2 - offset_vec, gll_nodes2(iface, igll2));

            Real dotp = 0;
            for(int i = 0; i < NDIM; ++i) {
                dotp += norm(iface, igll2, i) * displ(isrc, i);
            }

            out[conn_scal(ielem1 - offset_scal, q1)] +=
                scale * jacoSFw(iface, igll2) *
                face_coef(kappa, alpha_T, offset_kappa, ielem1, q1) * dotp;
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D
