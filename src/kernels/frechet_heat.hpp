#ifndef _WSEM_KERNELS_FRECHET_HEAT_HPP
#define _WSEM_KERNELS_FRECHET_HEAT_HPP

#include "numerical.hpp"
#include "tensor.hpp"

namespace WaveSem3D {
namespace kernels {

/**
 * Thermal sensitivity kernels of the TASI system, heat.pdf (104)-(114), with
 * respect to ln(h) (h = rho*cv, MaterialHeat::Cvxrho), ln(k_d) (the three
 * components of MaterialHeat::xkappa_T) and ln(alpha) (xalpha_T), with
 * gamma = 3*kappa*alpha, plus the thermal part of the ln(kappa) kernels at fixed
 * alpha.
 *
 * The forward field `b` (SIMU_TYPE 'C') is paired with the adjoint field `a`
 * ('A'), which marches p~ = -p^dagger in reversed time. In those fields the
 * Lagrange multipliers are lambda = -a.displ, mu = -a.chi, eta = -a.theta, and
 * the adjoint's Crank-Nicolson rate E. (in reversed time) is the physical-time
 * eta. itself. Every rate term of (104) is integrated by parts in time (the
 * forward field starts from rest, eta(tau) = 0), so each kernel pairs an
 * undifferentiated forward field with eta or eta.:
 *
 *     K_h      = -h theta eta.                              (solid and fluid)
 *     K_k_d    =  k_d d_d(theta) d_d(eta)
 *     K_alpha  =  gamma (-theta div(lambda) - T0 eta. div(u))          (solid)
 *     K_alpha  =  (gamma/kappa) theta mu - (gamma T0/kappa)(2 gamma theta + chi..) eta.   (fluid)
 *     K_kappa += K_alpha                                              (solid)
 *     K_kappa += -(gamma^2 T0/kappa) theta eta.                         (fluid)
 *
 * The routines below take the solver fields and carry the signs; each adds w
 * times its integrand. Shapes use N for the trailing GLL extent (NGLLEM on the
 * host, gpu::NGLL3PAD under gpu_mode).
 */

/**
 * @brief K_h and K_k over mesh elements [ielem_start, ielem_start + nelem)
 *
 * @param w        weight of this sample in the time integral
 * @param b_theta  forward temperature, shape(ndof_theta)
 * @param a_theta  adjoint temperature E, shape(ndof_theta)
 * @param a_rate   adjoint rate E. (reversed time), shape(ndof_theta)
 * @param conn     heat connectivity, mesh-indexed, shape(nelmnts, N)
 * @param jacomat  inverse jacobian, shape(nelmnts, NDIM, NDIM, N)
 * @param cvxrho   h = rho*cv, shape(nelmnts, N)
 * @param kappa_T  conductivity components, shape(nelmnts, NDIM, N)
 * @param h_kl     accumulated, shape(nelmnts, N)
 * @param k_kl     accumulated, shape(nelmnts, NDIM, N)
 */
void compute_heat_kl(
    Real w,
    View<const Real,1> b_theta,
    View<const Real,1> a_theta,
    View<const Real,1> a_rate,
    View<const int,2> conn,
    View<const Real,4> jacomat,
    View<const Real,2> cvxrho,
    View<const Real,3> kappa_T,
    int ielem_start, int nelem,
    View<Real,2> h_kl,
    View<Real,3> k_kl,
    bool gpu_mode = false);

/**
 * @brief solid K_alpha, also added to the solid K_kappa
 *
 * @param b_strain   forward strain (Voigt), shape(nspec, 6, N), material-local
 * @param a_strain   adjoint strain, shape(nspec, 6, N)
 * @param b_theta    forward temperature, shape(ndof_theta)
 * @param a_rate     adjoint rate E., shape(ndof_theta)
 * @param conn_theta heat connectivity, mesh-indexed
 * @param kappa      solid bulk modulus, shape(nspec, N), material-local
 * @param alpha_T    expansion coefficient, shape(nelmnts, N), mesh-indexed
 * @param T0         reference temperature
 * @param nspec      solid elements, ielem = ispec + offset
 * @param alpha_kl   accumulated, shape(nelmnts, N), mesh-indexed
 * @param kappa_kl   ElasticKernel's kappa array, shape(nspec, N); it stores K itself
 */
void compute_thermo_solid_kl(
    Real w,
    View<const Real,3> b_strain,
    View<const Real,3> a_strain,
    View<const Real,1> b_theta,
    View<const Real,1> a_rate,
    View<const int,2> conn_theta,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real T0,
    int nspec, int offset,
    View<Real,2> alpha_kl,
    View<Real,2> kappa_kl,
    bool gpu_mode = false);

/**
 * @brief fluid K_alpha, and the thermal part of the fluid K_kappa
 *
 * @param b_ddchi    forward chi.., shape(ndof_ac)
 * @param a_chi      adjoint M, shape(ndof_ac)
 * @param conn_chi   acoustic connectivity, shape(nspec, N), material-local
 * @param kappa_kl   AcousticKernel's kappa array, which stores -K (its finalize
 *                   flips it), so -w times the thermal part is added
 * Other parameters as for compute_thermo_solid_kl.
 */
void compute_thermo_fluid_kl(
    Real w,
    View<const Real,1> b_ddchi,
    View<const Real,1> a_chi,
    View<const int,2> conn_chi,
    View<const Real,1> b_theta,
    View<const Real,1> a_rate,
    View<const int,2> conn_theta,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real T0,
    int nspec, int offset,
    View<Real,2> alpha_kl,
    View<Real,2> kappa_kl,
    bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
