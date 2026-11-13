#ifndef _WSEM_KERNELS_WESTERVELT_H
#define _WSEM_KERNELS_WESTERVELT_H

#include "numerical.hpp"
#include "tensor.hpp"

namespace WaveSem3D {
namespace kernels {

/**
 * @brief the nodal acceleration of the Westervelt equation, Westervelt.pdf (47)-(50)
 *
 * Replaces the mass inverse ddchi *= rmassinv of the linear step. On entry ddchi
 * holds the assembled, halo-summed force r = F - K P - H_n, chi = P_{n+1} and
 * dchi = Pdot^pr (Newmark, after phase 0) or the stage state (RK). Per node, with
 * m = 1/rmassinv, d = D_beta (assembled jw beta/kappa0^2, nondimensional) and h = dt:
 *
 *   Newmark (beta_N = 0, gamma_N = 1/2):  a A^2 + b A + c = 0,
 *       a = -d h^2,  b = m - 2 d (P + h v),  c = -(r + 2 d v^2),
 *       (d^2(p^2)/dt^2 as the second difference of P^2, see westervelt.cpp),
 *       A = -2 c / (b + sqrt(b^2 - 4 a c)),
 *   RK:  A = (r + 2 d v^2) / (m - 2 d P).
 *
 * d == 0 takes the linear path ddchi *= rmassinv, the very operation of
 * apply_massinv(), so beta = 0 reproduces the linear solver bit for bit.
 *
 * A node fails when the tangent mass of (26), m - 2 d P, is not positive, or under
 * Newmark when b <= 0 or b^2 - 4ac <= 0 (the Jacobian b + 2 a A = sqrt(Delta_i) of (50)
 * at the root). Its ddchi is then left undefined; the caller must abort.
 *
 * @param ddchi    in: force r, out: acceleration, shape(ndof)
 * @param rmassinv inverse lumped (effective) mass, shape(ndof)
 * @param dnl      D_beta, shape(ndof)
 * @param chi      P, shape(ndof)
 * @param dchi     v, shape(ndof)
 * @param dt       the time step h (nondimensional); unused under RK
 * @param is_rk    the RK formula instead of the Newmark root
 * @param nfail    device scratch for the failure count, shape(1); GPU only
 * @param gpu_mode run on the device
 * @return the number of failed nodes on this rank
 */
int westervelt_solve_accel(View<Real,1> ddchi,
                           View<const Real,1> rmassinv,
                           View<const Real,1> dnl,
                           View<const Real,1> chi,
                           View<const Real,1> dchi,
                           Real dt, bool is_rk,
                           View<int,1> nfail,
                           bool gpu_mode = false);

/**
 * @brief accumulate I_beta of Westervelt.pdf (65): kl(ispec,q) += w * lambda..(q) p(q)^2
 *
 * The forward pressure p (the reconstruction's chi) and the adjoint acceleration
 * lambda.. (the 'A' run's ddchi) of the same sample, at the GLL points of each element.
 *
 * @param w        weight of this sample in the time integral
 * @param b_chi    p, shape(ndof)
 * @param a_ddchi  lambda.., shape(ndof)
 * @param conn     connectivity, shape(nspec,N)
 * @param kl       in/out, shape(nspec,N)
 * @param gpu_mode run on the device
 */
void compute_nl_kl_ac(Real w,
                      View<const Real,1> b_chi,
                      View<const Real,1> a_ddchi,
                      View<const int,2> conn,
                      View<Real,2> kl,
                      bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
