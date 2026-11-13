#include "kernels/westervelt.hpp"
#include "constants.hpp"

#include <cmath>
#include <stdexcept>

namespace WaveSem3D {
namespace kernels {

// device counterpart, gpu/westervelt.cu; a no-op host stub without WSEM_USE_GPU
int westervelt_solve_accel_gpu(View<Real,1> ddchi,
                               View<const Real,1> rmassinv,
                               View<const Real,1> dnl,
                               View<const Real,1> chi,
                               View<const Real,1> dchi,
                               Real dt, bool is_rk,
                               View<int,1> nfail)
#ifndef WSEM_USE_GPU
{return 0;}
#else
;
#endif

/**
 * @brief host version, see westervelt.hpp for the formulas
 *
 * Derivation of the Newmark root, Westervelt.pdf (40)-(44) and (47)-(50).
 * newmark_update(0) has set
 * P = P_{n+1} = P_n + h Pdot_n + h^2/2 Pddot_n (beta_N = 0) and
 * v = Pdot_n + h/2 Pddot_n = (P_{n+1} - P_n)/h. With the unknown A = Pddot_{n+1},
 *
 *     P_n = P - h v,    P_{n+2} = P + h (v + h A),
 *
 * so the second difference of P^2 at t_{n+1}, which discretises d^2(p^2)/dt^2, is
 *
 *     [P^2_{n+2} - 2 P^2_{n+1} + P^2_n] / h^2 = 2 P A + (v + h A)^2 + v^2.
 *
 * The nodal residual (M_eff and D_beta are lumped)
 *
 *     R(A) = m A - r - d [2 P A + (v + h A)^2 + v^2]
 *          = -d h^2 A^2 + [m - 2 d (P + h v)] A - (r + 2 d v^2)
 *
 * is a quadratic with the coefficients (47)-(49). Its root continuous with A = r/m
 * at d = 0 is the one with the + sign, written in the form without cancellation
 * for small a, (50). Its Jacobian dR/dA = b + 2 a A equals sqrt(Delta_i) =
 * sqrt(b^2 - 4 a c) there, so a positive radicand is exactly a positive Jacobian.
 *
 * As a second difference the term telescopes in time, and
 * sum_i (m_i P_i - d_i P_i^2) changes only through the boundary and stiffness terms,
 * as in the PDE. (Writing it instead by the product rule, 2 (Pdot^2 + P A) with
 * Pdot = v + h A/2, would drop h^2 A^2/2, a term of one sign under which the mean
 * pressure drifts where the wave is steep.)
 */
int westervelt_solve_accel(View<Real,1> ddchi,
                           View<const Real,1> rmassinv,
                           View<const Real,1> dnl,
                           View<const Real,1> chi,
                           View<const Real,1> dchi,
                           Real dt, bool is_rk,
                           View<int,1> nfail,
                           bool gpu_mode)
{
    const size_t n = ddchi.extent(0);
    if(rmassinv.extent(0) != n || dnl.extent(0) != n || chi.extent(0) != n ||
       dchi.extent(0) != n) {
        throw std::runtime_error("westervelt_solve_accel: all fields must have the same size");
    }
    if(gpu_mode) {
        return westervelt_solve_accel_gpu(ddchi, rmassinv, dnl, chi, dchi, dt, is_rk, nfail);
    }

    int nbad = 0;
    for(size_t i = 0; i < n; i ++) {
        const Real d = dnl(i);
        if(d == (Real)0.) {
            // the linear step, bit for bit
            ddchi(i) *= rmassinv(i);
            continue;
        }

        const Real m = (Real)1. / rmassinv(i);
        const Real P = chi(i), v = dchi(i), r = ddchi(i);
        const Real rhs = r + (Real)2. * d * v * v;     // -c
        const Real mt = m - (Real)2. * d * P;           // tangent mass of (26)

        if(is_rk) {
            if(!(mt > (Real)0.)) { nbad ++; continue; }
            ddchi(i) = rhs / mt;
            continue;
        }

        const Real b = mt - (Real)2. * d * dt * v;
        // b^2 - 4 a c with a = -d h^2, c = -rhs
        const Real disc = b * b - (Real)4. * d * dt * dt * rhs;
        if(!(mt > (Real)0.) || !(b > (Real)0.) || !(disc > (Real)0.)) {
            nbad ++;
            continue;
        }
        ddchi(i) = (Real)2. * rhs / (b + std::sqrt(disc));
    }
    return nbad;
}

// device counterpart, gpu/westervelt.cu
void compute_nl_kl_ac_gpu(Real w, View<const Real,1> b_chi, View<const Real,1> a_ddchi,
                          View<const int,2> conn, View<Real,2> kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/**
 * @brief host version, see westervelt.hpp
 */
void compute_nl_kl_ac(Real w,
                      View<const Real,1> b_chi,
                      View<const Real,1> a_ddchi,
                      View<const int,2> conn,
                      View<Real,2> kl,
                      bool gpu_mode)
{
    using constants::NGLLEM;
    const int nspec = static_cast<int>(kl.extent(0));
    if(nspec <= 0) return;
    if(gpu_mode) {
        compute_nl_kl_ac_gpu(w, b_chi, a_ddchi, conn, kl);
        return;
    }
    for(int ispec = 0; ispec < nspec; ++ispec) {
    for(int q = 0; q < NGLLEM; ++q) {
        const int inode = conn(ispec, q);
        const Real p = b_chi(inode);
        kl(ispec, q) += w * a_ddchi(inode) * p * p;
    }}
}

} // namespace kernels
} // namespace WaveSem3D
