#include "kernels/frechet_heat.hpp"

#include "constants.hpp"
#include "kernels/mxm.hpp"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D {
namespace kernels {

// Device counterparts, in gpu/frechet_heat.cu; no-op host stubs without
// WSEM_USE_GPU so the dispatch below can call them unconditionally.
void compute_heat_kl_gpu(
    Real w, View<const Real,1> b_theta, View<const Real,1> a_theta,
    View<const Real,1> a_rate, View<const int,2> conn, View<const Real,4> jacomat,
    View<const Real,2> cvxrho, View<const Real,3> kappa_T,
    int ielem_start, int nelem, View<Real,2> h_kl, View<Real,3> k_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_thermo_solid_kl_gpu(
    Real w, View<const Real,3> b_strain, View<const Real,3> a_strain,
    View<const Real,1> b_theta, View<const Real,1> a_rate, View<const int,2> conn_theta,
    View<const Real,2> kappa, View<const Real,2> alpha_T, Real T0,
    int nspec, int offset, View<Real,2> alpha_kl, View<Real,2> kappa_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_thermo_fluid_kl_gpu(
    Real w, View<const Real,1> b_ddchi, View<const Real,1> a_chi, View<const int,2> conn_chi,
    View<const Real,1> b_theta, View<const Real,1> a_rate, View<const int,2> conn_theta,
    View<const Real,2> kappa, View<const Real,2> alpha_T, Real T0,
    int nspec, int offset, View<Real,2> alpha_kl, View<Real,2> kappa_kl)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif


/**
 * @brief K_h = -h theta eta. and K_k_d = -k_d d_d(theta) d_d(E), see the header
 *
 * eta = -E (the adjoint marches p~ = -p^dagger) and eta. = E., hence the signs.
 * The gradients are the physical ones, through jacomat, as the conduction kernel
 * forms them (heat_eq.cpp), so K_k_d refers to the same components k_d.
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
    bool gpu_mode)
{
    if(nelem <= 0) return;
    if(gpu_mode) {
        compute_heat_kl_gpu(w, b_theta, a_theta, a_rate, conn, jacomat, cvxrho, kappa_T,
                            ielem_start, nelem, h_kl, k_kl);
        return;
    }

    using namespace constants;
    const Real* __restrict hp = libgll::hprime.data();

    alignas(32) Real u[NGLLEM];
    alignas(32) Real bx[NGLLEM], by[NGLLEM], bz[NGLLEM];
    alignas(32) Real ax[NGLLEM], ay[NGLLEM], az[NGLLEM];

    for(int ielem = ielem_start; ielem < ielem_start + nelem; ++ielem) {
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ielem, 0, 0, 0));

        for(int q = 0; q < NGLLEM; ++q) u[q] = b_theta(conn(ielem, q));
        detail::compute_du_3comps(u, hp, bx, by, bz);
        for(int q = 0; q < NGLLEM; ++q) u[q] = a_theta(conn(ielem, q));
        detail::compute_du_3comps(u, hp, ax, ay, az);

        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ielem, q);
            h_kl(ielem, q) += -w * cvxrho(ielem, q) * b_theta(inode) * a_rate(inode);

            for(int d = 0; d < NDIM; ++d) {
                const Real gb = bx[q] * jm(0,d,q) + by[q] * jm(1,d,q) + bz[q] * jm(2,d,q);
                const Real ga = ax[q] * jm(0,d,q) + ay[q] * jm(1,d,q) + az[q] * jm(2,d,q);
                k_kl(ielem, d, q) += -w * kappa_T(ielem, d, q) * gb * ga;
            }
        }
    }
}

/**
 * @brief solid gamma (theta div(Lambda) - T0 E. div(u)), see the header
 *
 * lambda = -Lambda turns -theta div(lambda) into +theta div(Lambda).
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
    bool gpu_mode)
{
    if(nspec <= 0) return;
    if(gpu_mode) {
        compute_thermo_solid_kl_gpu(w, b_strain, a_strain, b_theta, a_rate, conn_theta,
                                    kappa, alpha_T, T0, nspec, offset, alpha_kl, kappa_kl);
        return;
    }

    using constants::NGLLEM;
    for(int ispec = 0; ispec < nspec; ++ispec) {
        const int ielem = ispec + offset;
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn_theta(ielem, q);
            const Real b_div = b_strain(ispec,0,q) + b_strain(ispec,1,q) + b_strain(ispec,2,q);
            const Real a_div = a_strain(ispec,0,q) + a_strain(ispec,1,q) + a_strain(ispec,2,q);
            const Real gamma = 3 * kappa(ispec, q) * alpha_T(ielem, q);
            const Real K = w * gamma * (b_theta(inode) * a_div - T0 * a_rate(inode) * b_div);
            alpha_kl(ielem, q) += K;
            kappa_kl(ispec, q) += K;
        }
    }
}

/**
 * @brief fluid K_alpha and the thermal part of K_kappa, see the header
 *
 * With mu = -M and gamma/kappa = 3 alpha:
 *     K_alpha = -3 alpha theta M - 3 alpha T0 (2 gamma theta + chi..) E.,
 *     K_kappa(thermal) = -(gamma^2 T0/kappa) theta E. = -9 alpha^2 kappa T0 theta E..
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
    bool gpu_mode)
{
    if(nspec <= 0) return;
    if(gpu_mode) {
        compute_thermo_fluid_kl_gpu(w, b_ddchi, a_chi, conn_chi, b_theta, a_rate, conn_theta,
                                    kappa, alpha_T, T0, nspec, offset, alpha_kl, kappa_kl);
        return;
    }

    using constants::NGLLEM;
    for(int ispec = 0; ispec < nspec; ++ispec) {
        const int ielem = ispec + offset;
        for(int q = 0; q < NGLLEM; ++q) {
            const int ix = conn_chi(ispec, q), it = conn_theta(ielem, q);
            const Real a = alpha_T(ielem, q), k = kappa(ispec, q);
            const Real gamma = 3 * k * a;
            const Real th = b_theta(it), rate = a_rate(it);
            alpha_kl(ielem, q) += w * (-3 * a * th * a_chi(ix)
                                       - 3 * a * T0 * (2 * gamma * th + b_ddchi(ix)) * rate);
            // the acoustic kappa array holds -K
            kappa_kl(ispec, q) += w * 9 * a * a * k * T0 * th * rate;
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D
