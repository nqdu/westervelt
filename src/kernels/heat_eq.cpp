#include "constants.hpp"
#include "tensor.hpp"
#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"

namespace WaveSem3D {
namespace kernels {


// Device counterparts of the routines below; the real kernels live in gpu/heat_eq.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.
void compute_forces_heat_gpu(
    View<const Real,1> theta,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    View<const Real,3> k_off,
    int ispec_start, int nspec_used,
    View<Real,1> force)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

namespace {

// The host kernel. HAS_OFF = false is the original diagonal-conductivity code,
// unchanged, so a run without off-diagonal terms is bit-identical to before;
// HAS_OFF = true forms the flux with the full symmetric tensor.
template<bool HAS_OFF>
void compute_forces_heat_host_(
    View<const Real,1> theta,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    View<const Real,3> k_off,
    int ispec_start, int nspec_used,
    View<Real,1> force)
{
    using namespace constants;
    const Real* __restrict hp = libgll::hprime.data();
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();

    // temporary arrays
    alignas(32) Real u[NGLLEM], grad[NDIM][NGLLEM];
    alignas(32) Real tempx[NGLLEM],tempy[NGLLEM],tempz[NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {

        // compute forces for each element
        for(int q = 0; q < NGLLEM; ++q) {
            int inode = conn(ispec,q);
            u[q] = theta[inode];
        }

        // compute gradient of u
        detail::compute_du_3comps(u,hp, tempx, tempy, tempz);

        // some temporary views
        auto jm = ViewFixed<const Real, NDIM, NDIM, NGLLEM>(&jacomat(ispec, 0, 0, 0));

        // apply diffusivity and jacobian to compute force
        for(int q = 0; q < NGLLEM; ++q) {
            Real dudx = tempx[q];
            Real dudy = tempy[q];
            Real dudz = tempz[q];

            Real tx = dudx * jm(0,0,q) + 
                      dudy * jm(1,0,q) + 
                      dudz * jm(2,0,q);
            Real ty = dudx * jm(0,1,q) +
                      dudy * jm(1,1,q) +
                      dudz * jm(2,1,q);
            Real tz = dudx * jm(0,2,q) +
                      dudy * jm(1,2,q) +
                      dudz * jm(2,2,q);

            if constexpr (!HAS_OFF) {
                // compute diffusivity * grad(u)
                Real diffx = k_cond(ispec,0,q) * tx;
                Real diffy = k_cond(ispec,1,q) * ty;
                Real diffz = k_cond(ispec,2,q) * tz;

                // add to temp
                tempx[q] = diffx;
                tempy[q] = diffy;
                tempz[q] = diffz;
            }
            else {
                // full symmetric conductivity, k_off = (kxy, kxz, kyz)
                const Real kxy = k_off(ispec,0,q);
                const Real kxz = k_off(ispec,1,q);
                const Real kyz = k_off(ispec,2,q);
                tempx[q] = k_cond(ispec,0,q) * tx + kxy * ty + kxz * tz;
                tempy[q] = kxy * tx + k_cond(ispec,1,q) * ty + kyz * tz;
                tempz[q] = kxz * tx + kyz * ty + k_cond(ispec,2,q) * tz;
            }
        }

        // compute divergence of diffusivity * grad(u)
        for(int q = 0; q < NGLLEM; ++q) {
            Real J = wgll3D[q] * jacodet(ispec, q);
            Real u0[NDIM] = { tempx[q], tempy[q], tempz[q] };

            for(int a = 0; a < NDIM; ++a) {
                grad[a][q] = J * (u0[0] * jm(a, 0, q) +
                                  u0[1] * jm(a, 1, q) +
                                  u0[2] * jm(a, 2, q));
            }
        }

        // apply hpT 
        detail::compute_dchidxi_single(grad[0],hpT, 0, tempx);
        detail::compute_dchidxi_single(grad[1],hpT, 1, tempy);
        detail::compute_dchidxi_single(grad[2],hpT, 2, tempz);


        // Scatter with a MINUS: what is accumulated is -K_theta*theta, not +K_theta,
        // so the caller can add its heat loads straight on top -- the same convention
        // compute_internal_force_from_displ_ac and the elastic force kernels use. heat.pdf (35)
        // defines K_theta = int (grad N)^T k (grad N) POSITIVE, so this routine
        // returns its negative.
        for(int q = 0; q < NGLLEM; ++q) {
            int inode = conn(ispec, q);
            Real contrib = tempx[q] + tempy[q] + tempz[q];
            force(inode) -= contrib;
        }
    }
}

} // namespace

/**
 * @brief compute the forces for heat equation
 * @param theta perturbation of temperature field (theta = T - T0) shape(ndof)
 * @param conn connectivity, shape(nspec, NGLLEM)
 * @param jacodet jacobian determinant, shape(nspec, NGLLEM)
 * @param jacomat jacobian matrix, shape(nspec, NDIM, NDIM, NGLLEM)
 * @param k_cond conductivity, diagonal (kxx, kyy, kzz), shape(nspec, NDIM, NGLLEM)
 * @param k_off optional off-diagonal conductivity (kxy, kxz, kyz), shape(nspec, 3, NGLLEM),
 *        or an empty view (extent(0) == 0) for a diagonal conductivity
 * @param ispec_start starting index of the elements to compute
 * @param nspec_used number of elements to compute
 * @param force output force, shape(ndof)
 */
void compute_forces_heat(
    View<const Real,1> theta,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    View<const Real,3> k_off,
    int ispec_start, int nspec_used,
    View<Real,1> force,
    bool gpu_mode)

{
    if(gpu_mode) {
        compute_forces_heat_gpu(
            theta, conn, jacodet, jacomat, k_cond, k_off,
            ispec_start, nspec_used,
            force
        );
        return;
    }

    if(k_off.extent(0) == 0) {
        compute_forces_heat_host_<false>(theta, conn, jacodet, jacomat, k_cond, k_off,
                                         ispec_start, nspec_used, force);
    }
    else {
        compute_forces_heat_host_<true>(theta, conn, jacodet, jacomat, k_cond, k_off,
                                        ispec_start, nspec_used, force);
    }
}

} // namespace kernels
} // namespace WaveSem3D
