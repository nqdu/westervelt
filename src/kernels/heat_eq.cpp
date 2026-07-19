#include "constants.hpp"
#include "tensor.hpp"
#include "share/quadrature/libgll.hpp"
#include "kernels/mxm.hpp"

namespace WaveSem3D {
namespace kernels {


void compute_forces_heat_gpu(
    View<const Real,1> temperature,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    int ispec_start, int nspec_used,
    View<Real,1> force)
#ifndef USE_GPU
{}
#else
;
#endif

/**
 * @brief compute the forces for heat equation
 * @param temperature temperature field, shape(ndof)
 * @param conn connectivity, shape(nspec, NGLLEM)
 * @param jacodet jacobian determinant, shape(nspec, NGLLEM)
 * @param jacomat jacobian matrix, shape(nspec, NDIM, NDIM, NGLLEM)
 * @param k_cond conductivity, shape(nspec, NDIM, NGLLEM)
 * @param ispec_start starting index of the elements to compute
 * @param nspec_used number of elements to compute
 * @param force output force, shape(ndof)
 */
void compute_forces_heat(
    View<const Real,1> temperature,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    int ispec_start, int nspec_used,
    View<Real,1> force,
    bool gpu_mode)

{
    if(gpu_mode) {
        compute_forces_heat_gpu(
            temperature, conn, jacodet, jacomat, k_cond,
            ispec_start, nspec_used,
            force
        );
        return;
    }

    using namespace constants;
    const Real* __restrict hp = libgll::hprime.data();
    const Real* __restrict hpT = libgll::hprimeT.data();
    const Real* __restrict wgll3D = libgll::wgll_elem.data();

    // temporary arrays
    alignas(32) Real u[NGLLEM], grad[NDIM][NGLLEM];
    alignas(32) Real temp[NDIM][NGLLEM];

    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {

        // compute forces for each element
        for(int q = 0; q < NGLLEM; ++q) {
            int inode = conn(ispec,q);
            u[q] = temperature[inode];
        }

        // compute gradient of u
        detail::compute_du_3comps(u,hp, temp[0], temp[1], temp[2]);

        // apply diffusivity and jacobian to compute force
        for(int q = 0; q < NGLLEM; ++q) {
            Real dudx = temp[0][q];
            Real dudy = temp[1][q];
            Real dudz = temp[2][q];

            Real tempx = dudx * jacomat(ispec,0,0,q) + 
                         dudy * jacomat(ispec,1,0,q) + 
                         dudz * jacomat(ispec,2,0,q);
            Real tempy = dudx * jacomat(ispec,0,1,q) +
                         dudy * jacomat(ispec,1,1,q) +
                         dudz * jacomat(ispec,2,1,q);
            Real tempz = dudx * jacomat(ispec,0,2,q) +
                         dudy * jacomat(ispec,1,2,q) +
                         dudz * jacomat(ispec,2,2,q);

            // compute diffusivity * grad(u)
            Real diffx = k_cond(ispec,0,q) * tempx;
            Real diffy = k_cond(ispec,1,q) * tempy;
            Real diffz = k_cond(ispec,2,q) * tempz;

            // add to temp
            temp[0][q] = diffx;
            temp[1][q] = diffy;
            temp[2][q] = diffz;
        }

        // compute divergence of diffusivity * grad(u)
        for(int q = 0; q < NGLLEM; ++q) {
            Real J = wgll3D[q] * jacodet(ispec, q);
            Real u0[NDIM] = { temp[0][q], temp[1][q], temp[2][q] };

            for(int a = 0; a < NDIM; ++a) {
                grad[a][q] = J * (u0[0] * jacomat(ispec, a, 0, q) +
                               u0[1] * jacomat(ispec, a, 1, q) +
                               u0[2] * jacomat(ispec, a, 2, q));
            }
        }

        // apply hpT 
        detail::compute_dchidxi_single(grad[0],hpT, 0, temp[0]);
        detail::compute_dchidxi_single(grad[1],hpT, 1, temp[1]);
        detail::compute_dchidxi_single(grad[2],hpT, 2, temp[2]);


        // compute internal force at every GLL point in this element
        for(int q = 0; q < NGLLEM; ++q) {
            int inode = conn(ispec, q);
            Real contrib = temp[0][q] + temp[1][q] + temp[2][q];
            force(inode) += contrib;
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D