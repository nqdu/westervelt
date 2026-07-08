#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"

#include "kernels/mxm.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * @brief Compute symmetric strain tensor (Voigt form) at every GLL point.
 *
 * Voigt order: [xx, yy, zz, yz, xz, xy].
 *
 * @param displ   shape (nnode, ncomp), nodal displacements
 * @param jacomat shape (nspec, NDIM, NDIM, NGLLEM),
 *                jacomat(e, a, b, q) = d xi_a / d x_b
 * @param conn    shape (nspec, NGLLEM)
 * @param strain  shape (nspec, 6, NGLLEM)
 * @param pml_grad shape (nspec_abs, NDIM, NDIM, NGLLEM) gradient of shape function in PML, used for computing strain in PML
 * @param ispec_start starting spec index (inclusive)
 * @param nspec_used  number of specs to use
 * @param offset      offset to convert spec index to element index
 * @param offset_pml offset to convert spec index to abs element index for PML
 */
void compute_strain_el(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<Real,3>       strain,
                       View<Real,4>       pml_grad,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml,bool PML)
{
    constexpr int NDIM = constants::NDIM;
    constexpr int NGLL = libgll::NGLL;
    constexpr int NGLLEM = constants::NGLLEM;
    const Real* h = libgll::hprime.data();

    if (nspec_used <= 0) return;

    constexpr int NGLL2 = NGLL * NGLL;

    #pragma omp parallel for
    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ispec_pml = ispec - offset_pml;
        const int ielem = ispec + offset;

        // gather this element's displacement once
        alignas(64) Real u_local[NDIM][NGLLEM];
        for(int q = 0; q < NGLLEM; ++q) {
            const int inode = conn(ispec, q);
            for(int d = 0; d < NDIM; ++d) {
                u_local[d][q] = displ(inode, d);
            }
        }
        const Real* ux = u_local[0];
        const Real* uy = u_local[1];
        const Real* uz = u_local[2];

        for(int q = 0; q < NGLLEM; ++q) {
            const int k   = q / NGLL2;
            const int ij = q - k * NGLL2;
            const int j   = ij / NGLL;
            const int i   = ij - j * NGLL;

            // registers
            Real dudxi[NDIM][NDIM];
            Real J[NDIM][NDIM];

            // fill J
            for(int a = 0; a < NDIM; ++a) {
                for(int n = 0; n < NDIM; ++n) {
                    J[a][n] = jacomat(ielem, a, n, q);
                }
            }

            // compute dudxi and strain at this GLL point
            detail::compute_dudxi<Real>(
                ux, uy, uz, h, i, j, k, dudxi
            );
            auto dot = [&](int m, int n) {
                return dudxi[m][0] * J[0][n]
                    + dudxi[m][1] * J[1][n]
                    + dudxi[m][2] * J[2][n];
            };

            const Real Gxx = dot(0, 0);
            const Real Gyy = dot(1, 1);
            const Real Gzz = dot(2, 2);
            constexpr Real half = static_cast<Real>(0.5);
            const Real Gyx = dot(1, 0);
            const Real Gzx = dot(2, 0);
            const Real Gzy = dot(2, 1);
            Real Gxy = dot(0, 1);
            Real Gxz = dot(0, 2);
            Real Gyz = dot(1, 2);

            if (PML) {
                // save G?? into pml_grad
                pml_grad(ispec_pml, 0, 0, q) = Gxx;
                pml_grad(ispec_pml, 0, 1, q) = Gxy;
                pml_grad(ispec_pml, 0, 2, q) = Gxz;
                pml_grad(ispec_pml, 1, 0, q) = Gyx;
                pml_grad(ispec_pml, 1, 1, q) = Gyy;
                pml_grad(ispec_pml, 1, 2, q) = Gyz;
                pml_grad(ispec_pml, 2, 0, q) = Gzx;
                pml_grad(ispec_pml, 2, 1, q) = Gzy;
                pml_grad(ispec_pml, 2, 2, q) = Gzz;
            }
            Gxy = half * (Gxy + Gyx);
            Gxz = half * (Gxz + Gzx);
            Gyz = half * (Gyz + Gzy);
            strain(ispec, 0, q) = Gxx;
            strain(ispec, 1, q) = Gyy;
            strain(ispec, 2, q) = Gzz;
            strain(ispec, 3, q) = Gyz;
            strain(ispec, 4, q) = Gxz;
            strain(ispec, 5, q) = Gxy;
        }
    }
}

/**
 * @brief compute elastic internal force at GLL points, then scatter to nodes.
 * @tparam ConstitutiveModel Constitutive model type, e.g. IsoLinearElastic
 * @param model constitutive model instance, provides compute_stress() method
 * @param strain shape (nspec, 6, NGLLEM), input strain at GLL points
 * @param jacodet shape (nspec, NGLLEM), jacodet is the jacobian determinant times quadrature weight at GLL points
 * @param jacomat shape (nspec, NDIM, NDIM, NGLLEM), jacomat(e, a, b, q) = d xi_a / d x_b
 * @param conn shape (nspec, NGLLEM), connectivity array mapping elements to nodes
 * @param force shape (nnodes, NDIM), output force array
 * @param ispec_start starting element index
 * @param nspec_used number of elements to use
 * @param offset element index offset
 */
template<typename ConstitutiveModel>
void compute_internal_force_el(
    const ConstitutiveModel& model,
    const View<Real,3> strain,
    const View<Real,2> jacodet,
    const View<Real,4> jacomat,
    const View<int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
{
    constexpr int NDIM = constants::NDIM;
    constexpr int NGLL = libgll::NGLL;
    constexpr int NGLLEM = constants::NGLLEM;
    const Real* __restrict h = libgll::hprime_wgllT.data();
    const Real* __restrict wgll = libgll::wgll_real.data();
    static_assert(NDIM == 3, "compute_strain_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    constexpr int NGLL2 = NGLL * NGLL;

    #pragma omp parallel for
    for(int ispec = ispec_start; ispec < ispec_start + nspec_used; ++ispec) {
        const int ielem = ispec + offset;

        // temp_i accumulator at every GLL point of this element
        Real tempx[NGLLEM] = {}, tempy[NGLLEM] = {}, tempz[NGLLEM] = {};

        // stress (Voigt order) at every GLL point of this element, independent of ic
        Real sxx_a[NGLLEM], syy_a[NGLLEM], szz_a[NGLLEM];
        Real syz_a[NGLLEM], sxz_a[NGLLEM], sxy_a[NGLLEM];
        for(int qp = 0; qp < NGLLEM; ++qp) {
            Real exx = strain(ispec, 0, qp);
            Real eyy = strain(ispec, 1, qp);
            Real ezz = strain(ispec, 2, qp);
            Real eyz = strain(ispec, 3, qp);
            Real exz = strain(ispec, 4, qp);
            Real exy = strain(ispec, 5, qp);

            model.compute_stress(
                ispec, qp,
                exx, eyy, ezz, eyz, exz, exy,
                sxx_a[qp], syy_a[qp], szz_a[qp], syz_a[qp], sxz_a[qp], sxy_a[qp]
            );
        }

        // scratch buffer reused across the NDIM stages below
        Real sh_u[NDIM][NGLLEM];

        for (int ic = 0; ic < NDIM; ++ic) {
            // stage 1: evaluate the stress-times-jacobian contribution at every GLL point
            for(int qp = 0; qp < NGLLEM; ++qp) {
                const Real sxx = sxx_a[qp], syy = syy_a[qp], szz = szz_a[qp];
                const Real syz = syz_a[qp], sxz = sxz_a[qp], sxy = sxy_a[qp];

                const int kp   = qp / NGLL2;
                const int ijp = qp - kp * NGLL2;
                const int jp   = ijp / NGLL;
                const int ip   = ijp - jp * NGLL;

                const Real j0x = jacomat(ielem, ic, 0, qp);
                const Real j0y = jacomat(ielem, ic, 1, qp);
                const Real j0z = jacomat(ielem, ic, 2, qp);

                Real weight = jacodet(ielem, qp);
                if (ic == 0) {
                    weight *= wgll[kp] * wgll[jp];
                } else if (ic == 1) {
                    weight *= wgll[ip] * wgll[kp];
                } else {
                    weight *= wgll[ip] * wgll[jp];
                }

                sh_u[0][qp] = (sxx * j0x + sxy * j0y + sxz * j0z) * weight;
                sh_u[1][qp] = (sxy * j0x + syy * j0y + syz * j0z) * weight;
                sh_u[2][qp] = (sxz * j0x + syz * j0y + szz * j0z) * weight;
            }

            // stage 2: contract with test function gradients to get force contribution at every GLL point
            const Real* ux = sh_u[0];
            const Real* uy = sh_u[1];
            const Real* uz = sh_u[2];
            for(int q = 0; q < NGLLEM; ++q) {
                const int k   = q / NGLL2;
                const int ij = q - k * NGLL2;
                const int j   = ij / NGLL;
                const int i   = ij - j * NGLL;

                Real dx, dy, dz;
                detail::compute_dudxi_single<Real>(
                    ux, uy, uz, h, i, j, k, ic, dx, dy, dz
                );
                tempx[q] += dx;
                tempy[q] += dy;
                tempz[q] += dz;
            }
        }

        // scatter force
        for(int q = 0; q < NGLLEM; ++q) {
            const int k   = q / NGLL2;
            const int ij = q - k * NGLL2;
            const int j   = ij / NGLL;
            const int i   = ij - j * NGLL;
            const int inode = conn(ispec, q);
            bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);

            if(!is_on_edge) {
                force(inode, 0) -= tempx[q];
                force(inode, 1) -= tempy[q];
                force(inode, 2) -= tempz[q];
            }
            else{
                #pragma omp atomic
                force(inode, 0) -= tempx[q];
                #pragma omp atomic
                force(inode, 1) -= tempy[q];
                #pragma omp atomic
                force(inode, 2) -= tempz[q];
            }
        }
    }
}


// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(model) \
    template void compute_internal_force_el<model>( \
        const model& model, \
        const View<Real,3> strain, \
        const View<Real,2> jacodet, \
        const View<Real,4> jacomat, \
        const View<int,2>  conn, \
        View<Real,2>       force, \
        int ispec_start, int nspec_used, int offset);

INSTANTIATE_MODEL(IsoLinearElastic)
INSTANTIATE_MODEL(AnisoLinearElastic)
INSTANTIATE_MODEL(ViscoElastic)


#undef INSTANTIATE_MODEL

} // namespace kernels
} // namespace WaveSem3D
