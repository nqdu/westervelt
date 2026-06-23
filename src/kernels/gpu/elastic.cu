#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"
#include "kernels/mxm.hpp"
#include "kernels/gpu/common.cuh"
#include "kernels/gpu/gll_device.cuh"

namespace WaveSem3D
{
namespace kernels
{

/**
 * @brief Compute symmetric strain tensor (Voigt form) at every GLL point.
 * One CUDA block handles one element; blockDim.x == gpu::NGLL3PAD threads,
 * of which only the first NGLLEM participate (the rest are padding).
 */
__global__ void compute_strain_el_kernel(
    const View<Real,2> displ,
    const View<Real,4> jacomat,
    const View<int,2>  conn,
    View<Real,3>       strain,
    View<Real,4>       pml_grad,
    int ispec_start, int offset, int offset_pml, bool PML,
    ViewFixed<Real, libgll::NGLL, libgll::NGLL> hprime,
    int NGLLEM, int NGLL, int NGLL2)
{
    constexpr int NDIM = constants::NDIM;

    __shared__ Real sh_u[3][gpu::NGLL3PAD];
    __shared__ Real sh_hp[libgll::NGLL][libgll::NGLL];

    const int ispec = blockIdx.x + ispec_start;
    const int ispec_pml = ispec - offset_pml;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    if (q < NGLLEM) {
        const int inode = conn(ispec, q);
        for (int d = 0; d < NDIM; ++d) {
            sh_u[d][q] = displ(inode, d);
        }
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp[r][c] = hprime(r, c);
    }
    __syncthreads();

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real* ux = sh_u[0];
    const Real* uy = sh_u[1];
    const Real* uz = sh_u[2];
    const Real* h  = &sh_hp[0][0];

    Real dudxi[3][3];
    Real J[3][3];
    for(int a = 0; a < NDIM; ++a) {
        for(int n = 0; n < NDIM; ++n) {
            J[a][n] = jacomat(ielem, a, n, igll3);
        }
    }

    detail::compute_dudxi<Real>(ux, uy, uz, h, i, j, k, dudxi);

    auto dot = [&](int m, int n) {
        return dudxi[m][0] * J[0][n] + dudxi[m][1] * J[1][n] + dudxi[m][2] * J[2][n];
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

    if (PML && q < NGLLEM) {
        pml_grad(ispec_pml, 0, 0, igll3) = Gxx;
        pml_grad(ispec_pml, 0, 1, igll3) = Gxy;
        pml_grad(ispec_pml, 0, 2, igll3) = Gxz;
        pml_grad(ispec_pml, 1, 0, igll3) = Gyx;
        pml_grad(ispec_pml, 1, 1, igll3) = Gyy;
        pml_grad(ispec_pml, 1, 2, igll3) = Gyz;
        pml_grad(ispec_pml, 2, 0, igll3) = Gzx;
        pml_grad(ispec_pml, 2, 1, igll3) = Gzy;
        pml_grad(ispec_pml, 2, 2, igll3) = Gzz;
    }
    Gxy = half * (Gxy + Gyx);
    Gxz = half * (Gxz + Gzx);
    Gyz = half * (Gyz + Gzy);
    if (q < NGLLEM) {
        strain(ispec, 0, igll3) = Gxx;
        strain(ispec, 1, igll3) = Gyy;
        strain(ispec, 2, igll3) = Gzz;
        strain(ispec, 3, igll3) = Gyz;
        strain(ispec, 4, igll3) = Gxz;
        strain(ispec, 5, igll3) = Gxy;
    }
}

void compute_strain_el(const View<Real,2> displ,
                       const View<Real,4> jacomat,
                       const View<int,2>  conn,
                       View<Real,3>       strain,
                       View<Real,4>       pml_grad,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml, bool PML)
{
    constexpr int NGLL = libgll::NGLL;
    constexpr int NGLLEM = constants::NGLLEM;
    constexpr int NGLL2 = NGLL * NGLL;

    if (nspec_used <= 0) return;

    compute_strain_el_kernel<<<nspec_used, gpu::NGLL3PAD>>>(
        displ, jacomat, conn, strain, pml_grad,
        ispec_start, offset, offset_pml, PML,
        gpu::d_hprime, NGLLEM, NGLL, NGLL2);
}

/**
 * @brief Compute elastic internal force at GLL points and scatter to nodes.
 * One block per element; thread q owns GLL point q throughout the kernel and
 * accumulates tempx/tempy/tempz in registers across the three NDIM stages.
 */
template<typename ConstitutiveModel>
__global__ void compute_internal_force_el_kernel(
    const ConstitutiveModel model,
    const View<Real,3> strain,
    const View<Real,2> jacodet,
    const View<Real,4> jacomat,
    const View<int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int offset,
    ViewFixed<Real, libgll::NGLL, libgll::NGLL> hprime_wgllT,
    ViewFixed<Real, constants::NGLLEM> wgll,
    int NGLLEM, int NGLL, int NGLL2)
{
    constexpr int NDIM = constants::NDIM;

    // only the two scratch buffers actually needed (matches the original
    // Kokkos scratch_u / scratch_h layout); the stress components stay in
    // per-thread registers since each thread only ever needs its own GLL
    // point's stress.
    __shared__ Real sh_u[3][gpu::NGLL3PAD];

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    Real exx = strain(ispec, 0, igll3);
    Real eyy = strain(ispec, 1, igll3);
    Real ezz = strain(ispec, 2, igll3);
    Real eyz = strain(ispec, 3, igll3);
    Real exz = strain(ispec, 4, igll3);
    Real exy = strain(ispec, 5, igll3);
    Real sxx, syy, szz, syz, sxz, sxy;

    model.compute_stress(
        ispec, igll3,
        exx, eyy, ezz, eyz, exz, exy,
        sxx, syy, szz, syz, sxz, sxy
    );

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;
    const int inode = conn(ispec, igll3);

    Real tempx = 0, tempy = 0, tempz = 0;

    for (int ic = 0; ic < NDIM; ++ic) {
        const Real j0x = jacomat(ielem, ic, 0, igll3);
        const Real j0y = jacomat(ielem, ic, 1, igll3);
        const Real j0z = jacomat(ielem, ic, 2, igll3);

        Real weight = jacodet(ielem, igll3);
        if (ic == 0) {
            weight *= wgll(k) * wgll(j);
        } else if (ic == 1) {
            weight *= wgll(i) * wgll(k);
        } else {
            weight *= wgll(i) * wgll(j);
        }

        if (q < NGLLEM) {
            sh_u[0][q] = (sxx * j0x + sxy * j0y + sxz * j0z) * weight;
            sh_u[1][q] = (sxy * j0x + syy * j0y + syz * j0z) * weight;
            sh_u[2][q] = (sxz * j0x + syz * j0y + szz * j0z) * weight;
        }
        __syncthreads();

        Real dx, dy, dz;
        detail::compute_dudxi_single<Real>(
            sh_u[0], sh_u[1], sh_u[2], &hprime_wgllT(0, 0), i, j, k, ic, dx, dy, dz
        );
        tempx += dx;
        tempy += dy;
        tempz += dz;

        __syncthreads();
    }

    if (q < NGLLEM) {
        atomicAdd(&force(inode, 0), -tempx);
        atomicAdd(&force(inode, 1), -tempy);
        atomicAdd(&force(inode, 2), -tempz);
    }
}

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
    constexpr int NGLL2 = NGLL * NGLL;
    static_assert(NDIM == 3, "compute_internal_force_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    compute_internal_force_el_kernel<ConstitutiveModel><<<nspec_used, gpu::NGLL3PAD>>>(
        model, strain, jacodet, jacomat, conn, force,
        ispec_start, offset, gpu::d_hprime_wgllT, gpu::d_wgll_elem,
        NGLLEM, NGLL, NGLL2);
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
