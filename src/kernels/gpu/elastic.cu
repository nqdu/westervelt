#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"
#include "kernels/gpu/mxm.cuh"
#include "kernels/constituitive.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
using gpu::NGLL3PAD;
using constants::NGLLSF;

/**
 * @brief Compute symmetric strain tensor (Voigt form) at every GLL point.
 * One CUDA block handles one element; blockDim.x == gpu::NGLL3PAD threads,
 * of which only the first NGLLEM participate (the rest are padding).
 */
__global__ void compute_strain_el_kernel(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3>       strain,
    View<Real,4>       pml_grad,
    int ispec_start,int offset, int offset_pml,bool PML,
    const Real* __restrict hprime)
{
    // shared memory buffers for displacements and hprime
    extern __shared__ Real shmem[];
    auto sh_u = ViewFixed<Real, 3, NGLL3PAD>(shmem);
    auto sh_hp = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());
    constexpr int NGLL2 = NGLL * NGLL;

    const int ispec = blockIdx.x + ispec_start;
    const int ispec_pml = ispec - offset_pml;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ielem) >= 0;

    // fill shared memory with displacements at every GLL point of this element
    if (q < NGLLEM) {
        const int inode = conn(ispec, q);
        for (int d = 0; d < NDIM; ++d) {
            sh_u(d,q) = displ(inode, d);
        }

        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ielem);
            const int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                for(int d = 0; d < NDIM; ++d) {
                    sh_u(d,q) += displ_wd(ispec_wd, igll2, d);
                }
            }
        }
    }
    else {
        for (int d = 0; d < NDIM; ++d) {
            sh_u(d,q) = 0;
        }
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp(r,c) = hprime[r * NGLL + c];
    }
    __syncthreads();

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real* ux = &sh_u(0,0);
    const Real* uy = &sh_u(1,0);
    const Real* uz = &sh_u(2,0);
    const Real* h  = &sh_hp(0,0);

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

void compute_strain_el_gpu(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const int,1> elem_look_up_wd,
                       View<const int,2> conn_wd,
                       View<const Real,3> displ_wd,
                       View<Real,3>       strain,
                       View<Real,4>       pml_grad,
                       int ispec_start, int nspec_used, 
                       int offset, int offset_pml,bool PML)
{

    if (nspec_used <= 0) return;

    auto stream = (cudaStream_t)(gpu::stream_compute);


    // compute bytes of shared memory needed for sh_u[3][NGLL3PAD] + sh_hp[NGLL][NGLL]
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    compute_strain_el_kernel<<<nspec_used, NGLL3PAD, shmem_bytes, stream>>>(
        displ, jacomat, conn, 
        elem_look_up_wd, conn_wd, displ_wd, 
        strain, pml_grad,
        ispec_start, offset, offset_pml, PML,
        libgll::d_hprime.data_handle()
    );
}

/**
 * @brief Compute elastic internal force at GLL points and scatter to nodes.
 * One block per element; thread q owns GLL point q throughout the kernel and
 * accumulates tempx/tempy/tempz in registers across the three NDIM stages.
 */
template<typename ConstitutiveModel>
__global__ void compute_internal_force_el_kernel(
    ConstitutiveModel model, // by value: a __global__ reference param would pass a host address
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int offset,
    const Real* __restrict hprime_wgllT,
    const Real* __restrict wgll
)
{
    // only the two scratch buffers actually needed (matches the original
    // Kokkos scratch_u / scratch_h layout); the stress components stay in
    // per-thread registers since each thread only ever needs its own GLL
    // point's stress.
    extern __shared__ Real shmem[];
    auto sh_u = ViewFixed<Real, 3, NGLL3PAD>(shmem);
    auto sh_hp = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());
    constexpr int NGLL2 = NGLL * NGLL;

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

    // fill sh_hp with hprime_wgllT for this element
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp(r,c) = hprime_wgllT[r * NGLL + c];
    }

    Real tempx = 0, tempy = 0, tempz = 0;

    for (int ic = 0; ic < NDIM; ++ic) {
        const Real j0x = jacomat(ielem, ic, 0, igll3);
        const Real j0y = jacomat(ielem, ic, 1, igll3);
        const Real j0z = jacomat(ielem, ic, 2, igll3);

        Real weight = jacodet(ielem, igll3);
        if (ic == 0) {
            weight *= wgll[k] * wgll[j];
        } else if (ic == 1) {
            weight *= wgll[i] * wgll[k];
        } else {
            weight *= wgll[i] * wgll[j];
        }

        if (q < NGLLEM) {
            sh_u(0,q) = (sxx * j0x + sxy * j0y + sxz * j0z) * weight;
            sh_u(1,q) = (sxy * j0x + syy * j0y + syz * j0z) * weight;
            sh_u(2,q) = (sxz * j0x + syz * j0y + szz * j0z) * weight;
        }
        __syncthreads();

        Real dx, dy, dz;
        detail::compute_dudxi_single<Real>(
            &sh_u(0,0), &sh_u(1,0), &sh_u(2,0), sh_hp.data_handle(), i, j, k, ic, dx, dy, dz
        );
        tempx += dx;
        tempy += dy;
        tempz += dz;

        __syncthreads();
    }

    if (q < NGLLEM) {
        bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);

        if(is_on_edge) {
            // if this GLL point is on the edge of the element, we need to use
            // atomicAdd to avoid race conditions with neighboring elements
            atomicAdd(&force(inode, 0), -tempx);
            atomicAdd(&force(inode, 1), -tempy);
            atomicAdd(&force(inode, 2), -tempz);
        }
        else {
            // if this GLL point is not on the edge of the element, we can safely
            // write to the force array without atomic operations
            force(inode, 0) -= tempx;
            force(inode, 1) -= tempy;
            force(inode, 2) -= tempz;
        }
    }
}

template<typename ConstitutiveModel>
void compute_internal_force_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
{
    static_assert(NDIM == 3, "compute_internal_force_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    auto stream = (cudaStream_t)(gpu::stream_compute);

    size_t shmem_bytes = 3 * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    compute_internal_force_el_kernel<ConstitutiveModel><<<nspec_used, NGLL3PAD,shmem_bytes,stream>>>(
        model, strain, jacodet, jacomat, conn, force,
        ispec_start, offset, 
        libgll::d_hprime_wgllT.data_handle(),
        libgll::d_wgll.data_handle() // 1-D GLL weights wgll[i/j/k]; NOT the per-point d_wgll_elem products
    );
}

// Instantiations for all constitutive models we use in the code. Add more as needed.
#define INSTANTIATE_MODEL(M) \
    template void compute_internal_force_el_gpu<M>( \
    const M& model, \
    View<const Real,3> strain, \
    View<const Real,2> jacodet, \
    View<const Real,4> jacomat, \
    View<const int,2>  conn, \
    View<Real,2>       force, \
    int ispec_start, int nspec_used, int offset);

INSTANTIATE_MODEL(IsoLinearElastic)
INSTANTIATE_MODEL(AnisoLinearElastic)
INSTANTIATE_MODEL(ViscoElastic)

#undef INSTANTIATE_MODEL

} // namespace kernels
} // namespace WaveSem3D
