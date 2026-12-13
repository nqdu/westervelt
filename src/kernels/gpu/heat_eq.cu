#include "share/quadrature/libgll.hpp"
#include "kernels/gpu/mxm.cuh"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
using gpu::NGLL3PAD;
constexpr int NGLL2 = NGLL * NGLL;

namespace {

/**
 * @brief one block per element: -div(k_cond * grad(temperature)) * jacodet * wgll3d
 *
 * One thread per (padded) GLL point. Stages the element's temperature and both
 * derivative tables into shared memory, forms the reference-frame gradient,
 * rotates and scales it by the conductivity tensor and Jacobian, then
 * contracts back to the physical gradient and accumulates -div(...) into
 * force. Nodes on the element boundary use atomicAdd since they are shared
 * with other elements' blocks; interior nodes write directly.
 *
 * HAS_OFF = false is the original diagonal-conductivity kernel, unchanged;
 * HAS_OFF = true also applies the off-diagonal conductivity k_off = (kxy, kxz,
 * kyz), shape(nspec,3,NGLL3PAD), i.e. the full symmetric tensor.
 */
template<bool HAS_OFF>
__global__ void compute_forces_heat_kernel(
    View<const Real,1> temperature,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    View<const Real,3> k_off,
    const Real* __restrict hprime,
    const Real* __restrict hprimeT,
    const Real* __restrict wgll3d,
    View<Real,1> force,
    int ispec_start)
{
    // Shared buffers for the temperature and BOTH derivative tables.
    //
    // hprime and hprimeT get a buffer each rather than sharing one: overwriting a
    // single table in place would race with the threads still reading it out of
    // the gradient stage, and there is no cheap way to order that without an
    // extra barrier per element.
    extern __shared__ Real shmem[];
    auto sh_u  = ViewFixed<Real,NGLL3PAD>(shmem);
    auto sh_h  = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());
    auto sh_hT = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size() + sh_h.size());

    const int ispec = blockIdx.x + ispec_start;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    // fill shared memory with temperature and both derivative tables
    if(q < NGLLEM) {
        sh_u(q) = temperature(inode);
    }
    else {
        sh_u(q) = Real(0);
    }
    if(q < NGLL2) {
        const int r = q / NGLL;
        const int s = q % NGLL;
        sh_h(r,s)  = hprime[r * NGLL + s];
        sh_hT(r,s) = hprimeT[r * NGLL + s];
    }
    __syncthreads();

    // compute gradient of temperature
    Real dudx,dudy,dudz;
    detail::compute_dchidxi_single(
        sh_u.data_handle(),sh_h.data_handle(),
        i,j,k,0,dudx
    );
    detail::compute_dchidxi_single(
        sh_u.data_handle(),sh_h.data_handle(),
        i,j,k,1,dudy
    );
    detail::compute_dchidxi_single(
        sh_u.data_handle(),sh_h.data_handle(),
        i,j,k,2,dudz
    );

    // multiply by jacobian and conductivity
    Real tempx = dudx * jacomat(ispec,0,0,q) + 
                 dudy * jacomat(ispec,1,0,q) + 
                 dudz * jacomat(ispec,2,0,q);
    Real tempy = dudx * jacomat(ispec,0,1,q) +
                 dudy * jacomat(ispec,1,1,q) +
                 dudz * jacomat(ispec,2,1,q);
    Real tempz = dudx * jacomat(ispec,0,2,q) +
                 dudy * jacomat(ispec,1,2,q) +
                 dudz * jacomat(ispec,2,2,q);
    if constexpr (!HAS_OFF) {
        tempx = k_cond(ispec,0,q) * tempx;
        tempy = k_cond(ispec,1,q) * tempy;
        tempz = k_cond(ispec,2,q) * tempz;
    }
    else {
        const Real gx = tempx, gy = tempy, gz = tempz;
        const Real kxy = k_off(ispec,0,q);
        const Real kxz = k_off(ispec,1,q);
        const Real kyz = k_off(ispec,2,q);
        tempx = k_cond(ispec,0,q) * gx + kxy * gy + kxz * gz;
        tempy = kxy * gx + k_cond(ispec,1,q) * gy + kyz * gz;
        tempz = kxz * gx + kyz * gy + k_cond(ispec,2,q) * gz;
    }

    Real out[NDIM];
    Real J = jacodet(ispec,q) * wgll3d[igll3];
    for(int a = 0; a < NDIM; a ++) {
        // barrier BEFORE the write: on a = 0 it orders the overwrite of sh_u
        // against the gradient reads above, and on later passes against the
        // previous pass's reads
        __syncthreads();
        if(q < NGLLEM) {
            sh_u(q) = J * (tempx * jacomat(ispec,a,0,q) +
                           tempy * jacomat(ispec,a,1,q) +
                           tempz * jacomat(ispec,a,2,q));
        }
        else{
            sh_u(q) = Real(0);
        }
        __syncthreads();

        detail::compute_dchidxi_single(
            sh_u.data_handle(),sh_hT.data_handle(),
            i,j,k,a,out[a]
        );
    }

    // write to global memory
    if(q < NGLLEM) {
        const bool is_on_edge = (i == 0 || i == NGLL-1 || j == 0 || j == NGLL-1 || k == 0 || k == NGLL-1);
        // minus: this returns -K_theta*theta, see the host kernel
        tempx = -(out[0] + out[1] + out[2]);
        if(!is_on_edge) {
            force(inode) += tempx;
        }
        else {
            atomicAdd(&force(inode), tempx);
        }
    }
}

} // namespace

/** @brief launch compute_forces_heat_kernel over elements [ispec_start, ispec_start+nspec_used) */
void compute_forces_heat_gpu(
    View<const Real,1> temperature,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    View<const Real,3> k_off,
    int ispec_start, int nspec_used,
    View<Real,1> force)
{
    if(nspec_used <= 0) return;

    // get stream
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    // get shared memory size
    size_t shmem_size = (NGLL3PAD + 2 * NGLL2) * sizeof(Real);

    // launch kernel
    const int nthreads = NGLL3PAD;
    const int nblocks = nspec_used;
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated runtime call.
    if (nblocks <= 0) return;

    // an empty k_off is a diagonal conductivity: the original kernel
    if(k_off.extent(0) == 0) {
        compute_forces_heat_kernel<false><<<nblocks,nthreads,shmem_size,stream>>>(
            temperature, conn, jacodet, jacomat, k_cond, k_off,
            libgll::d_hprime.data_handle(), 
            libgll::d_hprimeT.data_handle(), 
            libgll::d_wgll_elem.data_handle(),
            force, ispec_start
        );
    }
    else {
        compute_forces_heat_kernel<true><<<nblocks,nthreads,shmem_size,stream>>>(
            temperature, conn, jacodet, jacomat, k_cond, k_off,
            libgll::d_hprime.data_handle(), 
            libgll::d_hprimeT.data_handle(), 
            libgll::d_wgll_elem.data_handle(),
            force, ispec_start
        );
    }
}

} // namespace kernels
} // namespace WaveSem3D
