#include "share/quadrature/libgll.hpp"
#include "kernels/gpu/mxm.cuh"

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

__global__ void compute_forces_heat_kernel(
    View<const Real,1> temperature,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    const Real* __restrict hprime,
    const Real* __restrict hprimeT,
    const Real* __restrict wgll3d,
    View<Real,1> force,
    int ispec_start)
{
    // shared memory buffers for displacements and hprime
    extern __shared__ Real shmem[];
    auto sh_u = ViewFixed<Real,NGLL3PAD>(shmem);
    auto sh_h = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());

    const int ispec = blockIdx.x + ispec_start;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    // fill shared memory with temperature and hprime
    if(q < NGLLEM) {
        sh_u(q) = temperature(inode);

        if(q < NGLL2) {
            const int r = q / NGLL;
            const int s = q % NGLL;
            sh_h(r,s) = hprime[r * NGLL + s];
        }
    }
    else {
        sh_u(q) = Real(0);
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
    tempx = k_cond(ispec,0,q) * tempx;
    tempy = k_cond(ispec,1,q) * tempy;
    tempz = k_cond(ispec,2,q) * tempz;

    // fill into shared memory
    if(q < NGLL2) {
        const int r = q / NGLL;
        const int s = q % NGLL;
        sh_h(r,s) = hprimeT[r * NGLL + s];
    }

    Real out[NDIM];
    Real J = jacodet(ispec,q) * wgll3d[q];
    for(int a = 0; a < NDIM; a ++) {
        if(q < NGLLEM) {
            sh_u(q) = tempx * jacomat(ispec,a,0,q) + 
                      tempy * jacomat(ispec,a,1,q) + 
                      tempz * jacomat(ispec,a,2,q);
        }
        else{
            sh_u(q) = Real(0);
        }
        __syncthreads();

        detail::compute_dchidxi_single(
            sh_u.data_handle(),sh_h.data_handle(),
            i,j,k,a,out[a]
        );

        __syncthreads();
    }

    // write to global memory
    if(q < NGLLEM) {
        const bool is_on_edge = (i == 0 || i == NGLL-1 || j == 0 || j == NGLL-1 || k == 0 || k == NGLL-1);
        tempx = out[0] + out[1] + out[2];
        if(!is_on_edge) {
            force(inode) += tempx;
        }
        else {
            atomicAdd(&force(inode), tempx);
        }
    }
}

} // namespace

void compute_forces_heat_gpu(
    View<const Real,1> temperature,
    View<const int,2> conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,3> k_cond,
    int ispec_start, int nspec_used,
    View<Real,1> force)
{
    if(nspec_used <= 0) return;

    // get stream
    auto stream = (cudaStream_t) gpu::stream_compute;

    // get shared memory size
    size_t shmem_size = (NGLL3PAD + NGLL2) * sizeof(Real);

    // launch kernel
    const int nthreads = NGLL3PAD;
    const int nblocks = nspec_used;
    compute_forces_heat_kernel<<<nblocks,nthreads,shmem_size,stream>>>(
        temperature, conn, jacodet, jacomat, k_cond,
        libgll::d_hprime.data_handle(), 
        libgll::d_hprimeT.data_handle(), 
        libgll::d_wgll_elem.data_handle(),
        force, ispec_start
    );
}

} // namespace kernels
} // namespace WaveSem3D