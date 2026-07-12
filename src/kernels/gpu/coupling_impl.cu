#include "kernels/coupling_impl.hpp"
#include "constants.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D {
namespace kernels {

__global__ void add_coupling_forces_el2ac_kernel(
    char SIMU_TYPE, int ntotal, int NGLLSF,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const bool,1> is_abs, bool ENABLE_PML,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> displ,
    View<const int,1> face2pml,
    View<const Real,4> pml_coupl_xi,
    View<Real,1> ddchi)
{
    constexpr int NDIM = constants::NDIM;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);

    const int ig = ibool(ielem, igll3);
    int inode = ig2local_el(ig);

    const Real jacow = jacoSFw(iface, igll2);
    Real n[NDIM], u[NDIM];
    for(int idim = 0; idim < NDIM; idim++) {
        n[idim] = norm(iface, igll2, idim);
        u[idim] = displ(inode, idim);

        if(SIMU_TYPE == 'A') {
            u[idim] = -u[idim];
        }
    }

    Real dotprod = 0.;
    if(ENABLE_PML && is_abs(ielem)) {
        int iface1 = face2pml(iface);
#ifndef USE_CURVSYS
        for(int i= 0; i < NDIM; i++) {
            dotprod += n[i] * u[i] * Rsum(ielem,i,igll3);
            dotprod += n[i] * pml_coupl_xi(iface1,i,i,igll2)* Rtrans(ielem,i,igll3);
        }
#else
        for(int i= 0; i < NDIM; i++) {
            for(int j = 0; j < NDIM; j++) {
                dotprod += n[j] * u[i] * Rsum(ielem,i*NDIM+j,igll3);
            }
        }
        for(int l = 0; l < NDIM; l++) {
            for(int i= 0; i < NDIM; i++) {
                for(int j = 0; j < NDIM; j++) {
                    int idx2 = l*NDIM*NDIM + i*NDIM + j;
                    dotprod += n[j] * pml_coupl_xi(iface1,l,i,igll2) * Rtrans(ielem,idx2,igll3);
                }
            }
        }
#endif
    }
    else {
        for(int i= 0; i < NDIM; i++) {
            dotprod += n[i] * u[i];
        }
    }

    int inode_ac = ig2local_ac(ig);
    atomicAdd(&ddchi(inode_ac), dotprod * jacow);
}

void add_coupling_forces_el2ac_gpu(
    char SIMU_TYPE, int nfaces,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const bool,1> is_abs, bool ENABLE_PML,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> displ,
    View<const int,1> face2pml,
    View<const Real,4> pml_coupl_xi,
    View<Real,1> ddchi)
{
    constexpr int NGLLSF = constants::NGLLSF;

    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    add_coupling_forces_el2ac_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        SIMU_TYPE, ntotal, NGLLSF, faces, gll_nodes, norm, jacoSFw, ibool,
        ig2local_el, ig2local_ac, is_abs, ENABLE_PML, Rsum, Rtrans, displ,
        face2pml, pml_coupl_xi, ddchi);
}

__global__ void add_coupling_forces_ac2el_kernel(
    char SIMU_TYPE, int ntotal, int NGLLSF,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const bool,1> is_abs, bool ENABLE_PML,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,1> ddchi,
    View<const int,1> face2pml,
    View<const Real,3> pml_coupl_zeta,
    View<Real,2> accel)
{
    constexpr int NDIM = constants::NDIM;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);

    const Real jacow = jacoSFw(iface, igll2);
    Real n[NDIM], force[NDIM];
    for(int idim = 0; idim < NDIM; idim++) {
        n[idim] = norm(iface, igll2, idim);
    }

    const int ig = ibool(ielem, igll3);
    const int inode_ac = ig2local_ac(ig);

    Real chi_dotdot = ddchi(inode_ac);
    if (SIMU_TYPE == 'A') {
        chi_dotdot = -chi_dotdot;
    }

    if(ENABLE_PML && is_abs(ielem)) {
        int iface1 = face2pml(iface);
#ifndef USE_CURVSYS
        for(int i= 0; i < NDIM; i++) {
            force[i] = Rsum(ielem,i,igll3) * n[i] * chi_dotdot;
            force[i] += pml_coupl_zeta(iface1,i,igll2) * Rtrans(ielem,i,igll3);
        }
#else
        for(int i= 0; i < NDIM; i++) {
            force[i] = 0.;
            for(int k = 0; k < NDIM; k++) {
                force[i] += Rsum(ielem,i*NDIM+k,igll3) * n[k] * chi_dotdot;
            }

            for(int l = 0; l < NDIM; l++) {
                Real temp = pml_coupl_zeta(iface1,l,igll2);
                for(int k = 0; k < NDIM; k++) {
                    int idx2 = l*NDIM*NDIM + i*NDIM + k;
                    force[i] += temp * Rtrans(ielem,idx2,igll3) * n[k];
                }
            }
        }
#endif
    }
    else {
        for(int i= 0; i < NDIM; i++) {
            force[i] = chi_dotdot * n[i];
        }
    }

    const int inode_el = ig2local_el(ig);
    for(int idim = 0; idim < NDIM; idim++) {
        Real tmp =  - force[idim] * jacow;
        atomicAdd(&accel(inode_el, idim), tmp);
    }
}

void add_coupling_forces_ac2el_gpu(
    char SIMU_TYPE, int nfaces,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const bool,1> is_abs, bool ENABLE_PML,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,1> ddchi,
    View<const int,1> face2pml,
    View<const Real,3> pml_coupl_zeta,
    View<Real,2> accel)
{
    using namespace constants;

    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    add_coupling_forces_ac2el_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        SIMU_TYPE, ntotal, NGLLSF, faces, gll_nodes, norm, jacoSFw, ibool,
        ig2local_el, ig2local_ac, is_abs, ENABLE_PML, Rsum, Rtrans, ddchi,
        face2pml, pml_coupl_zeta, accel);
}

__global__ void update_memory_variables_coupling_ac_kernel(
    int ntotal, int NGLLSF,
    View<const Real,4> coefs,
    View<Real,2> pml_ddchi,
    View<Real,2> pml_ddchi_prev,
    View<Real,3> pml_coupl_xi)
{
    constexpr int NDIM = constants::NDIM;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface1 = idx / NGLLSF;
    const int igll2 = idx - iface1 * NGLLSF;

    Real ddchi = pml_ddchi(iface1,igll2);
    Real ddchi_prev = pml_ddchi_prev(iface1,igll2);
    for(int l = 0; l  < NDIM; l ++) {
       pml_coupl_xi(iface1,l,igll2) = coefs(iface1,0,l,igll2) * pml_coupl_xi(iface1,l,igll2) +
                                      coefs(iface1,1,l,igll2) * ddchi_prev +
                                      coefs(iface1,2,l,igll2) * ddchi;
    }
    pml_ddchi_prev(iface1,igll2) = ddchi;
}

void update_memory_variables_coupling_ac_gpu(
    int nfaces_pml,
    View<const Real,4> coefs,
    View<Real,2> pml_ddchi,
    View<Real,2> pml_ddchi_prev,
    View<Real,3> pml_coupl_xi)
{
    using namespace constants;

    const int ntotal = nfaces_pml * NGLLSF;
    if (ntotal <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    update_memory_variables_coupling_ac_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        ntotal, NGLLSF, coefs, pml_ddchi, pml_ddchi_prev, pml_coupl_xi);
}

__global__ void update_memory_variables_coupling_el_kernel(
    int ntotal, int NGLLSF,
    View<const Real,4> coefs,
    View<Real,3> pml_displ,
    View<Real,3> pml_displ_prev,
    View<Real,4> pml_coupl_zeta)
{
    constexpr int NDIM = constants::NDIM;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntotal) return;

    const int iface1 = idx / NGLLSF;
    const int igll2 = idx - iface1 * NGLLSF;

    for(int l = 0; l  < NDIM; l ++) {
        for(int i = 0; i < NDIM; i++) {
            Real u = pml_coupl_zeta(iface1,l,i,igll2);
            Real u_prev = pml_displ_prev(iface1, i, igll2);
            Real u_curr = pml_displ(iface1, i, igll2);
            pml_coupl_zeta(iface1,l,i,igll2) = coefs(iface1,0,l,igll2) * u +
                                          coefs(iface1,1,l,igll2) * u_prev +
                                          coefs(iface1,2,l,igll2) * u_curr;
        }

        pml_displ_prev(iface1, l, igll2) = pml_displ(iface1, l, igll2);
    }
}

void update_memory_variables_coupling_el_gpu(
    int nfaces_pml,
    View<const Real,4> coefs,
    View<Real,3> pml_displ,
    View<Real,3> pml_displ_prev,
    View<Real,4> pml_coupl_zeta)
{
    using namespace constants;

    const int ntotal = nfaces_pml * NGLLSF;
    if (ntotal <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    update_memory_variables_coupling_el_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK, 0, stream>>>(
        ntotal, NGLLSF, coefs, pml_displ, pml_displ_prev, pml_coupl_zeta);
}

} // namespace kernels
} // namespace WaveSem3D
