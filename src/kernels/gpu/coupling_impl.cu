#include "kernels/coupling_impl.hpp"
#include "constants.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D {
namespace kernels {

using constants::NGLLSF;
using constants::NDIM;
using gpu::NGLL3PAD;

namespace {
/**
 * @brief elastic->acoustic interface coupling: add n.u * jacoSFw into the fluid RHS
 *
 * PML-active faces (face2pml >= 0) additionally update the pml_coupl_xi memory
 * variable (or its RHS, under RK) from the interface displacement before
 * forming the dot product with the PML transform tensors Rsum/Rtrans.
 */
__global__ void add_coupling_forces_el2ac_kernel(
    char SIMU_TYPE, int nfaces,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const int,1> elem_lookup_wd,
    View<const int,2> conn_wd,
    View<const Real,3> jump_wd,
    int offset_el,
    bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> displ,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,4> pml_coupl_xi,
    View<Real,4> pml_coupl_xi_rhs,
    View<Real,3> pml_prev_el,
    View<Real,1> force_ac,
    const bool is_rk)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nfaces * NGLLSF) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);

    const int ig = ibool(ielem, igll3);
    int inode = ig2local_el(ig);

    const int ispec = ielem - offset_el;
    int jump_node = -1;
    if(ispec >= 0 && ispec < static_cast<int>(elem_lookup_wd.extent(0))) {
        const int side = elem_lookup_wd(ispec);
        if(side >= 0) jump_node = conn_wd(side, igll3);
    }
    const Real jacow = jacoSFw(iface, igll2);
    Real n[NDIM], u[NDIM];
    for(int idim = 0; idim < NDIM; idim++) {
        n[idim] = norm(iface, igll2, idim);
        u[idim] = displ(inode, idim);
        if(jump_node >= 0)
            u[idim] += jump_wd(jump_node/NGLLSF, jump_node%NGLLSF, idim);

        if(SIMU_TYPE == 'A') {
            u[idim] = -u[idim];
        }
    }

    Real dotprod = 0.;
    // PML memory-variable coupling applies only to faces inside the absorbing
    // layer (iface1 >= 0). Interior interface faces fall through to the plain
    // coupling below even when PML is globally enabled.
    int iface1 = ENABLE_PML ? face2pml(iface) : -1;
    const int iel_abs = (iface1 >= 0) ? g2abs_map(ielem) : -1;
    if(iface1 >= 0) {
        auto xi_view = ViewFixed<Real,NDIM,NDIM,NGLLSF>(&pml_coupl_xi(iface1, 0, 0, 0));
        if(!is_rk) {
            // update pml_coupl_xi and pml_prev_el
            for(int l = 0; l < NDIM; l++) {
                Real c0 = coefs(iface1, 0, l, igll2);
                Real c1 = coefs(iface1, 1, l, igll2);
                Real c2 = coefs(iface1, 2, l, igll2);
                for(int i = 0; i < NDIM; i++) {
                    Real xi = xi_view(l, i, igll2);
                    Real u_curr = u[i];
                    Real u_prev = pml_prev_el(iface1, i, igll2);
                    xi_view(l, i, igll2) = c0 * xi +
                                            c1 * u_prev +
                                            c2 * u_curr;
                }
            }
            for(int i = 0; i < NDIM; i++) {
                pml_prev_el(iface1, i, igll2) = u[i];
            }
        }
        else {
            // the integrator advances xi itself, so only evaluate
            // d(xi_{li})/dt = -beta_l xi_{li} + u_i
            auto rhs_view = ViewFixed<Real,NDIM,NDIM,NGLLSF>(&pml_coupl_xi_rhs(iface1, 0, 0, 0));
            for(int l = 0; l < NDIM; l++) {
                Real b = coefs(iface1, 0, l, igll2);
                for(int i = 0; i < NDIM; i++) {
                    rhs_view(l, i, igll2) = -b * xi_view(l, i, igll2) + u[i];
                }
            }
        }

#ifndef WSEM_USE_CURVSYS
        for(int i= 0; i < NDIM; i++) {
            dotprod += n[i] * u[i] * Rsum(iel_abs,i,igll3);
            dotprod += n[i] * xi_view(i,i,igll2)* Rtrans(iel_abs,i,igll3);
        }
#else
        auto Rs = ViewFixed<const Real,NDIM,NDIM,NGLL3PAD>(&Rsum(iel_abs, 0, 0));
        auto Rt = ViewFixed<const Real,NDIM,NDIM,NDIM,NGLL3PAD>(&Rtrans(iel_abs, 0, 0));
        for(int i= 0; i < NDIM; i++) {
            for(int j = 0; j < NDIM; j++) {
                dotprod += n[j] * u[i] * Rs(i,j,igll3);
            }
        }
        #pragma unroll
        for(int l = 0; l < NDIM; l++) {
            #pragma unroll
            for(int i= 0; i < NDIM; i++) {
                #pragma unroll
                for(int j = 0; j < NDIM; j++) {
                    dotprod += n[j] * xi_view(l,i,igll2) * Rt(l,i,j,igll3);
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
    atomicAdd(&force_ac(inode_ac), dotprod * jacow);
}


/**
 * @brief acoustic->elastic interface coupling: add -ddchi * n * jacoSFw into the solid force
 *
 * Mirrors add_coupling_forces_el2ac_kernel with the roles of the memory
 * variable swapped: PML-active faces update pml_coupl_zeta (or its RHS, under
 * RK) from ddchi before forming the traction with Rsum/Rtrans.
 */
__global__ void add_coupling_forces_ac2el_kernel(
    char SIMU_TYPE, int nfaces,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const int,1> elem_lookup_wd,
    View<const int,2> conn_wd,
    View<const Real,3> jump_wd,
    int offset_ac,
    bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,1> ddchi,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,3> pml_coupl_zeta,
    View<Real,3> pml_coupl_zeta_rhs,
    View<Real,2> pml_prev_ac,
    View<Real,2> force_el,
    const bool is_rk
)
{
    constexpr int NDIM = constants::NDIM;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nfaces * NGLLSF) return;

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
    const int ispec = ielem - offset_ac;
    if(ispec >= 0 && ispec < static_cast<int>(elem_lookup_wd.extent(0))) {
        const int side = elem_lookup_wd(ispec);
        if(side >= 0) {
            const int jump_node = conn_wd(side, igll3);
            if(jump_node >= 0)
                chi_dotdot += jump_wd(jump_node/NGLLSF, jump_node%NGLLSF, 0);
        }
    }
    if (SIMU_TYPE == 'A') {
        chi_dotdot = -chi_dotdot;
    }

    // PML memory-variable coupling applies only to faces inside the absorbing
    // layer (iface1 >= 0). Interior interface faces fall through to the plain
    // coupling below even when PML is globally enabled.
    int iface1 = ENABLE_PML ? face2pml(iface) : -1;
    const int iel_abs = (iface1 >= 0) ? g2abs_map(ielem) : -1;
    if(iface1 >= 0) {

        if(!is_rk) {
            // update pml_coupl_zeta and pml_prev_ac
            Real ddchi_prev = pml_prev_ac(iface1,igll2);
            for(int l = 0; l  < NDIM; l ++) {
                Real c0 = coefs(iface1,0,l,igll2);
                Real c1 = coefs(iface1,1,l,igll2);
                Real c2 = coefs(iface1,2,l,igll2);
                Real zeta = pml_coupl_zeta(iface1,l,igll2);
                pml_coupl_zeta(iface1,l,igll2) = c0 * zeta +
                                                    c1 * ddchi_prev +
                                                    c2 * chi_dotdot;
            }
            pml_prev_ac(iface1,igll2) = chi_dotdot;
        }
        else {
            // the integrator advances zeta itself, so only evaluate
            // d(zeta_l)/dt = -beta_l zeta_l + chi_dotdot
            for(int l = 0; l  < NDIM; l ++) {
                Real b = coefs(iface1,0,l,igll2);
                pml_coupl_zeta_rhs(iface1,l,igll2) =
                    -b * pml_coupl_zeta(iface1,l,igll2) + chi_dotdot;
            }
        }

#ifndef WSEM_USE_CURVSYS
        for(int i= 0; i < NDIM; i++) {
            force[i] = Rsum(iel_abs,i,igll3) * n[i] * chi_dotdot;
            force[i] += pml_coupl_zeta(iface1,i,igll2) * Rtrans(iel_abs,i,igll3) * n[i];
        }
#else
        for(int i= 0; i < NDIM; i++) {
            force[i] = 0.;
            for(int k = 0; k < NDIM; k++) {
                force[i] += Rsum(iel_abs,i*NDIM+k,igll3) * n[k] * chi_dotdot;
            }

            for(int l = 0; l < NDIM; l++) {
                Real temp = pml_coupl_zeta(iface1,l,igll2);
                for(int k = 0; k < NDIM; k++) {
                    int idx2 = l*NDIM*NDIM + i*NDIM + k;
                    force[i] += temp * Rtrans(iel_abs,idx2,igll3) * n[k];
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
        atomicAdd(&force_el(inode_el, idim), tmp);
    }
}


} // namespace

/** @brief launch add_coupling_forces_el2ac_kernel */
void add_coupling_forces_el2ac_gpu(
    char SIMU_TYPE,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const int,1> elem_lookup_wd,
    View<const int,2> conn_wd,
    View<const Real,3> jump_wd,
    int offset_el,
    bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> displ,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,4> pml_coupl_xi,
    View<Real,4> pml_coupl_xi_rhs,
    View<Real,3> pml_prev_el,
    View<Real,1> force_ac,
    const bool is_rk
)
{
    const int nfaces = faces.extent(0);
    if (nfaces <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    add_coupling_forces_el2ac_kernel<<<gpu::grid_size(nfaces*NGLLSF), gpu::WAVESEM_BLOCK, 0, stream>>>(
        SIMU_TYPE, nfaces, faces, gll_nodes, norm, jacoSFw, ibool,
        ig2local_el, ig2local_ac,
        elem_lookup_wd, conn_wd, jump_wd, offset_el,
        ENABLE_PML, g2abs_map, Rsum, Rtrans, displ,
        face2pml, coefs, pml_coupl_xi, pml_coupl_xi_rhs, pml_prev_el, force_ac, is_rk);
}

/** @brief launch add_coupling_forces_ac2el_kernel */
void add_coupling_forces_ac2el_gpu(
    char SIMU_TYPE,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> ibool,
    View<const int,1> ig2local_el,
    View<const int,1> ig2local_ac,
    View<const int,1> elem_lookup_wd,
    View<const int,2> conn_wd,
    View<const Real,3> jump_wd,
    int offset_ac,
    bool ENABLE_PML,
    View<const int,1> g2abs_map,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,1> ddchi,
    View<const int,1> face2pml,
    View<const Real,4> coefs,
    View<Real,3> pml_coupl_zeta,
    View<Real,3> pml_coupl_zeta_rhs,
    View<Real,2> pml_prev_ac,
    View<Real,2> accel,
    const bool is_rk)
{
    using namespace constants;
    const int nfaces = faces.extent(0);
    if (nfaces <= 0) return;

    const auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    add_coupling_forces_ac2el_kernel<<<gpu::grid_size(nfaces*NGLLSF), gpu::WAVESEM_BLOCK, 0, stream>>>(
        SIMU_TYPE, nfaces, faces, gll_nodes, norm, jacoSFw, ibool,
        ig2local_el, ig2local_ac,
        elem_lookup_wd, conn_wd, jump_wd, offset_ac,
        ENABLE_PML, g2abs_map, Rsum, Rtrans, ddchi,
        face2pml, coefs, pml_coupl_zeta, pml_coupl_zeta_rhs, pml_prev_ac, accel, is_rk);
}

} // namespace kernels
} // namespace WaveSem3D
