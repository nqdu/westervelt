// Metal counterpart of kernels/gpu/coupling_impl.cu (gpu-portability plan 4.10):
// the MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal
// launchers (C++ compiler, -x c++), line for line with the CUDA ones.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

// GLL points of an element face (constants::NGLLSF)
constant constexpr int NGLLSF = NGLL2;

/// params of add_coupling_forces_el2ac_kernel, in launcher order
struct coupling_el2ac_params {
    int SIMU_TYPE, nfaces;
    uint faces_e0;
    uint gll_nodes_e0, gll_nodes_e1;
    uint norm_e0, norm_e1, norm_e2;
    uint jacoSFw_e0, jacoSFw_e1;
    uint ibool_e0, ibool_e1;
    uint ig2local_el_e0;
    uint ig2local_ac_e0;
    uint elem_lookup_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint jump_wd_e0, jump_wd_e1, jump_wd_e2;
    int offset_el;
    int ENABLE_PML;
    uint g2abs_map_e0;
    uint Rsum_e0, Rsum_e1, Rsum_e2;
    uint Rtrans_e0, Rtrans_e1, Rtrans_e2;
    uint displ_e0, displ_e1;
    uint face2pml_e0;
    uint coefs_e0, coefs_e1, coefs_e2, coefs_e3;
    uint pml_coupl_xi_e0, pml_coupl_xi_e1, pml_coupl_xi_e2, pml_coupl_xi_e3;
    uint pml_coupl_xi_rhs_e0, pml_coupl_xi_rhs_e1, pml_coupl_xi_rhs_e2, pml_coupl_xi_rhs_e3;
    uint pml_prev_el_e0, pml_prev_el_e1, pml_prev_el_e2;
    uint force_ac_e0;
    int is_rk;
};

/**
 * @brief elastic->acoustic interface coupling: add n.u * jacoSFw into the fluid RHS
 *
 * PML-active faces (face2pml >= 0) additionally update the pml_coupl_xi memory
 * variable (or its RHS, under RK) from the interface displacement before
 * forming the dot product with the PML transform tensors Rsum/Rtrans.
 */
[[kernel]] void add_coupling_forces_el2ac_kernel(
    device const int   *faces_p            [[buffer(0)]],
    device const int   *gll_nodes_p        [[buffer(1)]],
    device const float *norm_p             [[buffer(2)]],
    device const float *jacoSFw_p          [[buffer(3)]],
    device const int   *ibool_p            [[buffer(4)]],
    device const int   *ig2local_el_p      [[buffer(5)]],
    device const int   *ig2local_ac_p      [[buffer(6)]],
    device const int   *elem_lookup_wd_p   [[buffer(7)]],
    device const int   *conn_wd_p          [[buffer(8)]],
    device const float *jump_wd_p          [[buffer(9)]],
    device const int   *g2abs_map_p        [[buffer(10)]],
    device const float *Rsum_p             [[buffer(11)]],
    device const float *Rtrans_p           [[buffer(12)]],
    device const float *displ_p            [[buffer(13)]],
    device const int   *face2pml_p         [[buffer(14)]],
    device const float *coefs_p            [[buffer(15)]],
    device float       *pml_coupl_xi_p     [[buffer(16)]],
    device float       *pml_coupl_xi_rhs_p [[buffer(17)]],
    device float       *pml_prev_el_p      [[buffer(18)]],
    device float       *force_ac_p         [[buffer(19)]],
    constant coupling_el2ac_params &p      [[buffer(20)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device const int *faces = faces_p;
    device const int *gll_nodes = gll_nodes_p;
    const uint gll_nodes_e1 = p.gll_nodes_e1;
    device const float *norm = norm_p;
    const uint norm_e1 = p.norm_e1, norm_e2 = p.norm_e2;
    device const float *jacoSFw = jacoSFw_p;
    const uint jacoSFw_e1 = p.jacoSFw_e1;
    device const int *ibool = ibool_p;
    const uint ibool_e1 = p.ibool_e1;
    device const int *ig2local_el = ig2local_el_p;
    device const int *ig2local_ac = ig2local_ac_p;
    device const int *elem_lookup_wd = elem_lookup_wd_p;
    const uint elem_lookup_wd_e0 = p.elem_lookup_wd_e0;
    device const int *conn_wd = conn_wd_p;
    const uint conn_wd_e1 = p.conn_wd_e1;
    device const float *jump_wd = jump_wd_p;
    const uint jump_wd_e1 = p.jump_wd_e1, jump_wd_e2 = p.jump_wd_e2;
    device const int *g2abs_map = g2abs_map_p;
    device const float *Rsum = Rsum_p;
    const uint Rsum_e1 = p.Rsum_e1, Rsum_e2 = p.Rsum_e2;
    device const float *Rtrans = Rtrans_p;
    const uint Rtrans_e1 = p.Rtrans_e1, Rtrans_e2 = p.Rtrans_e2;
    device const float *displ = displ_p;
    const uint displ_e1 = p.displ_e1;
    device const int *face2pml = face2pml_p;
    device const float *coefs = coefs_p;
    const uint coefs_e1 = p.coefs_e1, coefs_e2 = p.coefs_e2, coefs_e3 = p.coefs_e3;
    device float *pml_coupl_xi = pml_coupl_xi_p;
    const uint pml_coupl_xi_e1 = p.pml_coupl_xi_e1, pml_coupl_xi_e2 = p.pml_coupl_xi_e2, pml_coupl_xi_e3 = p.pml_coupl_xi_e3;
    device float *pml_coupl_xi_rhs = pml_coupl_xi_rhs_p;
    const uint pml_coupl_xi_rhs_e1 = p.pml_coupl_xi_rhs_e1, pml_coupl_xi_rhs_e2 = p.pml_coupl_xi_rhs_e2, pml_coupl_xi_rhs_e3 = p.pml_coupl_xi_rhs_e3;
    device float *pml_prev_el = pml_prev_el_p;
    const uint pml_prev_el_e1 = p.pml_prev_el_e1, pml_prev_el_e2 = p.pml_prev_el_e2;
    device float *force_ac = force_ac_p;

    const int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= p.nfaces * NGLLSF) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem = faces[iface];
    const int igll3 = gll_nodes[iface * gll_nodes_e1 + igll2];

    const int ig = ibool[ielem * ibool_e1 + igll3];
    int inode = ig2local_el[ig];

    const int ispec = ielem - p.offset_el;
    int jump_node = -1;
    if(ispec >= 0 && ispec < static_cast<int>(elem_lookup_wd_e0)) {
        const int side = elem_lookup_wd[ispec];
        if(side >= 0) jump_node = conn_wd[side * conn_wd_e1 + igll3];
    }
    const float jacow = jacoSFw[iface * jacoSFw_e1 + igll2];
    float n[NDIM], u[NDIM];
    for(int idim = 0; idim < NDIM; idim++) {
        n[idim] = norm[(iface * norm_e1 + igll2) * norm_e2 + idim];
        u[idim] = displ[inode * displ_e1 + idim];
        if(jump_node >= 0)
            u[idim] += jump_wd[((jump_node/NGLLSF) * jump_wd_e1 + (jump_node%NGLLSF)) * jump_wd_e2 + idim];

        if(p.SIMU_TYPE == 'A') {
            u[idim] = -u[idim];
        }
    }

    float dotprod = 0.0f;
    // PML memory-variable coupling applies only to faces inside the absorbing
    // layer (iface1 >= 0)
    int iface1 = p.ENABLE_PML ? face2pml[iface] : -1;
    const int iel_abs = (iface1 >= 0) ? g2abs_map[ielem] : -1;
    if(iface1 >= 0) {
        device float *xi_view = &pml_coupl_xi[((iface1 * pml_coupl_xi_e1) * pml_coupl_xi_e2) * pml_coupl_xi_e3];
        if(!p.is_rk) {
            // update pml_coupl_xi and pml_prev_el
            for(int l = 0; l < NDIM; l++) {
                float c0 = coefs[((iface1 * coefs_e1) * coefs_e2 + l) * coefs_e3 + igll2];
                float c1 = coefs[((iface1 * coefs_e1 + 1) * coefs_e2 + l) * coefs_e3 + igll2];
                float c2 = coefs[((iface1 * coefs_e1 + 2) * coefs_e2 + l) * coefs_e3 + igll2];
                for(int i = 0; i < NDIM; i++) {
                    float xi = xi_view[(l * NDIM + i) * NGLLSF + igll2];
                    float u_curr = u[i];
                    float u_prev = pml_prev_el[(iface1 * pml_prev_el_e1 + i) * pml_prev_el_e2 + igll2];
                    xi_view[(l * NDIM + i) * NGLLSF + igll2] = c0 * xi +
                                            c1 * u_prev +
                                            c2 * u_curr;
                }
            }
            for(int i = 0; i < NDIM; i++) {
                pml_prev_el[(iface1 * pml_prev_el_e1 + i) * pml_prev_el_e2 + igll2] = u[i];
            }
        }
        else {
            // d(xi_{li})/dt = -beta_l xi_{li} + u_i
            device float *rhs_view = &pml_coupl_xi_rhs[((iface1 * pml_coupl_xi_rhs_e1) * pml_coupl_xi_rhs_e2) * pml_coupl_xi_rhs_e3];
            for(int l = 0; l < NDIM; l++) {
                float b = coefs[((iface1 * coefs_e1) * coefs_e2 + l) * coefs_e3 + igll2];
                for(int i = 0; i < NDIM; i++) {
                    rhs_view[(l * NDIM + i) * NGLLSF + igll2] = -b * xi_view[(l * NDIM + i) * NGLLSF + igll2] + u[i];
                }
            }
        }

#ifndef WSEM_USE_CURVSYS
        for(int i= 0; i < NDIM; i++) {
            dotprod += n[i] * u[i] * Rsum[(iel_abs * Rsum_e1 + i) * Rsum_e2 + igll3];
            dotprod += n[i] * xi_view[(i * NDIM + i) * NGLLSF + igll2]* Rtrans[(iel_abs * Rtrans_e1 + i) * Rtrans_e2 + igll3];
        }
#else
        device const float *Rs = &Rsum[(iel_abs * Rsum_e1) * Rsum_e2];
        device const float *Rt = &Rtrans[(iel_abs * Rtrans_e1) * Rtrans_e2];
        for(int i= 0; i < NDIM; i++) {
            for(int j = 0; j < NDIM; j++) {
                dotprod += n[j] * u[i] * Rs[(i * NDIM + j) * NGLL3PAD + igll3];
            }
        }
        for(int l = 0; l < NDIM; l++) {
            for(int i= 0; i < NDIM; i++) {
                for(int j = 0; j < NDIM; j++) {
                    dotprod += n[j] * xi_view[(l * NDIM + i) * NGLLSF + igll2] * Rt[((l * NDIM + i) * NDIM + j) * NGLL3PAD + igll3];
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

    int inode_ac = ig2local_ac[ig];
    atomic_add(&force_ac[inode_ac], dotprod * jacow);
}

/// params of add_coupling_forces_ac2el_kernel, in launcher order
struct coupling_ac2el_params {
    int SIMU_TYPE, nfaces;
    uint faces_e0;
    uint gll_nodes_e0, gll_nodes_e1;
    uint norm_e0, norm_e1, norm_e2;
    uint jacoSFw_e0, jacoSFw_e1;
    uint ibool_e0, ibool_e1;
    uint ig2local_el_e0;
    uint ig2local_ac_e0;
    uint elem_lookup_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint jump_wd_e0, jump_wd_e1, jump_wd_e2;
    int offset_ac;
    int ENABLE_PML;
    uint g2abs_map_e0;
    uint Rsum_e0, Rsum_e1, Rsum_e2;
    uint Rtrans_e0, Rtrans_e1, Rtrans_e2;
    uint ddchi_e0;
    uint face2pml_e0;
    uint coefs_e0, coefs_e1, coefs_e2, coefs_e3;
    uint pml_coupl_zeta_e0, pml_coupl_zeta_e1, pml_coupl_zeta_e2;
    uint pml_coupl_zeta_rhs_e0, pml_coupl_zeta_rhs_e1, pml_coupl_zeta_rhs_e2;
    uint pml_prev_ac_e0, pml_prev_ac_e1;
    uint force_el_e0, force_el_e1;
    int is_rk;
};

/**
 * @brief acoustic->elastic interface coupling: add -ddchi * n * jacoSFw into the solid force
 *
 * Mirrors add_coupling_forces_el2ac_kernel with the roles of the memory
 * variable swapped: PML-active faces update pml_coupl_zeta (or its RHS, under
 * RK) from ddchi before forming the traction with Rsum/Rtrans.
 */
[[kernel]] void add_coupling_forces_ac2el_kernel(
    device const int   *faces_p              [[buffer(0)]],
    device const int   *gll_nodes_p          [[buffer(1)]],
    device const float *norm_p               [[buffer(2)]],
    device const float *jacoSFw_p            [[buffer(3)]],
    device const int   *ibool_p              [[buffer(4)]],
    device const int   *ig2local_el_p        [[buffer(5)]],
    device const int   *ig2local_ac_p        [[buffer(6)]],
    device const int   *elem_lookup_wd_p     [[buffer(7)]],
    device const int   *conn_wd_p            [[buffer(8)]],
    device const float *jump_wd_p            [[buffer(9)]],
    device const int   *g2abs_map_p          [[buffer(10)]],
    device const float *Rsum_p               [[buffer(11)]],
    device const float *Rtrans_p             [[buffer(12)]],
    device const float *ddchi_p              [[buffer(13)]],
    device const int   *face2pml_p           [[buffer(14)]],
    device const float *coefs_p              [[buffer(15)]],
    device float       *pml_coupl_zeta_p     [[buffer(16)]],
    device float       *pml_coupl_zeta_rhs_p [[buffer(17)]],
    device float       *pml_prev_ac_p        [[buffer(18)]],
    device float       *force_el_p           [[buffer(19)]],
    constant coupling_ac2el_params &p        [[buffer(20)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]],
    uint blockDim_x  [[threads_per_threadgroup]])
{
    device const int *faces = faces_p;
    device const int *gll_nodes = gll_nodes_p;
    const uint gll_nodes_e1 = p.gll_nodes_e1;
    device const float *norm = norm_p;
    const uint norm_e1 = p.norm_e1, norm_e2 = p.norm_e2;
    device const float *jacoSFw = jacoSFw_p;
    const uint jacoSFw_e1 = p.jacoSFw_e1;
    device const int *ibool = ibool_p;
    const uint ibool_e1 = p.ibool_e1;
    device const int *ig2local_el = ig2local_el_p;
    device const int *ig2local_ac = ig2local_ac_p;
    device const int *elem_lookup_wd = elem_lookup_wd_p;
    const uint elem_lookup_wd_e0 = p.elem_lookup_wd_e0;
    device const int *conn_wd = conn_wd_p;
    const uint conn_wd_e1 = p.conn_wd_e1;
    device const float *jump_wd = jump_wd_p;
    const uint jump_wd_e1 = p.jump_wd_e1, jump_wd_e2 = p.jump_wd_e2;
    device const int *g2abs_map = g2abs_map_p;
    device const float *Rsum = Rsum_p;
    const uint Rsum_e1 = p.Rsum_e1, Rsum_e2 = p.Rsum_e2;
    device const float *Rtrans = Rtrans_p;
    const uint Rtrans_e1 = p.Rtrans_e1, Rtrans_e2 = p.Rtrans_e2;
    device const float *ddchi = ddchi_p;
    device const int *face2pml = face2pml_p;
    device const float *coefs = coefs_p;
    const uint coefs_e1 = p.coefs_e1, coefs_e2 = p.coefs_e2, coefs_e3 = p.coefs_e3;
    device float *pml_coupl_zeta = pml_coupl_zeta_p;
    const uint pml_coupl_zeta_e1 = p.pml_coupl_zeta_e1, pml_coupl_zeta_e2 = p.pml_coupl_zeta_e2;
    device float *pml_coupl_zeta_rhs = pml_coupl_zeta_rhs_p;
    const uint pml_coupl_zeta_rhs_e1 = p.pml_coupl_zeta_rhs_e1, pml_coupl_zeta_rhs_e2 = p.pml_coupl_zeta_rhs_e2;
    device float *pml_prev_ac = pml_prev_ac_p;
    const uint pml_prev_ac_e1 = p.pml_prev_ac_e1;
    device float *force_el = force_el_p;
    const uint force_el_e1 = p.force_el_e1;

    const int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= p.nfaces * NGLLSF) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem = faces[iface];
    const int igll3 = gll_nodes[iface * gll_nodes_e1 + igll2];

    const float jacow = jacoSFw[iface * jacoSFw_e1 + igll2];
    float n[NDIM], force[NDIM];
    for(int idim = 0; idim < NDIM; idim++) {
        n[idim] = norm[(iface * norm_e1 + igll2) * norm_e2 + idim];
    }

    const int ig = ibool[ielem * ibool_e1 + igll3];
    const int inode_ac = ig2local_ac[ig];

    float chi_dotdot = ddchi[inode_ac];
    const int ispec = ielem - p.offset_ac;
    if(ispec >= 0 && ispec < static_cast<int>(elem_lookup_wd_e0)) {
        const int side = elem_lookup_wd[ispec];
        if(side >= 0) {
            const int jump_node = conn_wd[side * conn_wd_e1 + igll3];
            if(jump_node >= 0)
                chi_dotdot += jump_wd[((jump_node/NGLLSF) * jump_wd_e1 + (jump_node%NGLLSF)) * jump_wd_e2];
        }
    }
    if (p.SIMU_TYPE == 'A') {
        chi_dotdot = -chi_dotdot;
    }

    // PML memory-variable coupling applies only to faces inside the absorbing
    // layer (iface1 >= 0)
    int iface1 = p.ENABLE_PML ? face2pml[iface] : -1;
    const int iel_abs = (iface1 >= 0) ? g2abs_map[ielem] : -1;
    if(iface1 >= 0) {

        if(!p.is_rk) {
            // update pml_coupl_zeta and pml_prev_ac
            float ddchi_prev = pml_prev_ac[iface1 * pml_prev_ac_e1 + igll2];
            for(int l = 0; l  < NDIM; l ++) {
                float c0 = coefs[((iface1 * coefs_e1) * coefs_e2 + l) * coefs_e3 + igll2];
                float c1 = coefs[((iface1 * coefs_e1 + 1) * coefs_e2 + l) * coefs_e3 + igll2];
                float c2 = coefs[((iface1 * coefs_e1 + 2) * coefs_e2 + l) * coefs_e3 + igll2];
                float zeta = pml_coupl_zeta[(iface1 * pml_coupl_zeta_e1 + l) * pml_coupl_zeta_e2 + igll2];
                pml_coupl_zeta[(iface1 * pml_coupl_zeta_e1 + l) * pml_coupl_zeta_e2 + igll2] = c0 * zeta +
                                                    c1 * ddchi_prev +
                                                    c2 * chi_dotdot;
            }
            pml_prev_ac[iface1 * pml_prev_ac_e1 + igll2] = chi_dotdot;
        }
        else {
            // d(zeta_l)/dt = -beta_l zeta_l + chi_dotdot
            for(int l = 0; l  < NDIM; l ++) {
                float b = coefs[((iface1 * coefs_e1) * coefs_e2 + l) * coefs_e3 + igll2];
                pml_coupl_zeta_rhs[(iface1 * pml_coupl_zeta_rhs_e1 + l) * pml_coupl_zeta_rhs_e2 + igll2] =
                    -b * pml_coupl_zeta[(iface1 * pml_coupl_zeta_e1 + l) * pml_coupl_zeta_e2 + igll2] + chi_dotdot;
            }
        }

#ifndef WSEM_USE_CURVSYS
        for(int i= 0; i < NDIM; i++) {
            force[i] = Rsum[(iel_abs * Rsum_e1 + i) * Rsum_e2 + igll3] * n[i] * chi_dotdot;
            force[i] += pml_coupl_zeta[(iface1 * pml_coupl_zeta_e1 + i) * pml_coupl_zeta_e2 + igll2] * Rtrans[(iel_abs * Rtrans_e1 + i) * Rtrans_e2 + igll3] * n[i];
        }
#else
        for(int i= 0; i < NDIM; i++) {
            force[i] = 0.0f;
            for(int k = 0; k < NDIM; k++) {
                force[i] += Rsum[(iel_abs * Rsum_e1 + (i*NDIM+k)) * Rsum_e2 + igll3] * n[k] * chi_dotdot;
            }

            for(int l = 0; l < NDIM; l++) {
                float temp = pml_coupl_zeta[(iface1 * pml_coupl_zeta_e1 + l) * pml_coupl_zeta_e2 + igll2];
                for(int k = 0; k < NDIM; k++) {
                    int idx2 = l*NDIM*NDIM + i*NDIM + k;
                    force[i] += temp * Rtrans[(iel_abs * Rtrans_e1 + idx2) * Rtrans_e2 + igll3] * n[k];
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

    const int inode_el = ig2local_el[ig];
    for(int idim = 0; idim < NDIM; idim++) {
        float tmp =  - force[idim] * jacow;
        atomic_add(&force_el[inode_el * force_el_e1 + idim], tmp);
    }
}

#else // the launchers

#include "kernels/metal/common.h"
#include "kernels/coupling_impl.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NGLLSF;
using constants::NDIM;
using gpu::NGLL3PAD;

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

    gpu::metal::launch("add_coupling_forces_el2ac_kernel", gpu::grid_size(nfaces*NGLLSF), gpu::WAVESEM_BLOCK, 0)(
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
    const int nfaces = faces.extent(0);
    if (nfaces <= 0) return;

    gpu::metal::launch("add_coupling_forces_ac2el_kernel", gpu::grid_size(nfaces*NGLLSF), gpu::WAVESEM_BLOCK, 0)(
        SIMU_TYPE, nfaces, faces, gll_nodes, norm, jacoSFw, ibool,
        ig2local_el, ig2local_ac,
        elem_lookup_wd, conn_wd, jump_wd, offset_ac,
        ENABLE_PML, g2abs_map, Rsum, Rtrans, ddchi,
        face2pml, coefs, pml_coupl_zeta, pml_coupl_zeta_rhs, pml_prev_ac, accel, is_rk);
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
