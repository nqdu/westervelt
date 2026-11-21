// Metal counterpart of kernels/gpu/acoustic.cu (gpu-portability plan 4.10):
// the MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal
// launchers (C++ compiler, -x c++), line for line with the CUDA ones.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

// ---------------------------------------------------------------------------
//  device helpers (acoustic.cu, anonymous namespace)
// ---------------------------------------------------------------------------

/// update_pml_N: N_i = c0 N_i + c1 grad_prev_i + c2 grad_i, then grad_prev = grad
static inline void update_pml_N(
    int ie, int q,
    thread const float *grad,
    DView<device float*,3> grad_prev,
    DView<device const float*,4> coef,
    DView<device float*,3> N)
{
#ifndef WSEM_USE_CURVSYS
    for(int i=0;i<NDIM;++i) {
        N(ie,i,q) = coef(ie,0,i,q) * N(ie,i,q) +
                    coef(ie,1,i,q) * grad_prev(ie,i,q) +
                    coef(ie,2,i,q) * grad[i];
        grad_prev(ie,i,q) = grad[i];
    }
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N(ie,idx,q) = coef(ie,0,l,q) * N(ie,idx,q) +
                    coef(ie,1,l,q) * grad_prev(ie,i,q) +
                    coef(ie,2,l,q) * grad[i];
    }}
    for(int i = 0; i < NDIM; i ++) {
        grad_prev(ie,i,q) = grad[i];
    }
#endif
}

/// compute_N_rhs: dN_i/dt = -beta_i N_i + grad_i (RK)
static inline void compute_N_rhs(
    int ie, int q,
    thread const float *grad,
    DView<device const float*,4> coef,
    DView<device float*,3> N,
    DView<device float*,3> N_rhs)
{
#ifndef WSEM_USE_CURVSYS
    for(int i = 0; i < NDIM; ++i) {
        N_rhs(ie,i,q) = -coef(ie,0,i,q) * N(ie,i,q) + grad[i];
    }
#else
    for(int l = 0; l < NDIM; l ++) {
    for(int i = 0; i < NDIM; i ++) {
        int idx = l * NDIM + i;
        N_rhs(ie,idx,q) = -coef(ie,0,l,q) * N(ie,idx,q) + grad[i];
    }}
#endif
}

/// compute_pml_displ: u_i = (Rsum_i grad_i + Rtrans_i N_i) / rho
static inline void compute_pml_displ(
    int ie, int q,
    const float rhoinv,
    thread const float *grad,
    DView<device const float*,3> Rsum,
    DView<device const float*,3> Rtrans,
    DView<device float*,3> N,
    thread float &ux, thread float &uy, thread float &uz)
{
#ifndef WSEM_USE_CURVSYS
    ux = Rsum(ie,0,q) * grad[0] + Rtrans(ie,0,q) * N(ie,0,q);
    uy = Rsum(ie,1,q) * grad[1] + Rtrans(ie,1,q) * N(ie,1,q);
    uz = Rsum(ie,2,q) * grad[2] + Rtrans(ie,2,q) * N(ie,2,q);
#else
    ux = 0; uy = 0; uz = 0;
    for(int j = 0; j < NDIM; j ++) {
        ux += Rsum(ie,0*NDIM+j,q) * grad[j];
        uy += Rsum(ie,1*NDIM+j,q) * grad[j];
        uz += Rsum(ie,2*NDIM+j,q) * grad[j];
    }
    // the device Rtrans is padded to NGLL3PAD on its last axis
    const Fixed4<device const float*,NDIM,NDIM,NGLL3PAD> Rt{&Rtrans(ie,0,0)};
    for(int l = 0; l < NDIM; l ++) {
        for(int j = 0; j < NDIM; j ++) {
            ux += Rt(l,0,j,q) * N(ie,l*NDIM+j,q);
            uy += Rt(l,1,j,q) * N(ie,l*NDIM+j,q);
            uz += Rt(l,2,j,q) * N(ie,l*NDIM+j,q);
        }
    }
#endif

    ux *= rhoinv;
    uy *= rhoinv;
    uz *= rhoinv;
}

/// wd_jump_dev: interface jump at element-local node q, or 0
static inline float wd_jump_dev(
    int ispec_wd, int q,
    DView<device const int*,2> conn_wd,
    DView<device const float*,3> field_wd)
{
    if(ispec_wd < 0) return 0.0f;
    const int idx = conn_wd(ispec_wd, q);
    if(idx < 0) return 0.0f;
    const int iface0 = idx / NGLL2;
    const int igll2  = idx - iface0 * NGLL2;
    return field_wd(iface0, igll2, 0);
}

/// wd_jump2_dev: both jumps from one conn_wd decode
static inline void wd_jump2_dev(
    int ispec_wd, int q,
    DView<device const int*,2> conn_wd,
    DView<device const float*,3> field_a,
    DView<device const float*,3> field_b,
    thread float &ja, thread float &jb)
{
    ja = 0.0f; jb = 0.0f;
    if(ispec_wd < 0) return;
    const int idx = conn_wd(ispec_wd, q);
    if(idx < 0) return;
    const int iface0 = idx / NGLL2;
    const int igll2  = idx - iface0 * NGLL2;
    ja = field_a(iface0, igll2, 0);
    jb = field_b(iface0, igll2, 0);
}

// ---------------------------------------------------------------------------
//  compute_displ_ac_kernel
// ---------------------------------------------------------------------------

/// params in launcher order (compute_displ_ac_gpu): chi(1), xrho(2), jacomat(4),
/// conn(2), elem_look_up_wd(1), conn_wd(2), chi_wd(2), displ(3) extents,
/// ispec_start, offset
struct displ_ac_params {
    uint chi_e0;
    uint xrho_e0, xrho_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint elem_look_up_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint chi_wd_e0, chi_wd_e1;
    uint displ_e0, displ_e1, displ_e2;
    int ispec_start, offset;
};

/**
 * @brief fluid displacement u = grad(chi)/rho at the regular (non-PML) elements.
 * shmem: sh_chi[NGLL3PAD] then sh_hp[NGLL][NGLL].
 */
[[kernel]] void compute_displ_ac_kernel(
    device const float *chi_p             [[buffer(0)]],
    device const float *xrho_p            [[buffer(1)]],
    device const float *jacomat_p         [[buffer(2)]],
    device const int   *conn_p            [[buffer(3)]],
    device const int   *elem_look_up_wd_p [[buffer(4)]],
    device const int   *conn_wd_p         [[buffer(5)]],
    device const float *chi_wd_p          [[buffer(6)]],
    constant float     *hprime            [[buffer(7)]],
    device float       *displ_p           [[buffer(8)]],
    constant displ_ac_params &p           [[buffer(9)]],
    threadgroup float  *shmem             [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const DView<device const float*,1> chi{chi_p, {p.chi_e0}};
    const DView<device const float*,2> xrho{xrho_p, {p.xrho_e0, p.xrho_e1}};
    const DView<device const float*,4> jacomat{jacomat_p, {p.jacomat_e0, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3}};
    const DView<device const int*,2>   conn{conn_p, {p.conn_e0, p.conn_e1}};
    const DView<device const int*,1>   elem_look_up_wd{elem_look_up_wd_p, {p.elem_look_up_wd_e0}};
    const DView<device const int*,2>   conn_wd{conn_wd_p, {p.conn_wd_e0, p.conn_wd_e1}};
    const DView<device const float*,2> chi_wd{chi_wd_p, {p.chi_wd_e0, p.chi_wd_e1}};
    const DView<device float*,3>       displ{displ_p, {p.displ_e0, p.displ_e1, p.displ_e2}};

    threadgroup float *sh_chi = shmem;                       // [NGLL3PAD]
    const Fixed2<threadgroup float*,NGLL> sh_hp{shmem + NGLL3PAD};

    const int ispec = blockIdx_x + p.ispec_start;
    const int ielem = ispec + p.offset;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    // elem_lookup is sized nspec and keyed on ispec
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;
    const float rhoinv = 1.0f / (xrho(ispec,igll3));
    if (q < NGLLEM) {
        sh_chi[q] = chi(conn(ispec, q));

        // add discontinuity
        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ispec);
            const int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
                // chi_wd is keyed on the face encoded in conn_wd
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                sh_chi[q] += chi_wd(iface0, igll2);
            }
        }
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp(r,c) = hprime[r * NGLL + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    threadgroup const float *chi_ptr = sh_chi;
    threadgroup const float *hp = sh_hp.p;
    float dchidxi[NDIM],temp[NDIM];
    for(int a = 0; a < NDIM; ++a) {
        compute_dchidxi_single(
            chi_ptr,hp,i,j,k,a,dchidxi[a]);
    }

    temp[0] = dchidxi[0] * jacomat(ielem,0,0,igll3) +
              dchidxi[1] * jacomat(ielem,1,0,igll3) +
              dchidxi[2] * jacomat(ielem,2,0,igll3);
    temp[1] = dchidxi[0] * jacomat(ielem,0,1,igll3) +
              dchidxi[1] * jacomat(ielem,1,1,igll3) +
              dchidxi[2] * jacomat(ielem,2,1,igll3);
    temp[2] = dchidxi[0] * jacomat(ielem,0,2,igll3) +
              dchidxi[1] * jacomat(ielem,1,2,igll3) +
              dchidxi[2] * jacomat(ielem,2,2,igll3);

    if(q < NGLLEM) {
        displ(ispec, 0, q) = temp[0] * rhoinv;
        displ(ispec, 1, q) = temp[1] * rhoinv;
        displ(ispec, 2, q) = temp[2] * rhoinv;
    }
}

// ---------------------------------------------------------------------------
//  compute_pml_displ_ac_kernel
// ---------------------------------------------------------------------------

/// params in launcher order (compute_pml_displ_ac_gpu): chi(1), xrho(2),
/// jacomat(4), conn(2), elem_look_up_wd(1), conn_wd(2), chi_wd(2),
/// pml_time_coef(4), Rsum(3), Rtrans(3), displ(3), pml_chi_grad(3), pml_N(3),
/// pml_N_rhs(3) extents, ispec_start, offset, offset_pml, is_rk
struct pml_displ_ac_params {
    uint chi_e0;
    uint xrho_e0, xrho_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint elem_look_up_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint chi_wd_e0, chi_wd_e1;
    uint pml_time_coef_e0, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3;
    uint Rsum_e0, Rsum_e1, Rsum_e2;
    uint Rtrans_e0, Rtrans_e1, Rtrans_e2;
    uint displ_e0, displ_e1, displ_e2;
    uint pml_chi_grad_e0, pml_chi_grad_e1, pml_chi_grad_e2;
    uint pml_N_e0, pml_N_e1, pml_N_e2;
    uint pml_N_rhs_e0, pml_N_rhs_e1, pml_N_rhs_e2;
    int ispec_start, offset, offset_pml;
    int is_rk;
};

/**
 * @brief fluid displacement inside the PML, also advancing the memory vector N.
 * shmem: sh_chi[NGLL3PAD] then sh_hp[NGLL][NGLL].
 */
[[kernel]] void compute_pml_displ_ac_kernel(
    device const float *chi_p             [[buffer(0)]],
    device const float *xrho_p            [[buffer(1)]],
    device const float *jacomat_p         [[buffer(2)]],
    device const int   *conn_p            [[buffer(3)]],
    device const int   *elem_look_up_wd_p [[buffer(4)]],
    device const int   *conn_wd_p         [[buffer(5)]],
    device const float *chi_wd_p          [[buffer(6)]],
    device const float *pml_time_coef_p   [[buffer(7)]],
    device const float *Rsum_p            [[buffer(8)]],
    device const float *Rtrans_p          [[buffer(9)]],
    constant float     *hprime            [[buffer(10)]],
    device float       *displ_p           [[buffer(11)]],
    device float       *pml_chi_grad_p    [[buffer(12)]],
    device float       *pml_N_p           [[buffer(13)]],
    device float       *pml_N_rhs_p       [[buffer(14)]],
    constant pml_displ_ac_params &p       [[buffer(15)]],
    threadgroup float  *shmem             [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const DView<device const float*,1> chi{chi_p, {p.chi_e0}};
    const DView<device const float*,2> xrho{xrho_p, {p.xrho_e0, p.xrho_e1}};
    const DView<device const float*,4> jacomat{jacomat_p, {p.jacomat_e0, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3}};
    const DView<device const int*,2>   conn{conn_p, {p.conn_e0, p.conn_e1}};
    const DView<device const int*,1>   elem_look_up_wd{elem_look_up_wd_p, {p.elem_look_up_wd_e0}};
    const DView<device const int*,2>   conn_wd{conn_wd_p, {p.conn_wd_e0, p.conn_wd_e1}};
    const DView<device const float*,2> chi_wd{chi_wd_p, {p.chi_wd_e0, p.chi_wd_e1}};
    const DView<device const float*,4> pml_time_coef{pml_time_coef_p,
        {p.pml_time_coef_e0, p.pml_time_coef_e1, p.pml_time_coef_e2, p.pml_time_coef_e3}};
    const DView<device const float*,3> Rsum{Rsum_p, {p.Rsum_e0, p.Rsum_e1, p.Rsum_e2}};
    const DView<device const float*,3> Rtrans{Rtrans_p, {p.Rtrans_e0, p.Rtrans_e1, p.Rtrans_e2}};
    const DView<device float*,3> displ{displ_p, {p.displ_e0, p.displ_e1, p.displ_e2}};
    const DView<device float*,3> pml_chi_grad{pml_chi_grad_p, {p.pml_chi_grad_e0, p.pml_chi_grad_e1, p.pml_chi_grad_e2}};
    const DView<device float*,3> pml_N{pml_N_p, {p.pml_N_e0, p.pml_N_e1, p.pml_N_e2}};
    const DView<device float*,3> pml_N_rhs{pml_N_rhs_p, {p.pml_N_rhs_e0, p.pml_N_rhs_e1, p.pml_N_rhs_e2}};

    threadgroup float *sh_chi = shmem;                       // [NGLL3PAD]
    const Fixed2<threadgroup float*,NGLL> sh_hp{shmem + NGLL3PAD};

    const int ispec = blockIdx_x + p.ispec_start;
    const int ielem = ispec + p.offset;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const bool has_wd = elem_look_up_wd.size() > 0 && elem_look_up_wd(ispec) >= 0;
    const float rhoinv = 1.0f / (xrho(ispec,igll3));
    if (q < NGLLEM) {
        sh_chi[q] = chi(conn(ispec, q));

        if(has_wd) {
            const int ispec_wd = elem_look_up_wd(ispec);
            const int idx = conn_wd(ispec_wd, q);
            if(idx >= 0) {
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                sh_chi[q] += chi_wd(iface0, igll2);
            }
        }
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp(r,c) = hprime[r * NGLL + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    threadgroup const float *chi_ptr = sh_chi;
    threadgroup const float *hp = sh_hp.p;
    float dchidxi[NDIM],temp[NDIM];
    for(int a = 0; a < NDIM; ++a) {
        compute_dchidxi_single(
            chi_ptr,hp,i,j,k,a,dchidxi[a]);
    }

    temp[0] = dchidxi[0] * jacomat(ielem,0,0,igll3) +
              dchidxi[1] * jacomat(ielem,1,0,igll3) +
              dchidxi[2] * jacomat(ielem,2,0,igll3);
    temp[1] = dchidxi[0] * jacomat(ielem,0,1,igll3) +
              dchidxi[1] * jacomat(ielem,1,1,igll3) +
              dchidxi[2] * jacomat(ielem,2,1,igll3);
    temp[2] = dchidxi[0] * jacomat(ielem,0,2,igll3) +
              dchidxi[1] * jacomat(ielem,1,2,igll3) +
              dchidxi[2] * jacomat(ielem,2,2,igll3);

    // padding threads clamp onto a real point: no memory-variable update for them
    const int ispec_pml = ispec - p.offset_pml;
    if(q < NGLLEM) {
        if(!p.is_rk) {
            update_pml_N(ispec_pml, q, temp, pml_chi_grad, pml_time_coef, pml_N);
        }
        else {
            compute_N_rhs(ispec_pml, q, temp, pml_time_coef, pml_N, pml_N_rhs);
        }

        compute_pml_displ(ispec_pml, q, rhoinv, temp, Rsum, Rtrans, pml_N,
                          dchidxi[0], dchidxi[1], dchidxi[2]);

        displ(ispec, 0, q) = dchidxi[0];
        displ(ispec, 1, q) = dchidxi[1];
        displ(ispec, 2, q) = dchidxi[2];
    }
}

// ---------------------------------------------------------------------------
//  compute_internal_force_ac_kernel
// ---------------------------------------------------------------------------

/// params of compute_internal_force_ac_kernel, in launcher order (acoustic.cu,
/// compute_internal_force_ac_gpu): displ(3), jacodet(2), jacomat(4), conn(2)
/// extents, hprimeT and wgll3d are buffers only, force(1), ispec_start, offset
struct internal_force_ac_params {
    uint displ_e0, displ_e1, displ_e2;
    uint jacodet_e0, jacodet_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint force_e0;
    int ispec_start, offset;
};

/**
 * @brief one threadgroup per element: f_p = -sum_q sum_a h'_a(p,q) u_a(q), the
 *        weak form -int grad(phi).s dV, accumulated into force
 *
 * Line for line the CUDA kernel: u_a(q) = J(q) w(q) sum_b s_b(q) dxi_a/dx_b(q)
 * is formed at the quadrature point, then the transposed derivative sums over q.
 * shmem: sh_u[NDIM][NGLL3PAD] then sh_hpT[NGLL][NGLL].
 */
[[kernel]] void compute_internal_force_ac_kernel(
    device const float *displ_p   [[buffer(0)]],
    device const float *jacodet_p [[buffer(1)]],
    device const float *jacomat_p [[buffer(2)]],
    device const int   *conn_p    [[buffer(3)]],
    constant float     *hprimeT   [[buffer(4)]],
    constant float     *wgll3d    [[buffer(5)]],
    device float       *force_p   [[buffer(6)]],
    constant internal_force_ac_params &p [[buffer(7)]],
    threadgroup float  *shmem     [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const DView<device const float*,3> displ{displ_p, {p.displ_e0, p.displ_e1, p.displ_e2}};
    const DView<device const float*,2> jacodet{jacodet_p, {p.jacodet_e0, p.jacodet_e1}};
    const DView<device const float*,4> jacomat{jacomat_p, {p.jacomat_e0, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3}};
    const DView<device const int*,2>   conn{conn_p, {p.conn_e0, p.conn_e1}};
    const DView<device float*,1>       force{force_p, {p.force_e0}};

    const int ispec = blockIdx_x + p.ispec_start;
    const int ielem = ispec + p.offset;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    const Fixed2<threadgroup float*,NGLL3PAD> sh_u{shmem};               // [NDIM][NGLL3PAD]
    const Fixed2<threadgroup float*,NGLL> sh_hpT{shmem + NDIM * NGLL3PAD};  // [NGLL][NGLL]

    // fill shared memory with the weighted flux u_a(q) and hprime transpose
    if(q < NGLLEM) {
        const float J = jacodet(ielem, q) * wgll3d[q];
        const float u0 = displ(ispec, 0, q);
        const float u1 = displ(ispec, 1, q);
        const float u2 = displ(ispec, 2, q);
        for(int a = 0; a < NDIM; ++a) {
            sh_u(a, q) = J * (u0 * jacomat(ielem, a, 0, q) +
                              u1 * jacomat(ielem, a, 1, q) +
                              u2 * jacomat(ielem, a, 2, q));
        }
    }
    else {
        sh_u(0, q) = sh_u(1, q) = sh_u(2, q) = 0.0f;
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hpT(r,c) = hprimeT[r * NGLL + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k = igll3 / NGLL2;
    int ij = igll3 - k * NGLL2;
    int j = ij / NGLL;
    int i = ij - j * NGLL;

    // f0 = -sum_a (transposed d/dxi_a of u_a)
    float f0 = 0.0f;
    for(int a = 0; a < NDIM; ++a) {
        float part;
        compute_dchidxi_single(
            &sh_u(a,0), sh_hpT.p, i,j,k,a, part);
        f0 -= part;
    }

    // scatter to the global force: element-interior nodes are owned by this
    // threadgroup alone, the face/edge/corner nodes are shared
    if(q < NGLLEM) {
        const int inode = conn(ispec, q);
        const bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);
        if(is_on_edge) {
            atomic_add(&force(inode), f0);
        }
        else {
            force(inode) += f0;
        }
    }
}

// ---------------------------------------------------------------------------
//  attenuation: compute_att_force_ac_kernel, update_att_ddchi_ac_kernel,
//  compute_att_ddchi_rhs_ac_kernel (one threadgroup per element, no shmem)
// ---------------------------------------------------------------------------

/// params in launcher order (compute_att_force_ac_gpu): att_ddchi(3),
/// ddchi_prev(1), mem_coef(2), Dfactor_k(3), xkappa(2), jacodet(2), conn(2),
/// elem_look_up_wd(1), conn_wd(2), ddchi_wd_prev(3), force(1) extents,
/// ispec_start, offset, nsls, is_rk, has_wd
struct att_force_ac_params {
    uint att_ddchi_e0, att_ddchi_e1, att_ddchi_e2;
    uint ddchi_prev_e0;
    uint mem_coef_e0, mem_coef_e1;
    uint Dfactor_k_e0, Dfactor_k_e1, Dfactor_k_e2;
    uint xkappa_e0, xkappa_e1;
    uint jacodet_e0, jacodet_e1;
    uint conn_e0, conn_e1;
    uint elem_look_up_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint ddchi_wd_prev_e0, ddchi_wd_prev_e1, ddchi_wd_prev_e2;
    uint force_e0;
    int ispec_start, offset, nsls, is_rk, has_wd;
};

/// attenuation memory force of CPML.pdf (7.18)
[[kernel]] void compute_att_force_ac_kernel(
    device const float *att_ddchi_p       [[buffer(0)]],
    device const float *ddchi_prev_p      [[buffer(1)]],
    device const float *mem_coef_p        [[buffer(2)]],
    device const float *Dfactor_k_p       [[buffer(3)]],
    device const float *xkappa_p          [[buffer(4)]],
    device const float *jacodet_p         [[buffer(5)]],
    device const int   *conn_p            [[buffer(6)]],
    device const int   *elem_look_up_wd_p [[buffer(7)]],
    device const int   *conn_wd_p         [[buffer(8)]],
    device const float *ddchi_wd_prev_p   [[buffer(9)]],
    constant float     *wgll3d            [[buffer(10)]],
    device float       *force_p           [[buffer(11)]],
    constant att_force_ac_params &p       [[buffer(12)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const DView<device const float*,3> att_ddchi{att_ddchi_p, {p.att_ddchi_e0, p.att_ddchi_e1, p.att_ddchi_e2}};
    const DView<device const float*,1> ddchi_prev{ddchi_prev_p, {p.ddchi_prev_e0}};
    const DView<device const float*,2> mem_coef{mem_coef_p, {p.mem_coef_e0, p.mem_coef_e1}};
    const DView<device const float*,3> Dfactor_k{Dfactor_k_p, {p.Dfactor_k_e0, p.Dfactor_k_e1, p.Dfactor_k_e2}};
    const DView<device const float*,2> xkappa{xkappa_p, {p.xkappa_e0, p.xkappa_e1}};
    const DView<device const float*,2> jacodet{jacodet_p, {p.jacodet_e0, p.jacodet_e1}};
    const DView<device const int*,2>   conn{conn_p, {p.conn_e0, p.conn_e1}};
    const DView<device const int*,1>   elem_look_up_wd{elem_look_up_wd_p, {p.elem_look_up_wd_e0}};
    const DView<device const int*,2>   conn_wd{conn_wd_p, {p.conn_wd_e0, p.conn_wd_e1}};
    const DView<device const float*,3> ddchi_wd_prev{ddchi_wd_prev_p,
        {p.ddchi_wd_prev_e0, p.ddchi_wd_prev_e1, p.ddchi_wd_prev_e2}};
    const DView<device float*,1>       force{force_p, {p.force_e0}};

    const int ispec = blockIdx_x + p.ispec_start;
    const int ielem = ispec + p.offset;
    const int q = threadIdx_x;
    if(q >= NGLLEM) return;

    const int inode = conn(ispec, q);
    const int ispec_wd = p.has_wd ? elem_look_up_wd(ispec) : -1;

    // rk uses the stage value g^p straight, (7.14); newmark its explicit
    // predictor, (7.18)
    float acc = 0.0f;
    if(p.is_rk) {
        for(int s = 0; s < p.nsls; ++s) {
            acc += Dfactor_k(ispec,s,q) * att_ddchi(ispec,s,q);
        }
    }
    else {
        // chi..n as the negative side sees it, (8.17)
        const float gprev = ddchi_prev(inode) +
                            wd_jump_dev(ispec_wd, q, conn_wd, ddchi_wd_prev);
        for(int s = 0; s < p.nsls; ++s) {
            const float v = mem_coef(s,0) * att_ddchi(ispec,s,q) + mem_coef(s,1) * gprev;
            acc += Dfactor_k(ispec,s,q) * v;
        }
    }

    const float f0 = -wgll3d[q] * jacodet(ielem, q) * acc / xkappa(ispec,q);

    const int k = q / NGLL2;
    const int ij = q - k * NGLL2;
    const int j = ij / NGLL;
    const int i = ij - j * NGLL;
    const bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 ||
                             i == 0 || i == NGLL-1);
    if(is_on_edge) {
        atomic_add(&force(inode), f0);
    }
    else {
        force(inode) += f0;
    }
}

/// params in launcher order (update_att_ddchi_ac_gpu): att_ddchi(3),
/// ddchi_prev(1), ddchi(1), mem_coef(2), conn(2), elem_look_up_wd(1),
/// conn_wd(2), ddchi_wd_prev(3), ddchi_wd(3) extents, nsls, has_wd
struct update_att_ddchi_ac_params {
    uint att_ddchi_e0, att_ddchi_e1, att_ddchi_e2;
    uint ddchi_prev_e0;
    uint ddchi_e0;
    uint mem_coef_e0, mem_coef_e1;
    uint conn_e0, conn_e1;
    uint elem_look_up_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint ddchi_wd_prev_e0, ddchi_wd_prev_e1, ddchi_wd_prev_e2;
    uint ddchi_wd_e0, ddchi_wd_e1, ddchi_wd_e2;
    int nsls, has_wd;
};

/// memory-variable update of CPML.pdf (7.15) line 4
[[kernel]] void update_att_ddchi_ac_kernel(
    device float       *att_ddchi_p       [[buffer(0)]],
    device const float *ddchi_prev_p      [[buffer(1)]],
    device const float *ddchi_p           [[buffer(2)]],
    device const float *mem_coef_p        [[buffer(3)]],
    device const int   *conn_p            [[buffer(4)]],
    device const int   *elem_look_up_wd_p [[buffer(5)]],
    device const int   *conn_wd_p         [[buffer(6)]],
    device const float *ddchi_wd_prev_p   [[buffer(7)]],
    device const float *ddchi_wd_p        [[buffer(8)]],
    constant update_att_ddchi_ac_params &p [[buffer(9)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const DView<device float*,3>       att_ddchi{att_ddchi_p, {p.att_ddchi_e0, p.att_ddchi_e1, p.att_ddchi_e2}};
    const DView<device const float*,1> ddchi_prev{ddchi_prev_p, {p.ddchi_prev_e0}};
    const DView<device const float*,1> ddchi{ddchi_p, {p.ddchi_e0}};
    const DView<device const float*,2> mem_coef{mem_coef_p, {p.mem_coef_e0, p.mem_coef_e1}};
    const DView<device const int*,2>   conn{conn_p, {p.conn_e0, p.conn_e1}};
    const DView<device const int*,1>   elem_look_up_wd{elem_look_up_wd_p, {p.elem_look_up_wd_e0}};
    const DView<device const int*,2>   conn_wd{conn_wd_p, {p.conn_wd_e0, p.conn_wd_e1}};
    const DView<device const float*,3> ddchi_wd_prev{ddchi_wd_prev_p,
        {p.ddchi_wd_prev_e0, p.ddchi_wd_prev_e1, p.ddchi_wd_prev_e2}};
    const DView<device const float*,3> ddchi_wd{ddchi_wd_p, {p.ddchi_wd_e0, p.ddchi_wd_e1, p.ddchi_wd_e2}};

    const int ispec = blockIdx_x;
    const int q = threadIdx_x;
    if(q >= NGLLEM) return;

    const int inode = conn(ispec, q);
    const int ispec_wd = p.has_wd ? elem_look_up_wd(ispec) : -1;

    // both accelerations are the negative-side ones on the interface, (8.17)
    float jp, jc;
    wd_jump2_dev(ispec_wd, q, conn_wd, ddchi_wd_prev, ddchi_wd, jp, jc);
    const float a_prev = ddchi_prev(inode) + jp;
    const float a_cur  = ddchi(inode)      + jc;

    for(int s = 0; s < p.nsls; ++s) {
        att_ddchi(ispec,s,q) = mem_coef(s,0) * att_ddchi(ispec,s,q)
                             + mem_coef(s,1) * a_prev
                             + mem_coef(s,2) * a_cur;
    }
}

/// params in launcher order (compute_att_ddchi_rhs_ac_gpu): att_ddchi(3),
/// ddchi(1), mem_coef(2), conn(2), elem_look_up_wd(1), conn_wd(2), ddchi_wd(3),
/// att_ddchi_rhs(3) extents, nsls, has_wd
struct att_ddchi_rhs_ac_params {
    uint att_ddchi_e0, att_ddchi_e1, att_ddchi_e2;
    uint ddchi_e0;
    uint mem_coef_e0, mem_coef_e1;
    uint conn_e0, conn_e1;
    uint elem_look_up_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint ddchi_wd_e0, ddchi_wd_e1, ddchi_wd_e2;
    uint att_ddchi_rhs_e0, att_ddchi_rhs_e1, att_ddchi_rhs_e2;
    int nsls, has_wd;
};

/// RK right-hand side of the memory ODE (7.12)
[[kernel]] void compute_att_ddchi_rhs_ac_kernel(
    device const float *att_ddchi_p       [[buffer(0)]],
    device const float *ddchi_p           [[buffer(1)]],
    device const float *mem_coef_p        [[buffer(2)]],
    device const int   *conn_p            [[buffer(3)]],
    device const int   *elem_look_up_wd_p [[buffer(4)]],
    device const int   *conn_wd_p         [[buffer(5)]],
    device const float *ddchi_wd_p        [[buffer(6)]],
    device float       *att_ddchi_rhs_p   [[buffer(7)]],
    constant att_ddchi_rhs_ac_params &p   [[buffer(8)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const DView<device const float*,3> att_ddchi{att_ddchi_p, {p.att_ddchi_e0, p.att_ddchi_e1, p.att_ddchi_e2}};
    const DView<device const float*,1> ddchi{ddchi_p, {p.ddchi_e0}};
    const DView<device const float*,2> mem_coef{mem_coef_p, {p.mem_coef_e0, p.mem_coef_e1}};
    const DView<device const int*,2>   conn{conn_p, {p.conn_e0, p.conn_e1}};
    const DView<device const int*,1>   elem_look_up_wd{elem_look_up_wd_p, {p.elem_look_up_wd_e0}};
    const DView<device const int*,2>   conn_wd{conn_wd_p, {p.conn_wd_e0, p.conn_wd_e1}};
    const DView<device const float*,3> ddchi_wd{ddchi_wd_p, {p.ddchi_wd_e0, p.ddchi_wd_e1, p.ddchi_wd_e2}};
    const DView<device float*,3>       att_ddchi_rhs{att_ddchi_rhs_p,
        {p.att_ddchi_rhs_e0, p.att_ddchi_rhs_e1, p.att_ddchi_rhs_e2}};

    const int ispec = blockIdx_x;
    const int q = threadIdx_x;
    if(q >= NGLLEM) return;

    const int ispec_wd = p.has_wd ? elem_look_up_wd(ispec) : -1;
    const float a = ddchi(conn(ispec,q)) +
                    wd_jump_dev(ispec_wd, q, conn_wd, ddchi_wd);

    for(int s = 0; s < p.nsls; ++s) {
        att_ddchi_rhs(ispec,s,q) = -mem_coef(s,0) * att_ddchi(ispec,s,q) + a;
    }
}

#else // the launchers

#include "kernels/metal/common.h"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
using gpu::NGLL3PAD;

/** @brief rk memory-variable right-hand side of (7.12) (see gpu/acoustic.cu) */
void compute_att_ddchi_rhs_ac_gpu(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd,
    View<Real,3>       att_ddchi_rhs)
{
    const int nspec = static_cast<int>(att_ddchi.extent(0));
    const int nsls  = static_cast<int>(att_ddchi.extent(1));
    if(nsls <= 0 || nspec <= 0) return;

    const int has_wd = (elem_look_up_wd.size() > 0 && ddchi_wd.size() > 0) ? 1 : 0;

    gpu::metal::launch("compute_att_ddchi_rhs_ac_kernel", nspec, NGLL3PAD, 0)(
        att_ddchi, ddchi, mem_coef, conn, elem_look_up_wd, conn_wd, ddchi_wd,
        att_ddchi_rhs, nsls, has_wd
    );
}

/** @brief nodal memory-variable update of (7.15) (see gpu/acoustic.cu) */
void update_att_ddchi_ac_gpu(
    View<Real,3>       att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,1> ddchi,
    View<const Real,2> mem_coef,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd_prev,
    View<const Real,3> ddchi_wd)
{
    const int nspec = static_cast<int>(att_ddchi.extent(0));
    const int nsls  = static_cast<int>(att_ddchi.extent(1));
    if(nsls <= 0 || nspec <= 0) return;

    const int has_wd = (elem_look_up_wd.size() > 0 && ddchi_wd.size() > 0) ? 1 : 0;

    gpu::metal::launch("update_att_ddchi_ac_kernel", nspec, NGLL3PAD, 0)(
        att_ddchi, ddchi_prev, ddchi, mem_coef, conn, elem_look_up_wd, conn_wd,
        ddchi_wd_prev, ddchi_wd, nsls, has_wd
    );
}

/** @brief attenuation memory force of (7.18) (see gpu/acoustic.cu) */
void compute_att_force_ac_gpu(
    View<const Real,3> att_ddchi,
    View<const Real,1> ddchi_prev,
    View<const Real,2> mem_coef,
    View<const Real,3> Dfactor_k,
    View<const Real,2> xkappa,
    View<const Real,2> jacodet,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> ddchi_wd_prev,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset, bool is_rk)
{
    if(nspec_used <= 0) return;

    const int nsls = static_cast<int>(att_ddchi.extent(1));
    const int has_wd = (elem_look_up_wd.size() > 0 && ddchi_wd_prev.size() > 0) ? 1 : 0;

    gpu::metal::launch("compute_att_force_ac_kernel", nspec_used, NGLL3PAD, 0)(
        att_ddchi, ddchi_prev, mem_coef, Dfactor_k, xkappa, jacodet, conn,
        elem_look_up_wd, conn_wd, ddchi_wd_prev,
        libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset, nsls, is_rk ? 1 : 0, has_wd
    );
}

/** @brief fluid displacement at the regular (non-PML) elements (see gpu/acoustic.cu) */
void compute_displ_ac_gpu(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    View<Real,3>       displ,
    int ispec_start,
    int nspec_used,
    int offset
)
{
    if(nspec_used <= 0) {
        return;
    }

    // get shared memory size
    size_t shmem_bytes = NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    gpu::metal::launch("compute_displ_ac_kernel", nspec_used, NGLL3PAD, shmem_bytes)(
        chi, xrho, jacomat, conn,
        elem_look_up_wd, conn_wd, chi_wd,
        libgll::d_hprime.data_handle(), displ,
        ispec_start, offset
    );
}

/** @brief fluid displacement inside the PML (see gpu/acoustic.cu) */
void compute_pml_displ_ac_gpu(
    View<const Real,1> chi,
    View<const Real,2> xrho,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1> elem_look_up_wd,
    View<const int,2> conn_wd,
    View<const Real,2> chi_wd,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,3>       displ,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_N,
    View<Real,3> pml_N_rhs,
    int ispec_start,
    int nspec_used,
    int offset,
    int offset_pml,
    const bool is_rk
)
{
    if(nspec_used <= 0) {
        return;
    }

    // get shared memory size
    size_t shmem_bytes = NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    gpu::metal::launch("compute_pml_displ_ac_kernel", nspec_used, NGLL3PAD, shmem_bytes)(
        chi, xrho, jacomat, conn, 
        elem_look_up_wd, conn_wd, chi_wd, 
        pml_time_coef, Rsum, Rtrans,
        libgll::d_hprime.data_handle(), displ, pml_chi_grad, 
        pml_N, pml_N_rhs,
        ispec_start, offset, offset_pml, is_rk
    );
}

/** @brief internal force at each dof (see gpu/acoustic.cu) */
void compute_internal_force_ac_gpu(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) {
        return;
    }

    // get shared memory size
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    gpu::metal::launch("compute_internal_force_ac_kernel", nspec_used, NGLL3PAD, shmem_bytes)(
        displ, jacodet, jacomat, conn,
        libgll::d_hprimeT.data_handle(), 
        libgll::d_wgll_elem.data_handle(),
        force,
        ispec_start, offset
    );
}

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
