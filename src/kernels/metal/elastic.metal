// Metal counterpart of kernels/gpu/elastic.cu (gpu-portability plan 4.10): the
// MSL kernels (xcrun metal, __METAL_VERSION__ defined) and the Metal launchers
// (C++ compiler, -x c++), line for line with the CUDA ones.
//
// compute_internal_force_from_strain_el_kernel<Model> takes the constitutive model by value
// in CUDA. Here gpu::metal::launch expands the model through args() (its Views
// as buffers, their extents and its bools as params, in args() order, ahead of
// the other arguments), so each instance has its own buffer list: one thin
// [[kernel]] per model (host name compute_internal_force_from_strain_el_kernel_<Model>,
// gpu::metal::kernel_name), which rebuilds the model and calls the shared body.

#if defined(__METAL_VERSION__)

#include "common.h"

using namespace wsem;

#include "elastic_pml_n.h"   // the N-side PML helpers

// ---------------------------------------------------------------------------
//  compute_strain_el_kernel
// ---------------------------------------------------------------------------

/// params of compute_strain_el_kernel, in launcher order: displ(2), jacomat(4),
/// conn(2), elem_look_up_wd(1), conn_wd(2), displ_wd(3), strain(3) extents,
/// ispec_start, offset
struct strain_el_params {
    uint displ_e0, displ_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint elem_look_up_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint displ_wd_e0, displ_wd_e1, displ_wd_e2;
    uint strain_e0, strain_e1, strain_e2;
    int ispec_start, offset;
};

/**
 * @brief symmetric strain tensor (Voigt form) at every GLL point; one
 *        threadgroup per element, NGLL3PAD threads (the first NGLLEM work).
 * shmem: sh_u[3][NGLL3PAD] then sh_hp[NGLL][NGLL].
 */
[[kernel]] void compute_strain_el_kernel(
    device const float *displ_p           [[buffer(0)]],
    device const float *jacomat_p         [[buffer(1)]],
    device const int   *conn_p            [[buffer(2)]],
    device const int   *elem_look_up_wd_p [[buffer(3)]],
    device const int   *conn_wd_p         [[buffer(4)]],
    device const float *displ_wd_p        [[buffer(5)]],
    device float       *strain_p          [[buffer(6)]],
    constant float     *hprime            [[buffer(7)]],
    constant strain_el_params &p          [[buffer(8)]],
    threadgroup float  *shmem             [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *displ = displ_p;
    const uint displ_e1 = p.displ_e1;
    device const float *jacomat = jacomat_p;
    const uint jacomat_e1 = p.jacomat_e1, jacomat_e2 = p.jacomat_e2, jacomat_e3 = p.jacomat_e3;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const int *elem_look_up_wd = elem_look_up_wd_p;
    const uint elem_look_up_wd_e0 = p.elem_look_up_wd_e0;
    device const int *conn_wd = conn_wd_p;
    const uint conn_wd_e1 = p.conn_wd_e1;
    device const float *displ_wd = displ_wd_p;
    const uint displ_wd_e1 = p.displ_wd_e1, displ_wd_e2 = p.displ_wd_e2;
    device float *strain = strain_p;
    const uint strain_e1 = p.strain_e1, strain_e2 = p.strain_e2;

    // shared memory buffers for displacements and hprime
    threadgroup float *sh_u = shmem;
    threadgroup float *sh_hp = shmem + 3 * NGLL3PAD;

    const int ispec = blockIdx_x + p.ispec_start;
    const int ielem = ispec + p.offset;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    // elem_lookup is sized nspec and keyed on ispec = ielem - offset, not on ielem
    const bool has_wd = (elem_look_up_wd_e0) > 0 && elem_look_up_wd[ispec] >= 0;

    // fill shared memory with displacements at every GLL point of this element
    if (q < NGLLEM) {
        const int inode = conn[ispec * conn_e1 + q];
        for (int d = 0; d < NDIM; ++d) {
            sh_u[d * NGLL3PAD + q] = displ[inode * displ_e1 + d];
        }

        if(has_wd) {
            const int ispec_wd = elem_look_up_wd[ispec];
            const int idx = conn_wd[ispec_wd * conn_wd_e1 + q];
            if(idx >= 0) {
                // displ_wd is keyed on the face encoded in conn_wd, not on ispec_wd
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                for(int d = 0; d < NDIM; ++d) {
                    sh_u[d * NGLL3PAD + q] += displ_wd[(iface0 * displ_wd_e1 + igll2) * displ_wd_e2 + d];
                }
            }
        }
    }
    else {
        for (int d = 0; d < NDIM; ++d) {
            sh_u[d * NGLL3PAD + q] = 0;
        }
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp[r * NGLL + c] = hprime[r * NGLL + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    float dudxi[3][3];

    compute_dudxi(
        &sh_u[0], &sh_u[1 * NGLL3PAD], &sh_u[2 * NGLL3PAD],
        sh_hp,
        i, j, k, dudxi
    );

    float grad0[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a) {
        for(int n = 0; n < NDIM; ++n) {
            grad0[a][n] = dudxi[a][0] * jacomat[((ielem * jacomat_e1) * jacomat_e2 + n) * jacomat_e3 + igll3] +
                          dudxi[a][1] * jacomat[((ielem * jacomat_e1 + 1) * jacomat_e2 + n) * jacomat_e3 + igll3] +
                          dudxi[a][2] * jacomat[((ielem * jacomat_e1 + 2) * jacomat_e2 + n) * jacomat_e3 + igll3];
        }
    }

    // store strain in Voigt form at every GLL point
    if (q < NGLLEM) {
        const float onehalf = 0.5f;   // `half` is a type in MSL
        device float *st = &strain[(ispec * strain_e1) * strain_e2];
        st[q] = grad0[0][0];
        st[1 * NGLL3PAD + q] = grad0[1][1];
        st[2 * NGLL3PAD + q] = grad0[2][2];
        st[3 * NGLL3PAD + q] = onehalf * (grad0[1][2] + grad0[2][1]);
        st[4 * NGLL3PAD + q] = onehalf * (grad0[0][2] + grad0[2][0]);
        st[5 * NGLL3PAD + q] = onehalf * (grad0[0][1] + grad0[1][0]);
    }
}

// ---------------------------------------------------------------------------
//  compute_pml_strain_el_kernel
// ---------------------------------------------------------------------------

/// params of compute_pml_strain_el_kernel, in launcher order: displ(2),
/// jacomat(4), conn(2), pml_time_coef(4), Rsum(3), Rtrans(3), strain(3),
/// pml_grad(4), pml_N(4), pml_N_rhs(4) extents, ispec_start, offset,
/// offset_pml, is_rk
struct pml_strain_el_params {
    uint displ_e0, displ_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint pml_time_coef_e0, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3;
    uint Rsum_e0, Rsum_e1, Rsum_e2;
    uint Rtrans_e0, Rtrans_e1, Rtrans_e2;
    uint strain_e0, strain_e1, strain_e2;
    uint pml_grad_e0, pml_grad_e1, pml_grad_e2, pml_grad_e3;
    uint pml_N_e0, pml_N_e1, pml_N_e2, pml_N_e3;
    uint pml_N_rhs_e0, pml_N_rhs_e1, pml_N_rhs_e2, pml_N_rhs_e3;
    int ispec_start, offset, offset_pml;
    int is_rk;
};

/**
 * @brief strain (Voigt form) of the PML elements, advancing the memory tensor N.
 * shmem: sh_u[3][NGLL3PAD] then sh_hp[NGLL][NGLL].
 */
[[kernel]] void compute_pml_strain_el_kernel(
    device const float *displ_p         [[buffer(0)]],
    device const float *jacomat_p       [[buffer(1)]],
    device const int   *conn_p          [[buffer(2)]],
    device const float *pml_time_coef_p [[buffer(3)]],
    device const float *Rsum_p          [[buffer(4)]],
    device const float *Rtrans_p        [[buffer(5)]],
    device float       *strain_p        [[buffer(6)]],
    device float       *pml_grad_p      [[buffer(7)]],
    device float       *pml_N_p         [[buffer(8)]],
    device float       *pml_N_rhs_p     [[buffer(9)]],
    constant float     *hprime          [[buffer(10)]],
    constant pml_strain_el_params &p    [[buffer(11)]],
    threadgroup float  *shmem           [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    device const float *displ = displ_p;
    const uint displ_e1 = p.displ_e1;
    device const float *jacomat = jacomat_p;
    const uint jacomat_e1 = p.jacomat_e1, jacomat_e2 = p.jacomat_e2, jacomat_e3 = p.jacomat_e3;
    device const int *conn = conn_p;
    const uint conn_e1 = p.conn_e1;
    device const float *pml_time_coef = pml_time_coef_p;
    const uint pml_time_coef_e1 = p.pml_time_coef_e1, pml_time_coef_e2 = p.pml_time_coef_e2, pml_time_coef_e3 = p.pml_time_coef_e3;
    device const float *Rsum = Rsum_p;
    const uint Rsum_e1 = p.Rsum_e1, Rsum_e2 = p.Rsum_e2;
    device const float *Rtrans = Rtrans_p;
    const uint Rtrans_e1 = p.Rtrans_e1, Rtrans_e2 = p.Rtrans_e2;
    device float *strain = strain_p;
    const uint strain_e1 = p.strain_e1, strain_e2 = p.strain_e2;
    device float *pml_grad = pml_grad_p;
    const uint pml_grad_e1 = p.pml_grad_e1, pml_grad_e2 = p.pml_grad_e2, pml_grad_e3 = p.pml_grad_e3;
    device float *pml_N = pml_N_p;
    const uint pml_N_e1 = p.pml_N_e1, pml_N_e2 = p.pml_N_e2, pml_N_e3 = p.pml_N_e3;
    device float *pml_N_rhs = pml_N_rhs_p;
    const uint pml_N_rhs_e1 = p.pml_N_rhs_e1, pml_N_rhs_e2 = p.pml_N_rhs_e2, pml_N_rhs_e3 = p.pml_N_rhs_e3;

    // shared memory buffers for displacements and hprime
    threadgroup float *sh_u = shmem;
    threadgroup float *sh_hp = shmem + 3 * NGLL3PAD;

    const int ispec = blockIdx_x + p.ispec_start;
    const int ispec_pml = ispec - p.offset_pml;
    const int ielem = ispec + p.offset;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    // fill shared memory with displacements at every GLL point of this element
    if (q < NGLLEM) {
        const int inode = conn[ispec * conn_e1 + q];
        for (int d = 0; d < NDIM; ++d) {
            sh_u[d * NGLL3PAD + q] = displ[inode * displ_e1 + d];
        }
    }
    else {
        for (int d = 0; d < NDIM; ++d) {
            sh_u[d * NGLL3PAD + q] = 0;
        }
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp[r * NGLL + c] = hprime[r * NGLL + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    float dudxi[3][3];

    compute_dudxi(
        &sh_u[0], &sh_u[1 * NGLL3PAD], &sh_u[2 * NGLL3PAD],
        sh_hp,
        i, j, k, dudxi
    );

    float grad0[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a) {
        for(int n = 0; n < NDIM; ++n) {
            grad0[a][n] = dudxi[a][0] * jacomat[((ielem * jacomat_e1) * jacomat_e2 + n) * jacomat_e3 + igll3] +
                          dudxi[a][1] * jacomat[((ielem * jacomat_e1 + 1) * jacomat_e2 + n) * jacomat_e3 + igll3] +
                          dudxi[a][2] * jacomat[((ielem * jacomat_e1 + 2) * jacomat_e2 + n) * jacomat_e3 + igll3];
        }
    }

    if(q < NGLLEM) {
        if (!p.is_rk) {
            // update N from grad and grad_prev, then save grad to grad_prev
            update_pml_N_dev(ispec_pml, q, pml_grad, pml_grad_e1, pml_grad_e2, pml_grad_e3, grad0, pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3, pml_N, pml_N_e1, pml_N_e2, pml_N_e3);
        }
        else {
            // right-hand side of the PML memory variable N
            compute_N_rhs(ispec_pml, q, grad0, pml_time_coef, pml_time_coef_e1, pml_time_coef_e2, pml_time_coef_e3, pml_N, pml_N_e1, pml_N_e2, pml_N_e3, pml_N_rhs, pml_N_rhs_e1, pml_N_rhs_e2, pml_N_rhs_e3);
        }

        // stretched gradient at every GLL point
        compute_pml_grad_dev(
            ispec_pml, q, pml_N, pml_N_e1, pml_N_e2, pml_N_e3,
            &Rsum[(ispec_pml * Rsum_e1) * Rsum_e2], &Rtrans[(ispec_pml * Rtrans_e1) * Rtrans_e2],
            grad0
        );
    }

    // store strain in Voigt form at every GLL point
    if (q < NGLLEM) {
        const float onehalf = 0.5f;   // `half` is a type in MSL
        device float *st = &strain[(ispec * strain_e1) * strain_e2];
        st[q] = grad0[0][0];
        st[1 * NGLL3PAD + q] = grad0[1][1];
        st[2 * NGLL3PAD + q] = grad0[2][2];
        st[3 * NGLL3PAD + q] = onehalf * (grad0[1][2] + grad0[2][1]);
        st[4 * NGLL3PAD + q] = onehalf * (grad0[0][2] + grad0[2][0]);
        st[5 * NGLL3PAD + q] = onehalf * (grad0[0][1] + grad0[1][0]);
    }
}

// ---------------------------------------------------------------------------
//  compute_internal_force_from_strain_el_kernel<Model>
// ---------------------------------------------------------------------------

/**
 * @brief elastic internal force at the GLL points, scattered to the nodes: the
 *        body of compute_internal_force_from_strain_el_kernel<Model>, line for line. One
 *        threadgroup per element; thread q owns GLL point q and accumulates
 *        tempx/tempy/tempz across the three NDIM stages.
 * shmem: sh_u[3][NGLL3PAD] then sh_hpT[NGLL][NGLL].
 */
template <typename ConstitutiveModel>
static inline void internal_force_from_strain_el(
    ConstitutiveModel model,
    device const float *strain, uint strain_e1, uint strain_e2,
    device const float *jacodet, uint jacodet_e1,
    device const float *jacomat, uint jacomat_e1, uint jacomat_e2, uint jacomat_e3,
    device const int *conn, uint conn_e1,
    device float *force, uint force_e1,
    int ispec_start, int offset,
    constant float *hprimeT,
    constant float *wgll3d,
    threadgroup float *shmem, uint threadIdx_x, uint blockIdx_x)
{
    threadgroup float *sh_u = shmem;
    threadgroup float *sh_hpT = shmem + 3 * NGLL3PAD;

    const int ispec = blockIdx_x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;

    float exx = strain[(ispec * strain_e1) * strain_e2 + igll3];
    float eyy = strain[(ispec * strain_e1 + 1) * strain_e2 + igll3];
    float ezz = strain[(ispec * strain_e1 + 2) * strain_e2 + igll3];
    float eyz = strain[(ispec * strain_e1 + 3) * strain_e2 + igll3];
    float exz = strain[(ispec * strain_e1 + 4) * strain_e2 + igll3];
    float exy = strain[(ispec * strain_e1 + 5) * strain_e2 + igll3];
    float sxx = 0, syy = 0, szz = 0, syz = 0, sxz = 0, sxy = 0;

    // padding threads clamp onto igll3 = NGLLEM-1: a stateful law must not run there
    if (q < NGLLEM) {
        model.compute_stress(
            ispec, igll3,
            exx, eyy, ezz, eyz, exz, exy,
            sxx, syy, szz, syz, sxz, sxy
        );
    }

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;
    const int inode = conn[ispec * conn_e1 + igll3];

    // fill sh_hpT with hprimeT for this element
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hpT[r * NGLL + c] = hprimeT[r * NGLL + c];
    }

    float tempx = 0, tempy = 0, tempz = 0;
    float weight = jacodet[ielem * jacodet_e1 + igll3] * wgll3d[igll3];

    for (int ic = 0; ic < NDIM; ++ic) {
        const float j0x = jacomat[((ielem * jacomat_e1 + ic) * jacomat_e2) * jacomat_e3 + igll3];
        const float j0y = jacomat[((ielem * jacomat_e1 + ic) * jacomat_e2 + 1) * jacomat_e3 + igll3];
        const float j0z = jacomat[((ielem * jacomat_e1 + ic) * jacomat_e2 + 2) * jacomat_e3 + igll3];

        if (q < NGLLEM) {
            sh_u[q] = (sxx * j0x + sxy * j0y + sxz * j0z) * weight;
            sh_u[1 * NGLL3PAD + q] = (sxy * j0x + syy * j0y + syz * j0z) * weight;
            sh_u[2 * NGLL3PAD + q] = (sxz * j0x + syz * j0y + szz * j0z) * weight;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dx, dy, dz;
        compute_dudxi_single(
            &sh_u[0], &sh_u[1 * NGLL3PAD], &sh_u[2 * NGLL3PAD], sh_hpT, i, j, k, ic, dx, dy, dz
        );
        tempx += dx;
        tempy += dy;
        tempz += dz;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q < NGLLEM) {
        bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);

        if(is_on_edge) {
            // shared with neighboring elements: atomic
            atomic_add(&force[inode * force_e1], -tempx);
            atomic_add(&force[inode * force_e1 + 1], -tempy);
            atomic_add(&force[inode * force_e1 + 2], -tempz);
        }
        else {
            // owned by this element alone
            force[inode * force_e1] -= tempx;
            force[inode * force_e1 + 1] -= tempy;
            force[inode * force_e1 + 2] -= tempz;
        }
    }
}

/// params of compute_internal_force_from_strain_el_kernel<LinearElastic>, in launcher order:
/// the model (mu(2), kappa(2), c21(3) extents, anisotropy), strain(3), jacodet(2),
/// jacomat(4), conn(2), force(2) extents, ispec_start, offset
struct internal_force_from_strain_el_LinearElastic_params {
    uint mu_e0, mu_e1;
    uint kappa_e0, kappa_e1;
    uint c21_e0, c21_e1, c21_e2;
    int anisotropy;
    uint strain_e0, strain_e1, strain_e2;
    uint jacodet_e0, jacodet_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint force_e0, force_e1;
    int ispec_start, offset;
};

/// compute_internal_force_from_strain_el_kernel<LinearElastic>
[[host_name("compute_internal_force_from_strain_el_kernel_LinearElastic")]] [[kernel]]
void compute_internal_force_from_strain_el_kernel_LinearElastic(
    device const float *mu_p      [[buffer(0)]],
    device const float *kappa_p   [[buffer(1)]],
    device const float *c21_p     [[buffer(2)]],
    device const float *strain_p  [[buffer(3)]],
    device const float *jacodet_p [[buffer(4)]],
    device const float *jacomat_p [[buffer(5)]],
    device const int   *conn_p    [[buffer(6)]],
    device float       *force_p   [[buffer(7)]],
    constant float     *hprimeT   [[buffer(8)]],
    constant float     *wgll3d    [[buffer(9)]],
    constant internal_force_from_strain_el_LinearElastic_params &p [[buffer(10)]],
    threadgroup float  *shmem     [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const LinearElastic model{
        mu_p, p.mu_e1,
        kappa_p, p.kappa_e1,
        c21_p, p.c21_e1, p.c21_e2,
        p.anisotropy != 0};
    internal_force_from_strain_el(model,
        strain_p, p.strain_e1, p.strain_e2,
        jacodet_p, p.jacodet_e1,
        jacomat_p, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3,
        conn_p, p.conn_e1,
        force_p, p.force_e1,
        p.ispec_start, p.offset, hprimeT, wgll3d, shmem, threadIdx_x, blockIdx_x);
}

/// params of compute_internal_force_from_strain_el_kernel<ViscoElastic>, in launcher order:
/// the model (scale_k(2), scale_m(2), xkappa(2), xmu(2), Dfac_k(3), Dfac_m(3),
/// att_eps(4), att_eps_rhs(4), mem_coef(2) extents, is_rk, c21(3) extents,
/// anisotropy), strain(3), jacodet(2), jacomat(4), conn(2), force(2) extents,
/// ispec_start, offset
struct internal_force_from_strain_el_ViscoElastic_params {
    uint scale_k_e0, scale_k_e1;
    uint scale_m_e0, scale_m_e1;
    uint xkappa_e0, xkappa_e1;
    uint xmu_e0, xmu_e1;
    uint Dfac_k_e0, Dfac_k_e1, Dfac_k_e2;
    uint Dfac_m_e0, Dfac_m_e1, Dfac_m_e2;
    uint att_eps_e0, att_eps_e1, att_eps_e2, att_eps_e3;
    uint att_eps_rhs_e0, att_eps_rhs_e1, att_eps_rhs_e2, att_eps_rhs_e3;
    uint mem_coef_e0, mem_coef_e1;
    int is_rk;
    uint c21_e0, c21_e1, c21_e2;
    int anisotropy;
    uint strain_e0, strain_e1, strain_e2;
    uint jacodet_e0, jacodet_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint force_e0, force_e1;
    int ispec_start, offset;
};

/// compute_internal_force_from_strain_el_kernel<ViscoElastic>
[[host_name("compute_internal_force_from_strain_el_kernel_ViscoElastic")]] [[kernel]]
void compute_internal_force_from_strain_el_kernel_ViscoElastic(
    device const float *scale_k_p     [[buffer(0)]],
    device const float *scale_m_p     [[buffer(1)]],
    device const float *xkappa_p      [[buffer(2)]],
    device const float *xmu_p         [[buffer(3)]],
    device const float *Dfac_k_p      [[buffer(4)]],
    device const float *Dfac_m_p      [[buffer(5)]],
    device float       *att_eps_p     [[buffer(6)]],
    device float       *att_eps_rhs_p [[buffer(7)]],
    device const float *mem_coef_p    [[buffer(8)]],
    device const float *c21_p         [[buffer(9)]],
    device const float *strain_p      [[buffer(10)]],
    device const float *jacodet_p     [[buffer(11)]],
    device const float *jacomat_p     [[buffer(12)]],
    device const int   *conn_p        [[buffer(13)]],
    device float       *force_p       [[buffer(14)]],
    constant float     *hprimeT       [[buffer(15)]],
    constant float     *wgll3d        [[buffer(16)]],
    constant internal_force_from_strain_el_ViscoElastic_params &p [[buffer(17)]],
    threadgroup float  *shmem         [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const ViscoElastic model{
        scale_k_p, p.scale_k_e1,
        scale_m_p, p.scale_m_e1,
        xkappa_p, p.xkappa_e1,
        xmu_p, p.xmu_e1,
        Dfac_k_p, p.Dfac_k_e1, p.Dfac_k_e2,
        Dfac_m_p, p.Dfac_m_e1, p.Dfac_m_e2,
        att_eps_p, p.att_eps_e1, p.att_eps_e2, p.att_eps_e3,
        att_eps_rhs_p, p.att_eps_rhs_e1, p.att_eps_rhs_e2, p.att_eps_rhs_e3,
        mem_coef_p, p.mem_coef_e1,
        p.is_rk != 0,
        c21_p, p.c21_e1, p.c21_e2,
        p.anisotropy != 0};
    internal_force_from_strain_el(model,
        strain_p, p.strain_e1, p.strain_e2,
        jacodet_p, p.jacodet_e1,
        jacomat_p, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3,
        conn_p, p.conn_e1,
        force_p, p.force_e1,
        p.ispec_start, p.offset, hprimeT, wgll3d, shmem, threadIdx_x, blockIdx_x);
}

// ---------------------------------------------------------------------------
//  compute_internal_force_el_kernel<Model>
// ---------------------------------------------------------------------------

/**
 * @brief merged compute_strain_el_kernel + compute_internal_force_from_strain_el_kernel<Model>:
 *        the body of gpu/elastic.cu's compute_internal_force_el_kernel, line for line.
 *        The strain is written, and the stress is formed from it in registers.
 *        jacomat and the weight are loaded once, before the first barrier.
 * shmem: sh_u[3][NGLL3PAD], sh_hp[NGLL][NGLL], sh_hpT[NGLL][NGLL].
 */
template <typename ConstitutiveModel>
static inline void internal_force_el(
    ConstitutiveModel model,
    device const float *displ, uint displ_e1,
    device const float *jacodet, uint jacodet_e1,
    device const float *jacomat, uint jacomat_e1, uint jacomat_e2, uint jacomat_e3,
    device const int *conn, uint conn_e1,
    device const int *elem_look_up_wd, uint elem_look_up_wd_e0,
    device const int *conn_wd, uint conn_wd_e1,
    device const float *displ_wd, uint displ_wd_e1, uint displ_wd_e2,
    device float *strain, uint strain_e1, uint strain_e2,
    device float *force, uint force_e1,
    int ispec_start, int offset,
    constant float *hprime,
    constant float *hprimeT,
    constant float *wgll3d,
    threadgroup float *shmem, uint threadIdx_x, uint blockIdx_x)
{
    threadgroup float *sh_u = shmem;
    threadgroup float *sh_hp = shmem + 3 * NGLL3PAD;
    threadgroup float *sh_hpT = sh_hp + NGLL2;

    const int ispec = blockIdx_x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx_x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    // elem_lookup is sized nspec and keyed on ispec = ielem - offset, not on ielem
    const bool has_wd = (elem_look_up_wd_e0) > 0 && elem_look_up_wd[ispec] >= 0;
    const int inode = conn[ispec * conn_e1 + igll3];

    // per-point geometry, loaded before the barrier and kept in registers
    float J[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a)
    for(int n = 0; n < NDIM; ++n) J[a][n] = jacomat[((ielem * jacomat_e1 + a) * jacomat_e2 + n) * jacomat_e3 + igll3];
    const float weight = jacodet[ielem * jacodet_e1 + igll3] * wgll3d[igll3];

    // ---- strain stage (compute_strain_el_kernel)
    if (q < NGLLEM) {
        for (int d = 0; d < NDIM; ++d) {
            sh_u[d * NGLL3PAD + q] = displ[inode * displ_e1 + d];
        }
        if(has_wd) {
            const int ispec_wd = elem_look_up_wd[ispec];
            const int idx = conn_wd[ispec_wd * conn_wd_e1 + q];
            if(idx >= 0) {
                // displ_wd is keyed on the face encoded in conn_wd, not on ispec_wd
                int iface0 = idx / NGLL2;
                int igll2 = idx - iface0 * NGLL2;
                for(int d = 0; d < NDIM; ++d) {
                    sh_u[d * NGLL3PAD + q] += displ_wd[(iface0 * displ_wd_e1 + igll2) * displ_wd_e2 + d];
                }
            }
        }
    }
    else {
        for (int d = 0; d < NDIM; ++d) {
            sh_u[d * NGLL3PAD + q] = 0;
        }
    }
    if (q < NGLL2) {
        const int r = q / NGLL;
        const int c = q - r * NGLL;
        sh_hp[r * NGLL + c] = hprime[r * NGLL + c];
        sh_hpT[r * NGLL + c] = hprimeT[r * NGLL + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    float dudxi[3][3];
    compute_dudxi(
        &sh_u[0], &sh_u[1 * NGLL3PAD], &sh_u[2 * NGLL3PAD],
        sh_hp,
        i, j, k, dudxi
    );

    float grad0[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a)
    for(int n = 0; n < NDIM; ++n)
        grad0[a][n] = dudxi[a][0] * J[0][n] + dudxi[a][1] * J[1][n] + dudxi[a][2] * J[2][n];

    const float onehalf = 0.5f;   // `half` is a type in MSL
    const float exx = grad0[0][0];
    const float eyy = grad0[1][1];
    const float ezz = grad0[2][2];
    const float eyz = onehalf * (grad0[1][2] + grad0[2][1]);
    const float exz = onehalf * (grad0[0][2] + grad0[2][0]);
    const float exy = onehalf * (grad0[0][1] + grad0[1][0]);

    if (q < NGLLEM) {
        device float *st = &strain[(ispec * strain_e1) * strain_e2];
        st[q] = exx;
        st[1 * NGLL3PAD + q] = eyy;
        st[2 * NGLL3PAD + q] = ezz;
        st[3 * NGLL3PAD + q] = eyz;
        st[4 * NGLL3PAD + q] = exz;
        st[5 * NGLL3PAD + q] = exy;
    }

    // ---- force stage (compute_internal_force_from_strain_el_kernel), stress from the registers;
    // padding threads clamp onto igll3 = NGLLEM-1: a stateful law must not run there
    float sxx = 0, syy = 0, szz = 0, syz = 0, sxz = 0, sxy = 0;
    if (q < NGLLEM) {
        model.compute_stress(
            ispec, igll3,
            exx, eyy, ezz, eyz, exz, exy,
            sxx, syy, szz, syz, sxz, sxy
        );
    }

    // every thread must be done reading sh_u before it is overwritten
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tempx = 0, tempy = 0, tempz = 0;
    for (int ic = 0; ic < NDIM; ++ic) {
        if (q < NGLLEM) {
            sh_u[q] = (sxx * J[ic][0] + sxy * J[ic][1] + sxz * J[ic][2]) * weight;
            sh_u[1 * NGLL3PAD + q] = (sxy * J[ic][0] + syy * J[ic][1] + syz * J[ic][2]) * weight;
            sh_u[2 * NGLL3PAD + q] = (sxz * J[ic][0] + syz * J[ic][1] + szz * J[ic][2]) * weight;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dx, dy, dz;
        compute_dudxi_single(
            &sh_u[0], &sh_u[1 * NGLL3PAD], &sh_u[2 * NGLL3PAD], sh_hpT, i, j, k, ic, dx, dy, dz
        );
        tempx += dx;
        tempy += dy;
        tempz += dz;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q < NGLLEM) {
        bool is_on_edge = (k == 0 || k == NGLL-1 || j == 0 || j == NGLL-1 || i == 0 || i == NGLL-1);
        if(is_on_edge) {
            atomic_add(&force[inode * force_e1], -tempx);
            atomic_add(&force[inode * force_e1 + 1], -tempy);
            atomic_add(&force[inode * force_e1 + 2], -tempz);
        }
        else {
            force[inode * force_e1] -= tempx;
            force[inode * force_e1 + 1] -= tempy;
            force[inode * force_e1 + 2] -= tempz;
        }
    }
}

/// params of compute_internal_force_el_kernel<LinearElastic>: the model (mu(2),
/// kappa(2), c21(3) extents, anisotropy), then displ(2), jacodet(2), jacomat(4),
/// conn(2), elem_look_up_wd(1), conn_wd(2), displ_wd(3), strain(3), force(2)
/// extents, ispec_start, offset
struct internal_force_el_LinearElastic_params {
    uint mu_e0, mu_e1;
    uint kappa_e0, kappa_e1;
    uint c21_e0, c21_e1, c21_e2;
    int anisotropy;
    uint displ_e0, displ_e1;
    uint jacodet_e0, jacodet_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint elem_look_up_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint displ_wd_e0, displ_wd_e1, displ_wd_e2;
    uint strain_e0, strain_e1, strain_e2;
    uint force_e0, force_e1;
    int ispec_start, offset;
};

/// compute_internal_force_el_kernel<LinearElastic>
[[host_name("compute_internal_force_el_kernel_LinearElastic")]] [[kernel]]
void compute_internal_force_el_kernel_LinearElastic(
    device const float *mu_p      [[buffer(0)]],
    device const float *kappa_p   [[buffer(1)]],
    device const float *c21_p     [[buffer(2)]],
    device const float *displ_p           [[buffer(3)]],
    device const float *jacodet_p         [[buffer(4)]],
    device const float *jacomat_p         [[buffer(5)]],
    device const int   *conn_p            [[buffer(6)]],
    device const int   *elem_look_up_wd_p [[buffer(7)]],
    device const int   *conn_wd_p         [[buffer(8)]],
    device const float *displ_wd_p        [[buffer(9)]],
    device float       *strain_p          [[buffer(10)]],
    device float       *force_p           [[buffer(11)]],
    constant float     *hprime            [[buffer(12)]],
    constant float     *hprimeT           [[buffer(13)]],
    constant float     *wgll3d            [[buffer(14)]],
    constant internal_force_el_LinearElastic_params &p [[buffer(15)]],
    threadgroup float  *shmem     [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const LinearElastic model{
        mu_p, p.mu_e1,
        kappa_p, p.kappa_e1,
        c21_p, p.c21_e1, p.c21_e2,
        p.anisotropy != 0};
    internal_force_el(model,
        displ_p, p.displ_e1,
        jacodet_p, p.jacodet_e1,
        jacomat_p, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3,
        conn_p, p.conn_e1,
        elem_look_up_wd_p, p.elem_look_up_wd_e0,
        conn_wd_p, p.conn_wd_e1,
        displ_wd_p, p.displ_wd_e1, p.displ_wd_e2,
        strain_p, p.strain_e1, p.strain_e2,
        force_p, p.force_e1,
        p.ispec_start, p.offset, hprime, hprimeT, wgll3d, shmem, threadIdx_x, blockIdx_x);
}

/// params of compute_internal_force_el_kernel<ViscoElastic>: the model, as in
/// internal_force_from_strain_el_ViscoElastic_params, then the same fields as
/// internal_force_el_LinearElastic_params after the model's
struct internal_force_el_ViscoElastic_params {
    uint scale_k_e0, scale_k_e1;
    uint scale_m_e0, scale_m_e1;
    uint xkappa_e0, xkappa_e1;
    uint xmu_e0, xmu_e1;
    uint Dfac_k_e0, Dfac_k_e1, Dfac_k_e2;
    uint Dfac_m_e0, Dfac_m_e1, Dfac_m_e2;
    uint att_eps_e0, att_eps_e1, att_eps_e2, att_eps_e3;
    uint att_eps_rhs_e0, att_eps_rhs_e1, att_eps_rhs_e2, att_eps_rhs_e3;
    uint mem_coef_e0, mem_coef_e1;
    int is_rk;
    uint c21_e0, c21_e1, c21_e2;
    int anisotropy;
    uint displ_e0, displ_e1;
    uint jacodet_e0, jacodet_e1;
    uint jacomat_e0, jacomat_e1, jacomat_e2, jacomat_e3;
    uint conn_e0, conn_e1;
    uint elem_look_up_wd_e0;
    uint conn_wd_e0, conn_wd_e1;
    uint displ_wd_e0, displ_wd_e1, displ_wd_e2;
    uint strain_e0, strain_e1, strain_e2;
    uint force_e0, force_e1;
    int ispec_start, offset;
};

/// compute_internal_force_el_kernel<ViscoElastic>
[[host_name("compute_internal_force_el_kernel_ViscoElastic")]] [[kernel]]
void compute_internal_force_el_kernel_ViscoElastic(
    device const float *scale_k_p     [[buffer(0)]],
    device const float *scale_m_p     [[buffer(1)]],
    device const float *xkappa_p      [[buffer(2)]],
    device const float *xmu_p         [[buffer(3)]],
    device const float *Dfac_k_p      [[buffer(4)]],
    device const float *Dfac_m_p      [[buffer(5)]],
    device float       *att_eps_p     [[buffer(6)]],
    device float       *att_eps_rhs_p [[buffer(7)]],
    device const float *mem_coef_p    [[buffer(8)]],
    device const float *c21_p         [[buffer(9)]],
    device const float *displ_p           [[buffer(10)]],
    device const float *jacodet_p         [[buffer(11)]],
    device const float *jacomat_p         [[buffer(12)]],
    device const int   *conn_p            [[buffer(13)]],
    device const int   *elem_look_up_wd_p [[buffer(14)]],
    device const int   *conn_wd_p         [[buffer(15)]],
    device const float *displ_wd_p        [[buffer(16)]],
    device float       *strain_p          [[buffer(17)]],
    device float       *force_p           [[buffer(18)]],
    constant float     *hprime            [[buffer(19)]],
    constant float     *hprimeT           [[buffer(20)]],
    constant float     *wgll3d            [[buffer(21)]],
    constant internal_force_el_ViscoElastic_params &p [[buffer(22)]],
    threadgroup float  *shmem         [[threadgroup(0)]],
    uint threadIdx_x [[thread_position_in_threadgroup]],
    uint blockIdx_x  [[threadgroup_position_in_grid]])
{
    const ViscoElastic model{
        scale_k_p, p.scale_k_e1,
        scale_m_p, p.scale_m_e1,
        xkappa_p, p.xkappa_e1,
        xmu_p, p.xmu_e1,
        Dfac_k_p, p.Dfac_k_e1, p.Dfac_k_e2,
        Dfac_m_p, p.Dfac_m_e1, p.Dfac_m_e2,
        att_eps_p, p.att_eps_e1, p.att_eps_e2, p.att_eps_e3,
        att_eps_rhs_p, p.att_eps_rhs_e1, p.att_eps_rhs_e2, p.att_eps_rhs_e3,
        mem_coef_p, p.mem_coef_e1,
        p.is_rk != 0,
        c21_p, p.c21_e1, p.c21_e2,
        p.anisotropy != 0};
    internal_force_el(model,
        displ_p, p.displ_e1,
        jacodet_p, p.jacodet_e1,
        jacomat_p, p.jacomat_e1, p.jacomat_e2, p.jacomat_e3,
        conn_p, p.conn_e1,
        elem_look_up_wd_p, p.elem_look_up_wd_e0,
        conn_wd_p, p.conn_wd_e1,
        displ_wd_p, p.displ_wd_e1, p.displ_wd_e2,
        strain_p, p.strain_e1, p.strain_e2,
        force_p, p.force_e1,
        p.ispec_start, p.offset, hprime, hprimeT, wgll3d, shmem, threadIdx_x, blockIdx_x);
}


#else // the launchers

#include "kernels/metal/common.h"
#include "share/quadrature/libgll.hpp"
#include "kernels/constituitive.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
using gpu::NGLL3PAD;

/** @brief strain (Voigt form) at every GLL point of the regular elements (see gpu/elastic.cu) */
void compute_strain_el_gpu(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const int,1> elem_look_up_wd,
                       View<const int,2> conn_wd,
                       View<const Real,3> displ_wd,
                       View<Real,3> strain,
                       int ispec_start, int nspec_used,
                       int offset
)
{

    if (nspec_used <= 0) return;

    // bytes of shared memory for sh_u[3][NGLL3PAD] + sh_hp[NGLL][NGLL]
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    gpu::metal::launch("compute_strain_el_kernel", nspec_used, NGLL3PAD, shmem_bytes)(
        displ, jacomat, conn,
        elem_look_up_wd, conn_wd, displ_wd,
        strain,
        ispec_start, offset,
        libgll::d_hprime.data_handle()
    );
}

/** @brief strain (Voigt form) of the PML elements, advancing N (see gpu/elastic.cu) */
void compute_pml_strain_el_gpu(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const Real,4> pml_time_coef,
                       View<const Real,3> Rsum,
                       View<const Real,3> Rtrans,
                       View<Real,3> strain,
                       View<Real,4> pml_grad,
                       View<Real,4> pml_N,
                       View<Real,4> pml_N_rhs,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml,
                       const bool is_rk)
{
    if (nspec_used <= 0) return;

    // bytes of shared memory for sh_u[3][NGLL3PAD] + sh_hp[NGLL][NGLL]
    size_t shmem_bytes = NDIM * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    gpu::metal::launch("compute_pml_strain_el_kernel", nspec_used, NGLL3PAD, shmem_bytes)(
        displ, jacomat, conn,
        pml_time_coef, Rsum, Rtrans, strain, pml_grad, pml_N, pml_N_rhs,
        ispec_start, offset, offset_pml, is_rk,
        libgll::d_hprime.data_handle()
    );
}

/** @brief elastic internal force at each dof (see gpu/elastic.cu) */
template<typename ConstitutiveModel>
void compute_internal_force_from_strain_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
{
    static_assert(NDIM == 3, "compute_internal_force_from_strain_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    size_t shmem_bytes = 3 * NGLL3PAD * sizeof(Real);
    shmem_bytes += NGLL * NGLL * sizeof(Real);

    gpu::metal::launch(gpu::metal::kernel_name<ConstitutiveModel>("compute_internal_force_from_strain_el_kernel"), nspec_used, NGLL3PAD,shmem_bytes)(
        model, strain, jacodet, jacomat, conn, force,
        ispec_start, offset,
        libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle() // 1-D GLL weights wgll[i/j/k]; NOT the per-point d_wgll_elem products
    );
}

// the constitutive models in use, as in gpu/elastic.cu
template void compute_internal_force_from_strain_el_gpu<LinearElastic>(
    const LinearElastic& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset);
template void compute_internal_force_from_strain_el_gpu<ViscoElastic>(
    const ViscoElastic& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset);

/** @brief strain and internal force of the regular elements in one kernel (see gpu/elastic.cu) */
template<typename ConstitutiveModel>
void compute_internal_force_el_gpu(
    const ConstitutiveModel& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3>       strain,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset)
{
    static_assert(NDIM == 3, "compute_internal_force_el is hardcoded for NDIM == 3");

    if (nspec_used <= 0) return;

    // sh_u[3][NGLL3PAD] + sh_hp + sh_hpT
    const size_t shmem_bytes = (3 * NGLL3PAD + 2 * NGLL * NGLL) * sizeof(Real);

    gpu::metal::launch(gpu::metal::kernel_name<ConstitutiveModel>("compute_internal_force_el_kernel"), nspec_used, NGLL3PAD, shmem_bytes)(
        model, displ, jacodet, jacomat, conn,
        elem_look_up_wd, conn_wd, displ_wd,
        strain, force, ispec_start, offset,
        libgll::d_hprime.data_handle(),
        libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle()
    );
}

template void compute_internal_force_el_gpu<LinearElastic>(
    const LinearElastic& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3>       strain,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset);
template void compute_internal_force_el_gpu<ViscoElastic>(
    const ViscoElastic& model,
    View<const Real,2> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<const int,1>  elem_look_up_wd,
    View<const int,2>  conn_wd,
    View<const Real,3> displ_wd,
    View<Real,3>       strain,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset);

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
