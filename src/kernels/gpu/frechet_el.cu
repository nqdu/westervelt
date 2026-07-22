#include "constants.hpp"
#include "tensor.hpp"
#include "kernels/gpu/common.cuh"

namespace WaveSem3D {

namespace kernels {

using constants::NGLLEM;
using constants::NDIM;
using gpu::NGLL3PAD;
using constants::NGLLSF;

namespace {

// One CUDA block handles one element; blockDim.x == gpu::NGLL3PAD threads, of
// which only the first NGLLEM participate (the rest index into the padded tail
// of the device arrays, so they simply return).

__device__ __forceinline__
void load_eps_voigt(View<const Real,3>& eps, int ispec, int q,
                    Real& exx, Real& eyy, Real& ezz,
                    Real& eyz, Real& exz, Real& exy)
{
    // Voigt ordering used throughout kernels: [xx, yy, zz, yz, xz, xy].
    exx = eps(ispec, 0, q);
    eyy = eps(ispec, 1, q);
    ezz = eps(ispec, 2, q);
    eyz = eps(ispec, 3, q);
    exz = eps(ispec, 4, q);
    exy = eps(ispec, 5, q);
}

__global__ void compute_rho_kl_el_kernel(
    Real dt,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    const int inode = conn(ispec, q);
    const Real x = xrho(ispec, q);

    Real s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_displ(inode, d) * a_accel(inode, d) * x * dt;
    }
    rho_kl(ispec, q) += s * x;
}


__global__ void compute_hess_kl_el_kernel(
    Real dt,
    View<const int,2> conn,
    View<const Real,2> b_accel,
    View<const Real,2> a_accel,
    View<Real,2> hess_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    const int inode = conn(ispec, q);

    Real s = 0;
    for (int d = 0; d < NDIM; ++d) {
        s += b_accel(inode, d) * a_accel(inode, d) * dt;
    }
    hess_kl(ispec, q) += s;
}


__global__ void compute_noatt_kl_iso_el_kernel(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
    Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
    load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
    load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

    const Real mu = xmu(ispec, q);
    const Real kappa = xkappa(ispec, q);

    const Real b_div = b_exx + b_eyy + b_ezz;
    const Real a_div = a_exx + a_eyy + a_ezz;

    // Isotropic split: volumetric (kappa) sensitivity depends on trace-strain product.
    kappa_kl(ispec, q) += -dt * kappa * b_div * a_div;

    // Deviatoric (mu) term uses tensor inner product with engineering-shear convention.
    mu_kl(ispec, q) += -dt * Real(2.0) * mu *
        (a_exx * b_exx + a_eyy * b_eyy + a_ezz * b_ezz
        + Real(2.0) * (a_exz * b_exz + a_exy * b_exy + a_eyz * b_eyz)
        - Real(1.0 / 3.0) * b_div * a_div);
}


__global__ void compute_noatt_kl_aniso_el_kernel(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<Real,3> cij_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
    Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
    load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
    load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

    // 21 stored entries correspond to upper-triangular C_ij in 6x6 Voigt form.
    cij_kl(ispec, 0,  q) += -dt * a_exx * b_exx;
    cij_kl(ispec, 1,  q) += -dt * a_exx * b_eyy;
    cij_kl(ispec, 2,  q) += -dt * a_exx * b_ezz;
    cij_kl(ispec, 3,  q) += -dt * a_exx * b_eyz;
    cij_kl(ispec, 4,  q) += -dt * a_exx * b_exz;
    cij_kl(ispec, 5,  q) += -dt * a_exx * b_exy;
    cij_kl(ispec, 6,  q) += -dt * a_eyy * b_eyy;
    cij_kl(ispec, 7,  q) += -dt * a_eyy * b_ezz;
    cij_kl(ispec, 8,  q) += -dt * a_eyy * b_eyz;
    cij_kl(ispec, 9,  q) += -dt * a_eyy * b_exz;
    cij_kl(ispec, 10, q) += -dt * a_eyy * b_exy;
    cij_kl(ispec, 11, q) += -dt * a_ezz * b_ezz;
    cij_kl(ispec, 12, q) += -dt * a_ezz * b_eyz;
    cij_kl(ispec, 13, q) += -dt * a_ezz * b_exz;
    cij_kl(ispec, 14, q) += -dt * a_ezz * b_exy;
    cij_kl(ispec, 15, q) += -dt * a_eyz * b_eyz;
    cij_kl(ispec, 16, q) += -dt * a_eyz * b_exz;
    cij_kl(ispec, 17, q) += -dt * a_eyz * b_exy;
    cij_kl(ispec, 18, q) += -dt * a_exz * b_exz;
    cij_kl(ispec, 19, q) += -dt * a_exz * b_exy;
    cij_kl(ispec, 20, q) += -dt * a_exy * b_exy;
}


__global__ void compute_att_kl_iso_el_kernel(
    Real dt, int NSLS,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_mu,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,2> scale_mu_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_m,
    View<const Real,3> Dfac_k_dqi,
    View<const Real,3> Dfac_m_dqi,
    View<const Real,4> M_st,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl)
{
    const int q = threadIdx.x;
    if (q >= NGLLEM) return;
    const int ispec = blockIdx.x;

    Real b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy;
    Real a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy;
    load_eps_voigt(b_eps, ispec, q, b_exx, b_eyy, b_ezz, b_eyz, b_exz, b_exy);
    load_eps_voigt(a_eps, ispec, q, a_exx, a_eyy, a_ezz, a_eyz, a_exz, a_exy);

    const Real mu = xmu(ispec, q);
    const Real kappa = xkappa(ispec, q);

    const Real a_tr = a_exx + a_eyy + a_ezz;
    const Real two_thirds = Real(2.0 / 3.0);
    const Real two = Real(2.0);

    for (int istage = 0; istage < 4; ++istage) {
        Real sk = 0;
        Real sm = 0;

        // Four accumulation channels: kappa, Qk (dQ^{-1}), mu, Qm (dQ^{-1}).
        if (istage == 0) {
            sk = scale_kappa(ispec, q);
        } else if (istage == 1) {
            sk = scale_kappa_dqi(ispec, q);
        } else if (istage == 2) {
            sm = scale_mu(ispec, q);
        } else {
            sm = scale_mu_dqi(ispec, q);
        }

        Real sxx = (sk * kappa - two_thirds * mu * sm) * a_tr + two * mu * sm * a_exx;
        Real syy = (sk * kappa - two_thirds * mu * sm) * a_tr + two * mu * sm * a_eyy;
        Real szz = (sk * kappa - two_thirds * mu * sm) * a_tr + two * mu * sm * a_ezz;
        Real sxy = two * mu * sm * a_exy;
        Real sxz = two * mu * sm * a_exz;
        Real syz = two * mu * sm * a_eyz;

        // Add memory-variable (SLS) stress contributions for this stage.
        for (int p = 0; p < NSLS; ++p) {
            if (istage == 0) {
                sk = Dfac_k(ispec, p, q);
                sm = 0;
            } else if (istage == 1) {
                sk = Dfac_k_dqi(ispec, p, q);
                sm = 0;
            } else if (istage == 2) {
                sk = 0;
                sm = Dfac_m(ispec, p, q);
            } else {
                sk = 0;
                sm = Dfac_m_dqi(ispec, p, q);
            }

            const Real m_tr = M_st(ispec, p, 0, q)
                            + M_st(ispec, p, 1, q)
                            + M_st(ispec, p, 2, q);

            sxx += (sk * kappa - two_thirds * mu * sm) * m_tr + two * mu * sm * M_st(ispec, p, 0, q);
            syy += (sk * kappa - two_thirds * mu * sm) * m_tr + two * mu * sm * M_st(ispec, p, 1, q);
            szz += (sk * kappa - two_thirds * mu * sm) * m_tr + two * mu * sm * M_st(ispec, p, 2, q);
            sxy += two * mu * sm * M_st(ispec, p, 5, q);
            sxz += two * mu * sm * M_st(ispec, p, 4, q);
            syz += two * mu * sm * M_st(ispec, p, 3, q);
        }

        const Real out_mu = -(sxx * b_exx + syy * b_eyy + szz * b_ezz
            + two * sxy * b_exy + two * sxz * b_exz + two * syz * b_eyz) * dt;
        const Real out_kappa = -(sxx * b_exx + syy * b_eyy + szz * b_ezz) * dt;

        if (istage == 0) {
            kappa_kl(ispec, q) += out_kappa;
        } else if (istage == 1) {
            Qk_kl(ispec, q) += out_kappa;
        } else if (istage == 2) {
            mu_kl(ispec, q) += out_mu;
        } else {
            Qm_kl(ispec, q) += out_mu;
        }
    }
}

__device__ __forceinline__ Real 
compute_boundary_kernels_impl_scalar(
    int ielem, int igll2, int iface,
    View<const int,2> gll_nodes,
    View<const Real,3> norm,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,3> xcij,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const Real,4> b_ds,
    View<const Real,4> a_ds,
    const int offset,
    bool ENABLE_ANISO
)
{
    using namespace constants;

    Real out = 0;
    int nspec = xrho.extent(0);
    int ispec = ielem - offset;

    if(ispec < 0 || ispec >= nspec) return out;

    // voigt mapping
    constexpr int voigt_map[3][3] = {
        {0, 5, 4},
        {5, 1, 3},
        {4, 3, 2}
    };

    auto find_index_in_c66 = [](int m,int n) {
        if(m > n) {
            int tmp = m;
            m = n;
            n = tmp;
        }
        return m * 6 + n - (m * (m + 1)) / 2;
    };

    int q = gll_nodes(iface, igll2);
    int inode = conn(ispec, q);

    // compute the contribution from the boundary kernel
    out += xrho(ispec,q) * (
        b_displ(inode, 0) * a_accel(inode, 0) +
        + b_displ(inode, 1) * a_accel(inode, 1) +
        + b_displ(inode, 2) * a_accel(inode, 2)
    );

    // get normal vector
    Real n[NDIM] = {
        (Real)norm(iface, igll2, 0),
        (Real)norm(iface, igll2, 1),
        (Real)norm(iface, igll2, 2)
    };

    // init T^b_ij and T^a_ij
    Real T_b[NDIM][NDIM] = {0};
    Real T_a[NDIM][NDIM] = {0};

    // get local variables
    if(!ENABLE_ANISO) {
        Real kappa_q = xkappa(ispec, q);
        Real mu_q = xmu(ispec, q);
        const Real lambda_q = kappa_q - (Real)(2./3.) * mu_q;

        // compute T^b_ij and T^a_ij
        Real b_tr = b_ds(ispec, 0, 0, q) + b_ds(ispec, 1, 1, q) + b_ds(ispec, 2, 2, q);
        Real a_tr = a_ds(ispec, 0, 0, q) +  a_ds(ispec, 1, 1, q) + a_ds(ispec, 2, 2, q);
        for(int i = 0; i < NDIM; ++i) {
        for(int j = 0; j < NDIM; ++j) {
            T_b[i][j] = lambda_q * b_tr  + mu_q * (b_ds(ispec, j, i, q) + b_ds(ispec, i, j, q));
            T_a[i][j] = lambda_q * a_tr  + mu_q * (a_ds(ispec, j, i, q) + a_ds(ispec, i, j, q));
        }}
    }
    else {
        // compute T^b_ij and T^a_ij
        for(int i = 0; i < NDIM; ++i) {
        for(int j = 0; j < NDIM; ++j) {
            int voigt_idx1 = voigt_map[i][j];
            for(int i1 = 0; i1 < NDIM; ++i1) {
            for(int j1 = 0; j1 < NDIM; ++j1) {
                int voigt_idx2 = voigt_map[i1][j1];
                int cij_idx = find_index_in_c66(voigt_idx1, voigt_idx2);
                T_b[i][j] += xcij(ispec, cij_idx, q) * b_ds(ispec, i1, j1, q);
                T_a[i][j] += xcij(ispec, cij_idx, q) * a_ds(ispec, i1, j1, q);
            }}
        }}
    }


    // compute the contribution from the boundary kernel
    for(int i = 0; i < NDIM; ++i) {
    for(int j = 0; j < NDIM; ++j) {
        // stiffness (potential) term: +C_kjpq u_{p,q} u^dagger_{k,j} (eq 5.4, line 1b)
        out += T_b[i][j] * a_ds(ispec,i,j,q);
        out -= T_a[i][j] * (
            n[0] * b_ds(ispec,i,0,q) +
            n[1] * b_ds(ispec,i,1,q) +
            n[2] * b_ds(ispec,i,2,q)) * n[j] + 
            T_b[i][j] * (
            n[0] * a_ds(ispec,i,0,q) +
            n[1] * a_ds(ispec,i,1,q) +
            n[2] * a_ds(ispec,i,2,q)) * n[j];
    }}

    return out;
}


__global__ void compute_bdry_kl_el_impl (
    int nfaces1, int nfaces2,int nfaces,
    View<const int,1> faces1,
    View<const int,1> faces2,
    View<const int,2> gll_nodes1,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,3> xcij,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const Real,4> b_ds,
    View<const Real,4> a_ds,
    const Real dt,
    const int offset,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Each thread handles one face, which may be a boundary or an interface.
    int iface = idx / NGLLSF;
    int igll2 = idx - iface * NGLLSF;
    if (iface >= nfaces) return;

    int ielem_bot = nfaces1 == 0 ? -1 : faces1(iface);
    int ielem_top = nfaces2 == 0 ? -1 : faces2(iface);

    Real s_bot = compute_boundary_kernels_impl_scalar(
        ielem_bot, igll2, iface, gll_nodes1,
        norm, conn, xrho, xkappa, xmu, xcij,
        b_displ, a_accel, b_ds, a_ds, offset,
        ENABLE_ANISO
    );

    Real s_top = compute_boundary_kernels_impl_scalar(
        ielem_top, igll2, iface, gll_nodes2,
        norm, conn, xrho, xkappa, xmu, xcij,
        b_displ, a_accel, b_ds, a_ds, offset,
        ENABLE_ANISO
    );

    bdry_kl(iface, igll2) += (s_top - s_bot) * dt;
}


__global__ void compute_bdry_kl_coupling_impl(
    int nfaces,
    View<const int,1> faces_ac,
    View<const int,1> faces_el,
    View<const int,2> gll_nodes_ac,
    View<const int,2> gll_nodes_el,
    View<const Real,3> norm,
    View<const int,2> conn_ac,
    View<const int,2> conn_el,
    View<const Real,2> xrho_ac,
    View<const Real,2> xrho_el,
    View<const Real,2> xkappa_ac,
    View<const Real,2> xkappa_el,
    View<const Real,2> xmu_el,
    View<const Real,3> xcij_el,
    View<const Real,1> b_chi,
    View<const Real,1> a_chi,
    View<const Real,1> a_ddci,
    View<const Real,3> b_displ_ac,
    View<const Real,3> a_displ_ac,
    View<const Real,3> a_accel_ac,
    View<const Real,2> b_displ_el,
    View<const Real,2> a_displ_el,
    View<const Real,2> a_accel_el,
    View<const Real,4> b_ds_ac,
    View<const Real,4> a_ds_ac,
    View<const Real,4> b_ds_el,
    View<const Real,4> a_ds_el,
    const Real dt,
    const int offset_el,
    const int offset_ac,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl
)
{
    // Each thread handles one coupling face and one surface GLL point.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int iface = idx / NGLLSF;
    int igll2 = idx - iface * NGLLSF;
    if(iface >= nfaces) return;

    int ielem_ac = faces_ac(iface);
    int ielem_el = faces_el(iface);
    int ispec_ac = ielem_ac - offset_ac;
    int ispec_el = ielem_el - offset_el;

    Real b_u_el[NDIM], a_u_el[NDIM];
    Real b_u_ac[NDIM], a_u_ac[NDIM];
    Real n[NDIM];

    int igll3_el = gll_nodes_el(iface, igll2);
    int igll3_ac = gll_nodes_ac(iface, igll2);
    int inode_el = conn_el(ispec_el, igll3_el);
    for(int d = 0; d < NDIM; ++d) {
        b_u_el[d] = b_displ_el(inode_el, d);
        a_u_el[d] = a_accel_el(inode_el, d);
    }

    // fill n
    for(int d = 0; d < NDIM; ++d) {
        n[d] = (Real)norm(iface, igll2, d);
    }

    // elastic-side boundary kernel (rho + stiffness + normal-derivative terms)
    Real kl_el = compute_boundary_kernels_impl_scalar(
        ielem_el, igll2, iface, gll_nodes_el,
        norm, conn_el, xrho_el, xkappa_el, xmu_el, xcij_el,
        b_displ_el, a_accel_el, b_ds_el, a_ds_el, offset_el,
        ENABLE_ANISO
    );

    // reload displacements for the tangential terms
    for(int d = 0; d < NDIM; ++d) {
        a_u_el[d] = a_displ_el(inode_el, d);
        a_u_ac[d] = a_displ_ac(ispec_ac, d, igll3_ac);
        b_u_ac[d] = b_displ_ac(ispec_ac, d, igll3_ac);
    }

    // For acoustic side, we only have scalar potential and acceleration
    int inode_ac = conn_ac(ispec_ac, igll3_ac);
    Real rho_ac = xrho_ac(ispec_ac, igll3_ac);
    Real kl_ac = 0;
    // rho * b_u . a_accel
    for(int d = 0; d < NDIM; ++d) {
        kl_ac += rho_ac * (b_u_ac[d] * a_accel_ac(ispec_ac, d, igll3_ac));
    }
    // + kappa^-1 * b_chi * a_ddci (eq 5.4 line 1b, eq 5.5)
    kl_ac += 1/xkappa_ac(ispec_ac, igll3_ac) * b_chi(inode_ac) * a_ddci(inode_ac);

    // tangential term
    Real b_Tn = b_chi(inode_ac);
    Real a_Tn = a_chi(inode_ac);
    Real b_Tn_sigma[NDIM], a_Tn_sigma[NDIM];
    Real b_un_ac = b_u_ac[0] * n[0] + b_u_ac[1] * n[1] + b_u_ac[2] * n[2];
    Real a_un_ac = a_u_ac[0] * n[0] + a_u_ac[1] * n[1] + a_u_ac[2] * n[2];
    for(int d = 0; d < NDIM; ++d) {
        // Tn_sigma = rho_ac (u - u_n)
        b_Tn_sigma[d] = rho_ac * (b_u_ac[d] - b_un_ac * n[d]);
        a_Tn_sigma[d] = rho_ac * (a_u_ac[d] - a_un_ac * n[d]);
    }

    // add tangential term to kl_ac and kl_el
    for(int d = 0; d < NDIM; ++d) {
        kl_ac -= a_u_ac[d] * b_Tn_sigma[d] + b_u_ac[d] * a_Tn_sigma[d];
        kl_el -= a_u_el[d] * b_Tn_sigma[d] + b_u_el[d] * a_Tn_sigma[d];
    }

    // another tangential term (u_{i,i} - n_i n_j u_{i,j}) chi
    for(int i = 0; i < NDIM; i++) {
    for(int j = 0; j < NDIM; j++) {
        Real delta = (i == j) ? (Real)1.0 : (Real)0.0;
        kl_ac -= b_ds_ac(ispec_ac,i,j,igll3_ac) * (delta - n[i] * n[j]) * a_Tn +
                 a_ds_ac(ispec_ac,i,j,igll3_ac) * (delta - n[i] * n[j]) * b_Tn;
        kl_el -= b_ds_el(ispec_el,i,j,igll3_el) * (delta - n[i] * n[j]) * a_Tn +
                 a_ds_el(ispec_el,i,j,igll3_el) * (delta - n[i] * n[j]) * b_Tn;
    }}

    bdry_kl(iface, igll2) += (kl_el - kl_ac) * dt;
}


} // namespace

void compute_rho_kl_el_gpu(
    Real dt,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<Real,2> rho_kl)
{
    const int nelmnts = static_cast<int>(rho_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    compute_rho_kl_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, b_displ, a_accel, conn, xrho, rho_kl);
}

void compute_hess_kl_el_gpu(
    Real dt,
    View<const int,2> conn,
    View<const Real,2> b_accel,
    View<const Real,2> a_accel,
    View<Real,2> hess_kl)
{
    const int nelmnts = static_cast<int>(hess_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    compute_hess_kl_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, conn, b_accel, a_accel, hess_kl);
}


void compute_noatt_kl_iso_el_gpu(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl)
{
    const int nelmnts = static_cast<int>(kappa_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    compute_noatt_kl_iso_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, b_eps, a_eps, xkappa, xmu, kappa_kl, mu_kl);
}


void compute_noatt_kl_aniso_el_gpu(
    Real dt,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<Real,3> cij_kl)
{
    const int nelmnts = static_cast<int>(cij_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    compute_noatt_kl_aniso_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, b_eps, a_eps, cij_kl);
}

void compute_att_kl_iso_el_gpu(
    Real dt, int NSLS,
    View<const Real,3> b_eps,
    View<const Real,3> a_eps,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,2> scale_kappa,
    View<const Real,2> scale_mu,
    View<const Real,2> scale_kappa_dqi,
    View<const Real,2> scale_mu_dqi,
    View<const Real,3> Dfac_k,
    View<const Real,3> Dfac_m,
    View<const Real,3> Dfac_k_dqi,
    View<const Real,3> Dfac_m_dqi,
    View<const Real,4> M_st,
    View<Real,2> kappa_kl,
    View<Real,2> mu_kl,
    View<Real,2> Qk_kl,
    View<Real,2> Qm_kl)
{
    const int nelmnts = static_cast<int>(kappa_kl.extent(0));
    if (nelmnts <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;
    compute_att_kl_iso_el_kernel<<<nelmnts, NGLL3PAD, 0, stream>>>(
        dt, NSLS, b_eps, a_eps, xkappa, xmu, scale_kappa, scale_mu,
        scale_kappa_dqi, scale_mu_dqi, Dfac_k, Dfac_m, Dfac_k_dqi, Dfac_m_dqi,
        M_st, kappa_kl, mu_kl, Qk_kl, Qm_kl);
}

void compute_boundary_kernels_el_gpu(
    View<const int,1> faces1,
    View<const int,1> faces2,
    View<const int,2> gll_nodes1,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const int,2> conn,
    View<const Real,2> xrho,
    View<const Real,2> xkappa,
    View<const Real,2> xmu,
    View<const Real,3> xcij,
    View<const Real,2> b_displ,
    View<const Real,2> a_accel,
    View<const Real,4> b_ds,
    View<const Real,4> a_ds,
    const Real dt,
    const int offset,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl
)
{
    using namespace constants;
    int nfaces1 = static_cast<int>(faces1.extent(0));
    int nfaces2 = static_cast<int>(faces2.extent(0));
    int nfaces = std::max(nfaces1, nfaces2);
    if(nfaces <= 0) return;


    const auto stream = (cudaStream_t) gpu::stream_compute;

    // launch a kernel with nfaces * NGLLSF threads, where each thread handles one face and one GLL point.
    int threads_per_block = 256;
    int num_blocks = (nfaces * NGLLSF + threads_per_block - 1) / threads_per_block;
    compute_bdry_kl_el_impl<<<num_blocks, threads_per_block, 0, stream>>>(
        nfaces1, nfaces2, nfaces,
        faces1, faces2,
        gll_nodes1, gll_nodes2,
        norm, conn, xrho, xkappa, xmu, xcij,
        b_displ, a_accel, b_ds, a_ds,
        dt, offset, ENABLE_ANISO, bdry_kl
    );
}

void compute_boundary_kernels_coupling_gpu(
    View<const int,1> faces_ac,
    View<const int,1> faces_el,
    View<const int,2> gll_nodes_ac,
    View<const int,2> gll_nodes_el,
    View<const Real,3> norm,
    View<const int,2> conn_ac,
    View<const int,2> conn_el,
    View<const Real,2> xrho_ac,
    View<const Real,2> xrho_el,
    View<const Real,2> xkappa_ac,
    View<const Real,2> xkappa_el,
    View<const Real,2> xmu_el,
    View<const Real,3> xcij_el,
    View<const Real,1> b_chi,
    View<const Real,1> a_chi,
    View<const Real,1> a_ddci,
    View<const Real,3> b_displ_ac,
    View<const Real,3> a_displ_ac,
    View<const Real,3> a_accel_ac,
    View<const Real,2> b_displ_el,
    View<const Real,2> a_displ_el,
    View<const Real,2> a_accel_el,
    View<const Real,4> b_ds_ac,
    View<const Real,4> a_ds_ac,
    View<const Real,4> b_ds_el,
    View<const Real,4> a_ds_el,
    const Real dt,
    const int offset_el,
    const int offset_ac,
    bool ENABLE_ANISO,
    View<Real,2> bdry_kl
)
{
    using namespace constants;
    int nfaces = static_cast<int>(faces_ac.extent(0));
    if(nfaces <= 0) return;

    const auto stream = (cudaStream_t) gpu::stream_compute;

    // launch nfaces * NGLLSF threads, one per face and surface GLL point.
    int threads_per_block = 256;
    int num_blocks = (nfaces * NGLLSF + threads_per_block - 1) / threads_per_block;
    compute_bdry_kl_coupling_impl<<<num_blocks, threads_per_block, 0, stream>>>(
        nfaces,
        faces_ac, faces_el,
        gll_nodes_ac, gll_nodes_el,
        norm, conn_ac, conn_el,
        xrho_ac, xrho_el, xkappa_ac, xkappa_el, xmu_el, xcij_el,
        b_chi, a_chi, a_ddci,
        b_displ_ac, a_displ_ac, a_accel_ac,
        b_displ_el, a_displ_el, a_accel_el,
        b_ds_ac, a_ds_ac, b_ds_el, a_ds_el,
        dt, offset_el, offset_ac, ENABLE_ANISO, bdry_kl
    );
}

} // namespace kernels
} // namespace WaveSem3D
