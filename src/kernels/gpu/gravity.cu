#include "share/gpu/utils.cuh"
#include "share/gpu/gpu.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "kernels/gpu/mxm.cuh"
#include "kernels/gpu/common.cuh"
#include "constants.hpp"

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
 * @brief portable double atomicAdd via CAS (hardware atomicAdd(double*) is SM 6.0+)
 */
__device__ double atomicAddDouble(double* address, double val) {
    unsigned long long* addr = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *addr, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while(assumed != old);
    return __longlong_as_double(old);
}

/**
 * @brief One reference derivative with a SEPARATE radial table.
 *
 * compute_dchidxi_single picks its row as h + i*NG, h + j*NG or h + k*NG by
 * direction, so handing it the GRL table for ic == 2 reproduces the host
 * kernels' `hp_z = h_z + k*NG`: GLL tangentially, GLL or GRL radially.
 */
__device__ __forceinline__ void dchidxi_radial(
    const Real* __restrict chi,
    const Real* __restrict h_xy,
    const Real* __restrict h_z,
    int i, int j, int k, int ic, Real &out)
{
    detail::compute_dchidxi_single(chi, (ic == 2) ? h_z : h_xy, i, j, k, ic, out);
}

/** @brief true when this GLL point sits on the element boundary, i.e. is shared */
__device__ __forceinline__ bool on_edge(int i, int j, int k)
{
    return i == 0 || i == NGLL-1 || j == 0 || j == NGLL-1 || k == 0 || k == NGLL-1;
}

/** @brief accumulate into a node, using an atomic only where the node is shared */
__device__ __forceinline__ void accum(Real *addr, Real val, bool shared_node)
{
    if(shared_node) atomicAdd(addr, val);
    else            *addr += val;
}

// ---------------------------------------------------------------------------
//  The flux contraction shared by the stiffness and the two grad sources.
//
//  Given a physical vector u0 at every GLL point this forms
//      grad_a = J * (u0 . jm(a,:,q)),  then  sum_a d(grad_a)/d xi_a
//  which is the SEM divergence against the test functions. `scale` carries the
//  sign and any prefactor (-4 pi G for the Poisson source, +1 for the others).
// ---------------------------------------------------------------------------
__device__ __forceinline__ Real flux_contract(
    Real *sh_u,                       // shared scratch, NGLL3PAD
    View<const Real,4> jacomat,
    int ispec, int q, int i, int j, int k,
    Real u0x, Real u0y, Real u0z, Real J,
    const Real* __restrict hpT, const Real* __restrict hpT_z)
{
    Real out[NDIM];
    for(int a = 0; a < NDIM; ++a) {
        // barrier BEFORE the write orders the overwrite against the previous
        // pass's reads (and, on a == 0, against the caller's reads of sh_u)
        __syncthreads();
        if(q < NGLLEM) {
            sh_u[q] = J * (u0x * jacomat(ispec,a,0,q) +
                           u0y * jacomat(ispec,a,1,q) +
                           u0z * jacomat(ispec,a,2,q));
        }
        else {
            sh_u[q] = Real(0);
        }
        __syncthreads();
        dchidxi_radial(sh_u, hpT, hpT_z, i, j, k, a, out[a]);
    }
    return out[0] + out[1] + out[2];
}

// ---------------------------------------------------------------------------
//  y += K x,  K = sum_e int grad(x).grad(psi) dV
// ---------------------------------------------------------------------------
__global__ void add_poisson_stiffness_kernel(
    View<const Real,1> x,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    const Real* __restrict hp,     const Real* __restrict hpT,
    const Real* __restrict hp_grl, const Real* __restrict hpT_grl,
    const Real* __restrict wgll3d, const Real* __restrict wgrl3d,
    View<Real,1> y,
    int ispec_start)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int ispec = blockIdx.x + ispec_start;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    // the infinite elements' jacobian is expressed w.r.t. the GRL radial
    // coordinate, so both the derivative and the quadrature weight follow it
    const bool inf = is_inf_elem(ispec) != 0;
    const Real* __restrict hp_z   = inf ? hp_grl  : hp;
    const Real* __restrict hpT_z  = inf ? hpT_grl : hpT;
    const Real* __restrict w3d    = inf ? wgrl3d  : wgll3d;

    sh_u[q] = (q < NGLLEM) ? x(inode) : Real(0);
    __syncthreads();

    Real dudx, dudy, dudz;
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 0, dudx);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 1, dudy);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 2, dudz);

    // reference -> physical gradient
    const Real gx = dudx * jacomat(ispec,0,0,q) + dudy * jacomat(ispec,1,0,q)
                                                + dudz * jacomat(ispec,2,0,q);
    const Real gy = dudx * jacomat(ispec,0,1,q) + dudy * jacomat(ispec,1,1,q)
                                                + dudz * jacomat(ispec,2,1,q);
    const Real gz = dudx * jacomat(ispec,0,2,q) + dudy * jacomat(ispec,1,2,q)
                                                + dudz * jacomat(ispec,2,2,q);

    // igll3, not q: the weight tables are NGLLEM long while the block has
    // NGLL3PAD threads, so the padding lanes would read past the end of the
    // __constant__ array. Inside the guarded write the two indices agree.
    const Real J = w3d[igll3] * jacodet(ispec, igll3);
    const Real s = flux_contract(sh_u, jacomat, ispec, q, i, j, k, gx, gy, gz, J,
                                 hpT, hpT_z);

    if(q < NGLLEM) accum(&y(inode), s, on_edge(i,j,k));
}

// ---------------------------------------------------------------------------
//  y += -4 pi G sum_e int rho psi dV  (diagonal at the GLL nodes)
// ---------------------------------------------------------------------------
__global__ void poisson_mass_source_kernel(
    View<const Real,2> rho,
    Real four_pi_G,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const uint8_t,1> is_inf_elem,
    const Real* __restrict wgll3d, const Real* __restrict wgrl3d,
    View<Real,1> y,
    int ispec_start)
{
    const int ispec = blockIdx.x + ispec_start;
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;

    const Real* __restrict w3d = (is_inf_elem(ispec) != 0) ? wgrl3d : wgll3d;
    const int k  = q / NGLL2;
    const int ij = q - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real Jw = w3d[q] * jacodet(ispec, q);
    accum(&y(conn(ispec,q)), -four_pi_G * rho(ispec,q) * Jw, on_edge(i,j,k));
}

// ---------------------------------------------------------------------------
//  y += scale * sum_e int v . grad(psi) dV
//
//  `from_rho_g` switches the source between an explicit vector field v
//  (the Poisson wave-field load) and v = rho0 g formed on the fly (the
//  pressure least-squares load), which is what keeps the latter from needing an
//  element-sized staging buffer.
// ---------------------------------------------------------------------------
__global__ void grad_source_kernel(
    View<const Real,3> v,
    View<const Real,2> rho,
    View<const Real,2> g_node,
    bool from_rho_g,
    Real scale,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    const Real* __restrict hpT, const Real* __restrict hpT_grl,
    const Real* __restrict wgll3d, const Real* __restrict wgrl3d,
    View<Real,1> y,
    int ispec_start)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int ispec = blockIdx.x + ispec_start;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const bool inf = is_inf_elem(ispec) != 0;
    const Real* __restrict hpT_z = inf ? hpT_grl : hpT;
    const Real* __restrict w3d   = inf ? wgrl3d  : wgll3d;

    Real v0x, v0y, v0z;
    if(from_rho_g) {
        const Real r = rho(ispec, igll3);
        v0x = r * g_node(inode,0);
        v0y = r * g_node(inode,1);
        v0z = r * g_node(inode,2);
    }
    else {
        v0x = v(ispec,0,igll3);
        v0y = v(ispec,1,igll3);
        v0z = v(ispec,2,igll3);
    }

    const Real J = w3d[igll3] * jacodet(ispec, igll3);   // see the note above
    const Real s = flux_contract(sh_u, jacomat, ispec, q, i, j, k, v0x, v0y, v0z, J,
                                 hpT, hpT_z);

    if(q < NGLLEM) accum(&y(inode), scale * s, on_edge(i,j,k));
}

// ---------------------------------------------------------------------------
//  grad = grad(x) at every GLL point, x nodal. Element-wise output, no atomics.
// ---------------------------------------------------------------------------
__global__ void scalar_gradient_kernel(
    View<const Real,1> x,
    View<const int,2>  conn,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    const Real* __restrict hp, const Real* __restrict hp_grl,
    View<Real,3> grad,
    int ispec_start)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int ispec = blockIdx.x + ispec_start;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real* __restrict hp_z = (is_inf_elem(ispec) != 0) ? hp_grl : hp;

    sh_u[q] = (q < NGLLEM) ? x(conn(ispec, igll3)) : Real(0);
    __syncthreads();

    Real d1, d2, d3;
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 0, d1);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 1, d2);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 2, d3);

    if(q < NGLLEM) {
        for(int c = 0; c < NDIM; ++c) {
            grad(ispec,c,q) = d1 * jacomat(ispec,0,c,q)
                            + d2 * jacomat(ispec,1,c,q)
                            + d3 * jacomat(ispec,2,c,q);
        }
    }
}

// ---------------------------------------------------------------------------
//  phi0 -> the lumped-weight numerator and denominator of the nodal L2
//  projection of g = -(grad phi0 + grad Psi).   Eqs. 68-69.
// ---------------------------------------------------------------------------
__global__ void project_reference_gravity_kernel(
    View<const Real,1> phi0,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> globcoord,
    Real omega_x, Real omega_y, Real omega_z,
    View<const uint8_t,1> is_inf_elem,
    const Real* __restrict hp, const Real* __restrict hp_grl,
    const Real* __restrict wgll3d, const Real* __restrict wgrl3d,
    View<Real,2> g_num,
    View<Real,1> vol,
    int ispec_start)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int ispec = blockIdx.x + ispec_start;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const bool inf = is_inf_elem(ispec) != 0;
    const Real* __restrict hp_z = inf ? hp_grl : hp;
    const Real* __restrict w3d  = inf ? wgrl3d : wgll3d;

    sh_u[q] = (q < NGLLEM) ? phi0(inode) : Real(0);
    __syncthreads();

    Real d1, d2, d3;
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 0, d1);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 1, d2);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 2, d3);

    if(q >= NGLLEM) return;

    const Real O2 = omega_x*omega_x + omega_y*omega_y + omega_z*omega_z;
    const Real Om[NDIM] = { omega_x, omega_y, omega_z };
    const Real xc[NDIM] = { globcoord(inode,0), globcoord(inode,1), globcoord(inode,2) };
    const Real Odotx = omega_x*xc[0] + omega_y*xc[1] + omega_z*xc[2];
    const Real w = w3d[q] * jacodet(ispec, q);
    const bool shared_node = on_edge(i,j,k);

    for(int c = 0; c < NDIM; ++c) {
        const Real dphi = d1 * jacomat(ispec,0,c,q)
                        + d2 * jacomat(ispec,1,c,q)
                        + d3 * jacomat(ispec,2,c,q);
        const Real gradPsi = -O2 * xc[c] + Odotx * Om[c];
        accum(&g_num(inode,c), w * (-(dphi + gradPsi)), shared_node);
    }
    accum(&vol(inode), w, shared_node);
}

// ---------------------------------------------------------------------------
//  H_ij = d_j g_i from the nodal g. Element-wise output, no atomics.
// ---------------------------------------------------------------------------
__global__ void gravity_gradient_kernel(
    View<const Real,2> g_node,
    View<const int,2>  conn,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    const Real* __restrict hp, const Real* __restrict hp_grl,
    View<Real,4> H,
    int ispec_start)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int ispec = blockIdx.x + ispec_start;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real* __restrict hp_z = (is_inf_elem(ispec) != 0) ? hp_grl : hp;

    for(int c = 0; c < NDIM; ++c) {
        __syncthreads();
        sh_u[q] = (q < NGLLEM) ? g_node(inode, c) : Real(0);
        __syncthreads();

        Real d1, d2, d3;
        dchidxi_radial(sh_u, hp, hp_z, i, j, k, 0, d1);
        dchidxi_radial(sh_u, hp, hp_z, i, j, k, 1, d2);
        dchidxi_radial(sh_u, hp, hp_z, i, j, k, 2, d3);

        if(q < NGLLEM) {
            for(int jj = 0; jj < NDIM; ++jj) {
                H(ispec,c,jj,q) = d1 * jacomat(ispec,0,jj,q)
                                + d2 * jacomat(ispec,1,jj,q)
                                + d3 * jacomat(ispec,2,jj,q);
            }
        }
    }
}

// ---------------------------------------------------------------------------
//  Eq. 76 diagnostic: int |rho0 g - grad p0|^2 dV and int |rho0 g|^2 dV.
//  A reduction; both sums are accumulated in double and atomically added.
// ---------------------------------------------------------------------------
__global__ void hydrostatic_residual_kernel(
    View<const Real,1> p0,
    View<const Real,2> rho,
    View<const Real,2> g_node,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    const Real* __restrict hp, const Real* __restrict hp_grl,
    const Real* __restrict wgll3d, const Real* __restrict wgrl3d,
    double *result,          // [0] = num, [1] = den
    int ispec_start)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int ispec = blockIdx.x + ispec_start;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const bool inf = is_inf_elem(ispec) != 0;
    const Real* __restrict hp_z = inf ? hp_grl : hp;
    const Real* __restrict w3d  = inf ? wgrl3d : wgll3d;

    sh_u[q] = (q < NGLLEM) ? p0(inode) : Real(0);
    __syncthreads();

    Real d1, d2, d3;
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 0, d1);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 1, d2);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 2, d3);

    double n2 = 0.0, d2sum = 0.0;
    if(q < NGLLEM) {
        const Real w = w3d[q] * jacodet(ispec, q);
        const Real r = rho(ispec, q);
        for(int c = 0; c < NDIM; ++c) {
            const double gp = d1 * jacomat(ispec,0,c,q)
                            + d2 * jacomat(ispec,1,c,q)
                            + d3 * jacomat(ispec,2,c,q);
            const double rg = r * g_node(inode, c);
            const double res = rg - gp;
            n2 += res * res;
            d2sum += rg * rg;
        }
        n2 *= w;
        d2sum *= w;
    }

    // block reduction of both sums
    __shared__ double warp_n[32], warp_d[32];
    for(int off = 16; off > 0; off >>= 1) {
        n2    += __shfl_down_sync(0xffffffff, n2, off);
        d2sum += __shfl_down_sync(0xffffffff, d2sum, off);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if(lane == 0) { warp_n[warp] = n2; warp_d[warp] = d2sum; }
    __syncthreads();
    if(warp == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        n2    = (lane < nwarps) ? warp_n[lane] : 0.0;
        d2sum = (lane < nwarps) ? warp_d[lane] : 0.0;
        for(int off = 16; off > 0; off >>= 1) {
            n2    += __shfl_down_sync(0xffffffff, n2, off);
            d2sum += __shfl_down_sync(0xffffffff, d2sum, off);
        }
        if(lane == 0) {
            atomicAddDouble(&result[0], n2);
            atomicAddDouble(&result[1], d2sum);
        }
    }
}

// shared memory for the kernels that stage one element's scalar
inline size_t shmem_elem() { return NGLL3PAD * sizeof(Real); }

} // namespace

// ===========================================================================
//  Launchers. Called from src/kernels/gravity.cpp when gpu_mode is set.
// ===========================================================================

void add_poisson_stiffness_gpu(
    View<const Real,1> x, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    add_poisson_stiffness_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        x, conn, jacodet, jacomat, is_inf_elem,
        libgll::d_hprime.data_handle(), libgll::d_hprimeT.data_handle(),
        libgrl::d_hprime.data_handle(), libgrl::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle(), libgrl::d_wgrl_elem.data_handle(),
        y, ispec_start);
}

void assemble_poisson_mass_source_gpu(
    View<const Real,2> rho, Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const uint8_t,1> is_inf_elem,
    View<Real,1> y, int ispec_start, int nspec_used)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    poisson_mass_source_kernel<<<nspec_used, NGLL3PAD, 0, stream>>>(
        rho, four_pi_G, conn, jacodet, is_inf_elem,
        libgll::d_wgll_elem.data_handle(), libgrl::d_wgrl_elem.data_handle(),
        y, ispec_start);
}

void assemble_poisson_grad_source_gpu(
    View<const Real,3> v, Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    grad_source_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        v, View<const Real,2>(), View<const Real,2>(), false, -four_pi_G,
        conn, jacodet, jacomat, is_inf_elem,
        libgll::d_hprimeT.data_handle(), libgrl::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle(), libgrl::d_wgrl_elem.data_handle(),
        y, ispec_start);
}

void assemble_pressure_source_gpu(
    View<const Real,2> rho, View<const Real,2> g_node, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    grad_source_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        View<const Real,3>(), rho, g_node, true, Real(1),
        conn, jacodet, jacomat, is_inf_elem,
        libgll::d_hprimeT.data_handle(), libgrl::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle(), libgrl::d_wgrl_elem.data_handle(),
        y, ispec_start);
}

void compute_scalar_gradient_gpu(
    View<const Real,1> x, View<const int,2> conn, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,3> grad,
    int ispec_start, int nspec_used)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    scalar_gradient_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        x, conn, jacomat, is_inf_elem,
        libgll::d_hprime.data_handle(), libgrl::d_hprime.data_handle(),
        grad, ispec_start);
}

void project_reference_gravity_gpu(
    View<const Real,1> phi0, View<const int,2> conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<const Real,2> globcoord,
    Real omega_x, Real omega_y, Real omega_z,
    View<const uint8_t,1> is_inf_elem, View<Real,2> g_num, View<Real,1> vol,
    int ispec_start, int nspec_used)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    project_reference_gravity_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        phi0, conn, jacodet, jacomat, globcoord,
        omega_x, omega_y, omega_z, is_inf_elem,
        libgll::d_hprime.data_handle(), libgrl::d_hprime.data_handle(),
        libgll::d_wgll_elem.data_handle(), libgrl::d_wgrl_elem.data_handle(),
        g_num, vol, ispec_start);
}

void compute_gravity_gradient_gpu(
    View<const Real,2> g_node, View<const int,2> conn, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,4> H,
    int ispec_start, int nspec_used)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    gravity_gradient_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        g_node, conn, jacomat, is_inf_elem,
        libgll::d_hprime.data_handle(), libgrl::d_hprime.data_handle(),
        H, ispec_start);
}

void hydrostatic_residual_gpu(
    View<const Real,1> p0, View<const Real,2> rho, View<const Real,2> g_node,
    View<const int,2> conn, View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, double &num, double &den,
    int ispec_start, int nspec_used)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;

    double host[2] = {0.0, 0.0};
    double *d_res = nullptr;
    gpuErrchk(cudaMalloc(&d_res, 2 * sizeof(double)));
    gpuErrchk(cudaMemcpyAsync(d_res, host, 2 * sizeof(double),
                              cudaMemcpyHostToDevice, stream));

    hydrostatic_residual_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        p0, rho, g_node, conn, jacodet, jacomat, is_inf_elem,
        libgll::d_hprime.data_handle(), libgrl::d_hprime.data_handle(),
        libgll::d_wgll_elem.data_handle(), libgrl::d_wgrl_elem.data_handle(),
        d_res, ispec_start);

    gpuErrchk(cudaMemcpyAsync(host, d_res, 2 * sizeof(double),
                              cudaMemcpyDeviceToHost, stream));
    gpuErrchk(cudaStreamSynchronize(stream));
    gpuErrchk(cudaFree(d_res));

    // the host signature ACCUMULATES, so add rather than assign
    num += host[0];
    den += host[1];
}

// ===========================================================================
//  Phase 2: the GASI coupling forces.
//
//  None of these touch infinite elements -- the solid and fluid batches are
//  finite, the exterior is the GRAVITY batch -- so they are the plain GLL path.
// ===========================================================================

namespace {

/**
 * @brief The Gamma divergence shared by the solid and fluid gravity forces.
 *
 * Contracts Gamma against the test-function derivatives and accumulates
 * -div(Gamma) into per-thread fx/fy/fz. sh0/sh1/sh2 are NGLL3PAD shared
 * scratch supplied by the caller.
 *
 * Gam[i][j] = Gamma_ji, all nine components: the gravity tensors
 * Gamma_ji = dg delta_ji - a_j b_i are NOT symmetric, so the Voigt-6 store
 * the elastic kernel uses for its symmetrised stress would drop their
 * antisymmetric part.
 */
__device__ __forceinline__ void gamma_divergence(
    Real *sh0, Real *sh1, Real *sh2,
    const Real Gam[NDIM][NDIM],
    View<const Real,4> jacomat,
    int ielem, int q, int i, int j, int k, Real wtmp,
    const Real* __restrict hpT,
    Real &fx, Real &fy, Real &fz)
{
    fx = 0; fy = 0; fz = 0;
    for(int ic = 0; ic < NDIM; ++ic) {
        __syncthreads();
        if(q < NGLLEM) {
            const Real jx = jacomat(ielem, ic, 0, q);
            const Real jy = jacomat(ielem, ic, 1, q);
            const Real jz = jacomat(ielem, ic, 2, q);
            sh0[q] = (Gam[0][0]*jx + Gam[0][1]*jy + Gam[0][2]*jz) * wtmp;
            sh1[q] = (Gam[1][0]*jx + Gam[1][1]*jy + Gam[1][2]*jz) * wtmp;
            sh2[q] = (Gam[2][0]*jx + Gam[2][1]*jy + Gam[2][2]*jz) * wtmp;
        }
        else {
            sh0[q] = Real(0); sh1[q] = Real(0); sh2[q] = Real(0);
        }
        __syncthreads();

        Real t0, t1, t2;
        detail::compute_dudxi_single(sh0, sh1, sh2, hpT, i, j, k, ic, t0, t1, t2);
        fx += t0; fy += t1; fz += t2;
    }
}

/** @brief solid gravity loads rho s.H - rho grad(phi), diagonal at the GLL nodes */
__global__ void gravity_load_el_kernel(
    View<const Real,2> displ,
    View<const Real,2> rho,
    View<const Real,4> H,
    View<const Real,3> grad_phi,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    const Real* __restrict wgll3d,
    View<Real,2> force,
    int ispec_start, int offset)
{
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;
    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int inode = conn(ispec, q);
    const int k  = q / NGLL2;
    const int ij = q - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real sx = displ(inode,0), sy = displ(inode,1), sz = displ(inode,2);
    const Real r  = rho(ielem, q);
    const Real Jw = jacodet(ielem, q) * wgll3d[q];
    const bool shared_node = on_edge(i,j,k);
    for(int c = 0; c < NDIM; ++c) {
        const Real sH = sx*H(ielem,0,c,q) + sy*H(ielem,1,c,q) + sz*H(ielem,2,c,q);
        accum(&force(inode,c), Jw * r * (sH - grad_phi(ielem,c,q)), shared_node);
    }
}

/** @brief Eq. 51 gravity-prestress divergence: Gamma_p,S = (s.grad p0) I - rho s(x)g */
__global__ void prestress_force_el_kernel(
    View<const Real,2> displ,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const Real,3> grad_p0,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    const Real* __restrict hpT,
    const Real* __restrict wgll3d,
    View<Real,2> force,
    int ispec_start, int offset)
{
    extern __shared__ Real shmem[];
    Real *sh0 = shmem;
    Real *sh1 = shmem + NGLL3PAD;
    Real *sh2 = shmem + 2 * NGLL3PAD;

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real gx = g(inode,0), gy = g(inode,1), gz = g(inode,2);
    const Real sx = displ(inode,0), sy = displ(inode,1), sz = displ(inode,2);
    const Real r  = rho(ielem, igll3);

    const Real dg = sx*grad_p0(ielem,0,igll3) + sy*grad_p0(ielem,1,igll3)
                                              + sz*grad_p0(ielem,2,igll3);

    const Real gv[NDIM] = {gx, gy, gz};
    const Real sv[NDIM] = {sx, sy, sz};
    Real Gam[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a)
        for(int b = 0; b < NDIM; ++b)
            Gam[a][b] = (a == b ? dg : Real(0)) - r * sv[b] * gv[a];

    const Real Jw = jacodet(ielem, igll3) * wgll3d[igll3];
    Real fx, fy, fz;
    gamma_divergence(sh0, sh1, sh2, Gam, jacomat, ielem, q, i, j, k, Jw,
                     hpT, fx, fy, fz);

    if(q >= NGLLEM) return;
    const bool shared_node = on_edge(i,j,k);
    accum(&force(inode,0), -fx, shared_node);
    accum(&force(inode,1), -fy, shared_node);
    accum(&force(inode,2), -fz, shared_node);
}

/** @brief Eq. 117 auxiliary fluid force, with q = grad(chi) + w */
__global__ void aux_fluid_gravity_force_kernel(
    View<const Real,3> grad_chi,
    View<const Real,2> w,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const Real,4> H,
    View<const Real,3> grad_phi,
    View<const int,2>  ac_conn,
    View<const int,2>  mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    const Real* __restrict hpT,
    const Real* __restrict wgll3d,
    View<Real,2> force,
    int ispec_start, int offset)
{
    extern __shared__ Real shmem[];
    Real *sh0 = shmem;
    Real *sh1 = shmem + NGLL3PAD;
    Real *sh2 = shmem + 2 * NGLL3PAD;

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int adof  = ac_conn(ispec, igll3);
    const int inode = mesh_conn(ielem, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    // ispec, not ielem: grad_chi is sized (nspec_ac,...) and is written under
    // the ACOUSTIC element index by gasi_fluid_source.
    const Real qx = grad_chi(ispec,0,igll3) + w(adof,0);
    const Real qy = grad_chi(ispec,1,igll3) + w(adof,1);
    const Real qz = grad_chi(ispec,2,igll3) + w(adof,2);
    const Real g0 = g(inode,0), g1 = g(inode,1), g2 = g(inode,2);
    const Real qg = qx*g0 + qy*g1 + qz*g2;

    const Real gv[NDIM] = {g0, g1, g2};
    Real qv[NDIM] = {qx, qy, qz};
    Real Gam[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a)
        for(int b = 0; b < NDIM; ++b)
            Gam[a][b] = (a == b ? qg : Real(0)) - qv[b] * gv[a];

    const Real Jw = jacodet(ielem, igll3) * wgll3d[igll3];
    Real fx, fy, fz;
    gamma_divergence(sh0, sh1, sh2, Gam, jacomat, ielem, q, i, j, k, Jw,
                     hpT, fx, fy, fz);

    if(q >= NGLLEM) return;
    const bool shared_node = on_edge(i,j,k);
    // qv is no longer needed after forming Gamma; reuse it to combine
    // the force terms before scattering once per component.
    qv[0] = -fx;
    qv[1] = -fy;
    qv[2] = -fz;
    const Real r = rho(ielem, q);
    for(int c = 0; c < NDIM; ++c) {
        const Real qH = qx*H(ielem,0,c,q) + qy*H(ielem,1,c,q) + qz*H(ielem,2,c,q);
        qv[c] += Jw * (qH - r * grad_phi(ielem,c,q));
    }

    for(int c = 0; c < NDIM; ++c)
        accum(&force(adof,c), qv[c], shared_node);
}

/** @brief Eq. 95 u-half of the fluid scalar equation: -div(rho^-1 w) */
__global__ void fluid_chi_u_force_kernel(
    View<const Real,2> w,
    View<const Real,2> rho,
    View<const int,2>  conn_ac,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    const Real* __restrict hpT,
    const Real* __restrict wgll3d,
    View<Real,1> force,
    int ispec_start, int offset)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int fs = blockIdx.x + ispec_start;
    const int ielem = offset + fs;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int adof = conn_ac(fs, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real r = rho(ielem, igll3);
    const Real rinv = (r > 0) ? Real(1) / r : Real(0);
    const Real J = wgll3d[igll3] * jacodet(ielem, igll3);
    const Real v0x = rinv * w(adof,0);
    const Real v0y = rinv * w(adof,1);
    const Real v0z = rinv * w(adof,2);

    const Real s = flux_contract(sh_u, jacomat, ielem, q, i, j, k,
                                 v0x, v0y, v0z, J, hpT, hpT);

    if(q < NGLLEM) accum(&force(adof), -s, on_edge(i,j,k));
}

/** @brief Eq. 94 fluid->solid interface gravity traction; flat over face points */
__global__ void interface_gravity_ac2el_kernel(
    View<const int,1>  faces,
    View<const int,2>  gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2>  ibool,
    View<const int,1>  ig2local_el,
    View<const Real,3> q_elem,
    View<const Real,2> g,
    View<Real,2>       force_el,
    int fluid_offset, int nfaces)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = nfaces * constants::NGLLSF;
    if(idx >= total) return;

    const int iface = idx / constants::NGLLSF;
    const int igll2 = idx - iface * constants::NGLLSF;

    const int ielem = faces(iface);
    const int ispec_ac = ielem - fluid_offset;
    const int igll3 = gll_nodes(iface, igll2);
    const Real jacow = jacoSFw(iface, igll2);
    const int ig = ibool(ielem, igll3);

    const Real n0 = norm(iface,igll2,0);
    const Real n1 = norm(iface,igll2,1);
    const Real n2 = norm(iface,igll2,2);
    const Real g0 = g(ig,0), g1 = g(ig,1), g2 = g(ig,2);
    const Real qx = q_elem(ispec_ac,0,igll3);
    const Real qy = q_elem(ispec_ac,1,igll3);
    const Real qz = q_elem(ispec_ac,2,igll3);
    const Real qg = qx*g0 + qy*g1 + qz*g2;
    const Real nq = n0*qx + n1*qy + n2*qz;

    // faces of different elements share nodes, so these are always atomic.
    // n_j GammaF_ji = (q.g) n_i - (n.q) g_i: GammaF is not symmetric, so the
    // trace contracts its FIRST index and the second term is (n.q) g_i.
    const int inode_el = ig2local_el(ig);
    atomicAdd(&force_el(inode_el,0), -jacow * (qg*n0 - nq*g0));
    atomicAdd(&force_el(inode_el,1), -jacow * (qg*n1 - nq*g1));
    atomicAdd(&force_el(inode_el,2), -jacow * (qg*n2 - nq*g2));
}

/** @brief in-place (I + dt Omega x)^-1 applied to every nodal vector */
__global__ void coriolis_block_inverse_kernel(
    View<Real,2> a, Real ox, Real oy, Real oz, Real dt, Real denom, int ndof)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if(n >= ndof) return;

    const Real ax = a(n,0), ay = a(n,1), az = a(n,2);
    const Real cx = oy*az - oz*ay;
    const Real cy = oz*ax - ox*az;
    const Real cz = ox*ay - oy*ax;
    const Real Odota = ox*ax + oy*ay + oz*az;

    a(n,0) = (ax - dt*cx + dt*dt*Odota*ox) / denom;
    a(n,1) = (ay - dt*cy + dt*dt*Odota*oy) / denom;
    a(n,2) = (az - dt*cz + dt*dt*Odota*oz) / denom;
}

/**
 * @brief Eq. 96 auxiliary Coriolis load -2 (Omega x [grad(chi_dot) + w_dot]).
 *
 * grad(chi_dot) is formed in-block from dchi, so this needs the same shared
 * scratch and radial-basis handling as scalar_gradient_kernel. No density
 * weight: M_uu is the plain lumped mass.
 */
__global__ void aux_coriolis_kernel(
    View<const Real,1> dchi,
    View<const Real,2> w_dot,
    Real ox, Real oy, Real oz,
    View<const int,2>  ac_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem,
    const Real* __restrict hp, const Real* __restrict hp_grl,
    const Real* __restrict wgll3d,
    View<Real,2> force,
    int ispec_start, int offset)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real* __restrict hp_z = (is_inf_elem(ielem) != 0) ? hp_grl : hp;

    sh_u[q] = (q < NGLLEM) ? dchi(ac_conn(ispec, igll3)) : Real(0);
    __syncthreads();

    Real d1, d2, d3;
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 0, d1);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 1, d2);
    dchidxi_radial(sh_u, hp, hp_z, i, j, k, 2, d3);

    if(q >= NGLLEM) return;

    const int adof = ac_conn(ispec, q);
    Real v[NDIM];
    for(int c = 0; c < NDIM; ++c) {
        v[c] = d1 * jacomat(ielem,0,c,q)
             + d2 * jacomat(ielem,1,c,q)
             + d3 * jacomat(ielem,2,c,q)
             + w_dot(adof,c);
    }

    const Real Jw = wgll3d[q] * jacodet(ielem, q);
    const bool shared_node = on_edge(i,j,k);
    accum(&force(adof,0), Real(-2.0) * Jw * (oy*v[2] - oz*v[1]), shared_node);
    accum(&force(adof,1), Real(-2.0) * Jw * (oz*v[0] - ox*v[2]), shared_node);
    accum(&force(adof,2), Real(-2.0) * Jw * (ox*v[1] - oy*v[0]), shared_node);
}

/** @brief Eq. 96 fluid-side GammaF interface trace; flat over face points */
__global__ void interface_gravity_ac2ac_kernel(
    View<const int,1>  faces,
    View<const int,2>  gll_nodes,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2>  ac_conn,
    View<const Real,3> q_elem,
    View<const Real,2> w,
    View<const Real,2> g,
    View<const int,2>  ibool,
    View<Real,2>       force_ac,
    int fluid_offset, int nfaces)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = nfaces * constants::NGLLSF;
    if(idx >= total) return;

    const int iface = idx / constants::NGLLSF;
    const int igll2 = idx - iface * constants::NGLLSF;

    const int ielem = faces(iface);
    const int ispec_ac = ielem - fluid_offset;
    const int igll3 = gll_nodes(iface, igll2);
    const Real jacow = jacoSFw(iface, igll2);
    const int ig = ibool(ielem, igll3);
    const int adof = ac_conn(ispec_ac, igll3);

    const Real n0 = norm(iface,igll2,0);
    const Real n1 = norm(iface,igll2,1);
    const Real n2 = norm(iface,igll2,2);
    const Real g0 = g(ig,0), g1 = g(ig,1), g2 = g(ig,2);
    const Real qx = q_elem(ispec_ac,0,igll3) + w(adof,0);
    const Real qy = q_elem(ispec_ac,1,igll3) + w(adof,1);
    const Real qz = q_elem(ispec_ac,2,igll3) + w(adof,2);
    const Real qg = qx*g0 + qy*g1 + qz*g2;
    const Real nq = n0*qx + n1*qy + n2*qz;

    // +n_j GammaF_ji, the opposite sign to the solid trace: the fluid outward
    // normal is +n. Faces of different elements share nodes, so always atomic.
    atomicAdd(&force_ac(adof,0), jacow * (qg*n0 - nq*g0));
    atomicAdd(&force_ac(adof,1), jacow * (qg*n1 - nq*g1));
    atomicAdd(&force_ac(adof,2), jacow * (qg*n2 - nq*g2));
}

inline size_t shmem_vec() { return 3 * NGLL3PAD * sizeof(Real); }

} // namespace

void add_gravity_force_el_gpu(
    View<const Real,2> displ, View<const Real,2> rho,
    View<const Real,4> H, View<const Real,3> grad_phi, View<const int,2> conn,
    View<const Real,2> jacodet, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    gravity_load_el_kernel<<<nspec_used, NGLL3PAD, 0, stream>>>(
        displ, rho, H, grad_phi, conn, jacodet,
        libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset);
}

void add_prestress_force_el_gpu(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    prestress_force_el_kernel<<<nspec_used, NGLL3PAD, shmem_vec(), stream>>>(
        displ, rho, g, grad_p0,
        conn, jacodet, jacomat,
        libgll::d_hprimeT.data_handle(), libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset);
}

void add_aux_fluid_gravity_force_gpu(
    View<const Real,3> grad_chi, View<const Real,2> w, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,4> H, View<const Real,3> grad_phi,
    View<const int,2> ac_conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    aux_fluid_gravity_force_kernel<<<nspec_used, NGLL3PAD, shmem_vec(), stream>>>(
        grad_chi, w, rho, g, H, grad_phi, ac_conn, mesh_conn, jacodet, jacomat,
        libgll::d_hprimeT.data_handle(), libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset);
}

void add_fluid_chi_u_force_gpu(
    View<const Real,2> w, View<const Real,2> rho, View<const int,2> conn_ac,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,1> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    fluid_chi_u_force_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        w, rho, conn_ac, jacodet, jacomat,
        libgll::d_hprimeT.data_handle(), libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset);
}

void add_interface_gravity_force_ac2el_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,3> q_elem, View<const Real,2> g, View<Real,2> force_el,
    int fluid_offset, int nfaces)
{
    if(nfaces <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    const int total = nfaces * constants::NGLLSF;
    interface_gravity_ac2el_kernel
        <<<gpu::grid_size(total), gpu::WAVESEM_BLOCK, 0, stream>>>(
        faces, gll_nodes, norm, jacoSFw, ibool, ig2local_el, q_elem, g,
        force_el, fluid_offset, nfaces);
}

void apply_coriolis_block_inverse_gpu(
    View<Real,2> a, Real ox, Real oy, Real oz, Real dt, Real denom)
{
    const int ndof = static_cast<int>(a.extent(0));
    if(ndof <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    coriolis_block_inverse_kernel
        <<<gpu::grid_size(ndof), gpu::WAVESEM_BLOCK, 0, stream>>>(
        a, ox, oy, oz, dt, denom, ndof);
}

// ===========================================================================
//  GASI source assembly: what used to be host loops staging through a
//  std::vector because the gravity kernels were CPU-only.
// ===========================================================================

namespace {

__global__ void gasi_solid_source_kernel(
    View<const Real,2> rho, View<const Real,2> displ, View<const int,2> conn_el,
    View<Real,3> v, int solid_offset)
{
    const int es = blockIdx.x;
    const int q  = threadIdx.x;
    if(q >= NGLLEM) return;
    const int ie = solid_offset + es;
    const int d  = conn_el(es,q);
    for(int i = 0; i < NDIM; ++i) v(ie,i,q) = rho(ie,q) * displ(d,i);
}

__global__ void gasi_fluid_source_kernel(
    View<const Real,2> rho, View<const Real,3> ac_displ, View<const int,2> conn_ac,
    View<const Real,2> w, View<Real,3> grad_chi, View<Real,3> v, int fluid_offset)
{
    const int fs = blockIdx.x;
    const int q  = threadIdx.x;
    if(q >= NGLLEM) return;
    const int ie = fluid_offset + fs;
    const Real r = rho(ie,q);
    const int adof = conn_ac(fs,q);
    for(int i = 0; i < NDIM; ++i) {
        const Real gc = r * ac_displ(fs,i,q);
        grad_chi(fs,i,q) = gc;
        v(ie,i,q) = gc + w(adof,i);
    }
}

__global__ void gasi_add_w_to_grad_chi_kernel(
    View<const Real,2> w, View<const int,2> conn_ac, View<Real,3> grad_chi)
{
    const int fs = blockIdx.x;
    const int q  = threadIdx.x;
    if(q >= NGLLEM) return;
    const int adof = conn_ac(fs,q);
    for(int i = 0; i < NDIM; ++i) grad_chi(fs,i,q) += w(adof,i);
}

} // namespace

void gasi_solid_source_gpu(
    View<const Real,2> rho, View<const Real,2> displ, View<const int,2> conn_el,
    View<Real,3> v, int solid_offset, int nspec_el)
{
    if(nspec_el <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    gasi_solid_source_kernel<<<nspec_el, NGLL3PAD, 0, stream>>>(
        rho, displ, conn_el, v, solid_offset);
}

void gasi_fluid_source_gpu(
    View<const Real,2> rho, View<const Real,3> ac_displ, View<const int,2> conn_ac,
    View<const Real,2> w, View<Real,3> grad_chi, View<Real,3> v,
    int fluid_offset, int nspec_ac)
{
    if(nspec_ac <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    gasi_fluid_source_kernel<<<nspec_ac, NGLL3PAD, 0, stream>>>(
        rho, ac_displ, conn_ac, w, grad_chi, v, fluid_offset);
}

void gasi_add_w_to_grad_chi_gpu(
    View<const Real,2> w, View<const int,2> conn_ac, View<Real,3> grad_chi,
    int nspec_ac)
{
    if(nspec_ac <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    gasi_add_w_to_grad_chi_kernel<<<nspec_ac, NGLL3PAD, 0, stream>>>(
        w, conn_ac, grad_chi);
}

// ===========================================================================
//  The two kernels GASI does not call yet (exercised only by the unit tests),
//  ported so the GPU path has no gaps.
// ===========================================================================

namespace {

/** @brief Eq. 117 fluid force driven by q = rho0 u, scattered on mesh nodes */
__global__ void gravity_force_fluid_u_kernel(
    View<const Real,3> displ,
    View<const Real,2> rho,
    View<const Real,2> g,
    View<const Real,4> H,
    View<const Real,3> grad_phi,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    const Real* __restrict hpT,
    const Real* __restrict wgll3d,
    View<Real,2> force,
    int ispec_start, int offset)
{
    extern __shared__ Real shmem[];
    Real *sh0 = shmem;
    Real *sh1 = shmem + NGLL3PAD;
    Real *sh2 = shmem + 2 * NGLL3PAD;

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real r = rho(ielem, igll3);
    const Real qx = r * displ(ielem,0,igll3);
    const Real qy = r * displ(ielem,1,igll3);
    const Real qz = r * displ(ielem,2,igll3);
    const Real g0 = g(inode,0), g1 = g(inode,1), g2 = g(inode,2);
    const Real qg = qx*g0 + qy*g1 + qz*g2;

    const Real gv[NDIM] = {g0, g1, g2};
    Real qv[NDIM] = {qx, qy, qz};
    Real Gam[NDIM][NDIM];
    for(int a = 0; a < NDIM; ++a)
        for(int b = 0; b < NDIM; ++b)
            Gam[a][b] = (a == b ? qg : Real(0)) - qv[b] * gv[a];

    const Real Jw = jacodet(ielem, igll3) * wgll3d[igll3];
    Real fx, fy, fz;
    gamma_divergence(sh0, sh1, sh2, Gam, jacomat, ielem, q, i, j, k, Jw,
                     hpT, fx, fy, fz);

    if(q >= NGLLEM) return;
    const bool shared_node = on_edge(i,j,k);
    // qv is no longer needed after forming Gamma; reuse it to combine
    // the force terms before scattering once per component.
    qv[0] = -fx;
    qv[1] = -fy;
    qv[2] = -fz;
    for(int c = 0; c < NDIM; ++c) {
        const Real qH = qx*H(ielem,0,c,q) + qy*H(ielem,1,c,q) + qz*H(ielem,2,c,q);
        qv[c] += Jw * (qH - r * grad_phi(ielem,c,q));
    }

    for(int c = 0; c < NDIM; ++c)
        accum(&force(inode,c), qv[c], shared_node);
}

/** @brief -2 w J (Omega x v), pointwise on the element's GLL nodes */
__global__ void coriolis_force_el_kernel(
    View<const Real,2> v,
    View<const Real,2> weight,
    Real ox, Real oy, Real oz,
    View<const int,2>  conn,
    View<const Real,2> jacodet,
    const Real* __restrict wgll3d,
    View<Real,2> force,
    int ispec_start, int offset)
{
    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;

    const int inode = conn(ispec, q);
    const int k  = q / NGLL2;
    const int ij = q - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real Jw = wgll3d[q] * jacodet(ielem, q);
    const Real wgt = weight(ielem, q);
    const Real vx = v(inode,0), vy = v(inode,1), vz = v(inode,2);
    const bool shared_node = on_edge(i,j,k);

    accum(&force(inode,0), Real(-2.0) * wgt * Jw * (oy*vz - oz*vy), shared_node);
    accum(&force(inode,1), Real(-2.0) * wgt * Jw * (oz*vx - ox*vz), shared_node);
    accum(&force(inode,2), Real(-2.0) * wgt * Jw * (ox*vy - oy*vx), shared_node);
}

} // namespace

void add_gravity_force_fluid_u_gpu(
    View<const Real,3> displ, View<const Real,2> rho, View<const Real,2> g,
    View<const Real,4> H, View<const Real,3> grad_phi, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    gravity_force_fluid_u_kernel<<<nspec_used, NGLL3PAD, shmem_vec(), stream>>>(
        displ, rho, g, H, grad_phi, conn, jacodet, jacomat,
        libgll::d_hprimeT.data_handle(), libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset);
}

void add_coriolis_force_el_gpu(
    View<const Real,2> v, View<const Real,2> weight,
    Real ox, Real oy, Real oz, View<const int,2> conn,
    View<const Real,2> jacodet, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    coriolis_force_el_kernel<<<nspec_used, NGLL3PAD, 0, stream>>>(
        v, weight, ox, oy, oz, conn, jacodet,
        libgll::d_wgll_elem.data_handle(), force, ispec_start, offset);
}

void add_aux_coriolis_force_gpu(
    View<const Real,1> dchi, View<const Real,2> w_dot,
    Real ox, Real oy, Real oz, View<const int,2> ac_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    aux_coriolis_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        dchi, w_dot, ox, oy, oz, ac_conn, jacodet, jacomat, is_inf_elem,
        libgll::d_hprime.data_handle(), libgrl::d_hprime.data_handle(),
        libgll::d_wgll_elem.data_handle(), force, ispec_start, offset);
}

void add_interface_gravity_force_ac2ac_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes,
    View<const Real,3> norm, View<const Real,2> jacoSFw,
    View<const int,2> ac_conn, View<const Real,3> q_elem,
    View<const Real,2> w, View<const Real,2> g, View<const int,2> ibool,
    View<Real,2> force_ac, int fluid_offset, int nfaces)
{
    if(nfaces <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    const int total = nfaces * constants::NGLLSF;
    const int nthreads = 128;
    const int nblocks = (total + nthreads - 1) / nthreads;
    // a rank can legitimately hold no work of this kind (no source, no receivers,
    // no shared dofs, no elements of this material). gridDim.x == 0 is an invalid
    // launch whose sticky error surfaces in the NEXT unrelated CUDA call.
    if (nblocks <= 0) return;

    interface_gravity_ac2ac_kernel<<<nblocks, nthreads, 0, stream>>>(
        faces, gll_nodes, norm, jacoSFw, ac_conn, q_elem, w, g, ibool,
        force_ac, fluid_offset, nfaces);
}

} // namespace kernels
} // namespace WaveSem3D
