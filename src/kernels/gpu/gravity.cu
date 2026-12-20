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
//  `mode` selects the source: an explicit vector field v read at ispec - offset
//  (the fluid wave-field load), v = rho0 g (the pressure least-squares load) or
//  v = rho0 s (the solid wave-field load). The last two are formed on the fly,
//  which keeps them from needing an element-sized staging buffer.
// ---------------------------------------------------------------------------
enum class GradSource { FIELD, RHO_G, RHO_S };

__global__ void grad_source_kernel(
    View<const Real,3> v,
    View<const Real,2> rho,
    View<const Real,2> g_node,
    View<const Real,2> displ,
    View<const int,2>  conn_el,
    GradSource mode,
    int offset,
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
    if(mode == GradSource::RHO_G) {
        const Real r = rho(ispec, igll3);
        v0x = r * g_node(inode,0);
        v0y = r * g_node(inode,1);
        v0z = r * g_node(inode,2);
    }
    else if(mode == GradSource::RHO_S) {
        const Real r = rho(ispec, igll3);
        const int d = conn_el(ispec - offset, igll3);
        v0x = r * displ(d,0);
        v0y = r * displ(d,1);
        v0z = r * displ(d,2);
    }
    else {
        const int iv = ispec - offset;
        v0x = v(iv,0,igll3);
        v0y = v(iv,1,igll3);
        v0z = v(iv,2,igll3);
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

    // warp sum over gpu::warp_size lanes; lane 0 of each warp ends with the sum
    auto warp_sum = [](double v) {
        for (int off = gpu::warp_size / 2; off > 0; off >>= 1)
#ifndef WSEM_GPU_HIP
            v += __shfl_down_sync(0xffffffffu, v, off);
#else
            v += __shfl_down(v, off, gpu::warp_size);
#endif
        return v;
    };

    // block reduction of both sums: one slot per warp, so
    // blockDim.x <= gpu::max_block_threads (asserted by the launcher)
    __shared__ double warp_n[gpu::max_block_warps], warp_d[gpu::max_block_warps];
    n2    = warp_sum(n2);
    d2sum = warp_sum(d2sum);
    const int lane = threadIdx.x % gpu::warp_size;
    const int warp = threadIdx.x / gpu::warp_size;
    if(lane == 0) { warp_n[warp] = n2; warp_d[warp] = d2sum; }
    __syncthreads();
    if(warp == 0) {
        const int nwarps = (blockDim.x + gpu::warp_size - 1) / gpu::warp_size;
        n2    = (lane < nwarps) ? warp_n[lane] : 0.0;
        d2sum = (lane < nwarps) ? warp_d[lane] : 0.0;
        n2    = warp_sum(n2);
        d2sum = warp_sum(d2sum);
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
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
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
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    poisson_mass_source_kernel<<<nspec_used, NGLL3PAD, 0, stream>>>(
        rho, four_pi_G, conn, jacodet, is_inf_elem,
        libgll::d_wgll_elem.data_handle(), libgrl::d_wgrl_elem.data_handle(),
        y, ispec_start);
}

void assemble_poisson_grad_source_gpu(
    View<const Real,3> v, Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used, int v_offset)
{
    if(nspec_used <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    grad_source_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        v, View<const Real,2>(), View<const Real,2>(),
        View<const Real,2>(), View<const int,2>(),
        GradSource::FIELD, v_offset, -four_pi_G,
        conn, jacodet, jacomat, is_inf_elem,
        libgll::d_hprimeT.data_handle(), libgrl::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle(), libgrl::d_wgrl_elem.data_handle(),
        y, ispec_start);
}

void assemble_poisson_solid_source_gpu(
    View<const Real,2> rho, View<const Real,2> displ, View<const int,2> conn_el,
    Real four_pi_G, View<const int,2> conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<const uint8_t,1> is_inf_elem, View<Real,1> y,
    int ispec_start, int nspec_used, int solid_offset)
{
    if(nspec_used <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    grad_source_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        View<const Real,3>(), rho, View<const Real,2>(), displ, conn_el,
        GradSource::RHO_S, solid_offset, -four_pi_G,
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
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    grad_source_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        View<const Real,3>(), rho, g_node, View<const Real,2>(), View<const int,2>(),
        GradSource::RHO_G, 0, Real(1),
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
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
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
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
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
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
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
    static_assert(NGLL3PAD <= gpu::max_block_threads, "hydrostatic_residual_kernel keeps one slot per warp, max_block_warps slots");
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;

    double host[2] = {0.0, 0.0};
    double *d_res = nullptr;
    gpuErrchk(gpu::allocate(d_res, 2));
    gpuErrchk(gpu::memcpy_async(d_res, host, 2 * sizeof(double),
                                gpu::MemcpyKind::HostToDevice, gpu::stream_compute));

    hydrostatic_residual_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        p0, rho, g_node, conn, jacodet, jacomat, is_inf_elem,
        libgll::d_hprime.data_handle(), libgrl::d_hprime.data_handle(),
        libgll::d_wgll_elem.data_handle(), libgrl::d_wgrl_elem.data_handle(),
        d_res, ispec_start);

    gpuErrchk(gpu::memcpy_async(host, d_res, 2 * sizeof(double),
                                gpu::MemcpyKind::DeviceToHost, gpu::stream_compute));
    gpuErrchk(gpu::stream_synchronize(gpu::stream_compute));
    gpuErrchk(gpu::free_device(d_res));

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
    const int inode = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    // g is in the mesh numbering, displ in the solver's
    const int gnode = mesh_conn(ielem, igll3);
    const Real gx = g(gnode,0), gy = g(gnode,1), gz = g(gnode,2);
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

inline size_t shmem_vec() { return 3 * NGLL3PAD * sizeof(Real); }

} // namespace

void add_gravity_force_el_gpu(
    View<const Real,2> displ, View<const Real,2> rho,
    View<const Real,4> H, View<const Real,3> grad_phi, View<const int,2> conn,
    View<const Real,2> jacodet, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gravity_load_el_kernel<<<nspec_used, NGLL3PAD, 0, stream>>>(
        displ, rho, H, grad_phi, conn, jacodet,
        libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset);
}

void add_prestress_force_el_gpu(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    prestress_force_el_kernel<<<nspec_used, NGLL3PAD, shmem_vec(), stream>>>(
        displ, rho, g, grad_p0,
        conn, mesh_conn, jacodet, jacomat,
        libgll::d_hprimeT.data_handle(), libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset);
}

void apply_coriolis_block_inverse_gpu(
    View<Real,2> a, Real ox, Real oy, Real oz, Real dt, Real denom)
{
    const int ndof = static_cast<int>(a.extent(0));
    if(ndof <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    coriolis_block_inverse_kernel
        <<<gpu::grid_size(ndof), gpu::WAVESEM_BLOCK, 0, stream>>>(
        a, ox, oy, oz, dt, denom, ndof);
}

// ===========================================================================
//  Explicit Coriolis load of the solid.
// ===========================================================================

namespace {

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

void add_coriolis_force_el_gpu(
    View<const Real,2> v, View<const Real,2> weight,
    Real ox, Real oy, Real oz, View<const int,2> conn,
    View<const Real,2> jacodet, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    coriolis_force_el_kernel<<<nspec_used, NGLL3PAD, 0, stream>>>(
        v, weight, ox, oy, oz, conn, jacodet,
        libgll::d_wgll_elem.data_handle(), force, ispec_start, offset);
}

// ===========================================================================
//  GASI fluid kernels for the Eulerian-pressure potential (Elasto_Gravity.pdf
//  of 2026-11-11): chi_ddot = -p_E and an element-local auxiliary field u.
//  One block per fluid element, NGLL3PAD threads; fluid elements are finite,
//  so the plain GLL basis is used throughout.
// ===========================================================================

namespace {

/** @brief physical gradient of the scalar staged in sh_u, at this thread's point */
__device__ __forceinline__ void fluid_point_gradient(
    const Real* __restrict sh_u, View<const Real,4> jacomat,
    int ielem, int q, int i, int j, int k,
    const Real* __restrict hp, Real grad[NDIM])
{
    Real d1, d2, d3;
    dchidxi_radial(sh_u, hp, hp, i, j, k, 0, d1);
    dchidxi_radial(sh_u, hp, hp, i, j, k, 1, d2);
    dchidxi_radial(sh_u, hp, hp, i, j, k, 2, d3);
    const int qq = (q < NGLLEM) ? q : NGLLEM - 1;
    for(int c = 0; c < NDIM; ++c) {
        grad[c] = d1 * jacomat(ielem,0,c,qq) + d2 * jacomat(ielem,1,c,qq)
                + d3 * jacomat(ielem,2,c,qq);
    }
}

__global__ void gasi_fluid_source_kernel(
    View<const Real,2> rho, View<const Real,3> ac_displ, View<const Real,3> w,
    View<Real,3> fluid_q, int fluid_offset)
{
    const int fs = blockIdx.x;
    const int q  = threadIdx.x;
    if(q >= NGLLEM) return;
    const Real r = rho(fluid_offset + fs, q);
    for(int i = 0; i < NDIM; ++i) {
        fluid_q(fs,i,q) = r * ac_displ(fs,i,q) + w(fs,i,q);
    }
}

/** @brief Eq. (91): force += int kg.(grad chi + u) psi - int rho^-1 u.grad(psi) */
__global__ void fluid_scalar_gravity_kernel(
    View<const Real,1> chi, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,3> kg, View<const int,2> conn_ac,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    const Real* __restrict hp, const Real* __restrict hpT,
    const Real* __restrict wgll3d,
    View<Real,1> force, int ispec_start, int offset)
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

    sh_u[q] = (q < NGLLEM) ? chi(adof) : Real(0);
    __syncthreads();
    Real gchi[NDIM];
    fluid_point_gradient(sh_u, jacomat, ielem, q, i, j, k, hp, gchi);

    const Real r = rho(ielem, igll3);
    const Real rinv = (r > 0) ? Real(1) / r : Real(0);
    const Real J = wgll3d[igll3] * jacodet(ielem, igll3);
    const Real u0 = w(fs,0,igll3), u1 = w(fs,1,igll3), u2 = w(fs,2,igll3);
    const Real src = J * (kg(fs,0,igll3) * (gchi[0] + u0)
                        + kg(fs,1,igll3) * (gchi[1] + u1)
                        + kg(fs,2,igll3) * (gchi[2] + u2));

    // flux_contract barriers before it overwrites sh_u, so the gradient reads
    // above are complete
    const Real s = flux_contract(sh_u, jacomat, ielem, q, i, j, k,
                                 rinv * u0, rinv * u1, rinv * u2, J, hpT, hpT);

    if(q < NGLLEM) accum(&force(adof), src - s, on_edge(i,j,k));
}

/** @brief Eqs. (92), (141)-(143): node-local acceleration of u */
__global__ void gasi_aux_acceleration_kernel(
    View<const Real,1> dchi, View<const Real,1> ddchi, Real half_dt,
    View<const Real,3> w_dot, View<const Real,3> fluid_q,
    View<const Real,3> kg, View<const Real,3> A,
    View<const Real,2> rho, View<const Real,2> g, View<const Real,3> grad_phi,
    View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,4> jacomat, const Real* __restrict hp,
    Real ox, Real oy, Real oz, Real dt, Real denom,
    View<Real,3> w_ddot, int fluid_offset)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int fs = blockIdx.x;
    const int ielem = fluid_offset + fs;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int adof = conn_ac(fs, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    sh_u[q] = (q < NGLLEM) ? dchi(adof) + half_dt * ddchi(adof) : Real(0);
    __syncthreads();
    Real gdc[NDIM];
    fluid_point_gradient(sh_u, jacomat, ielem, q, i, j, k, hp, gdc);

    if(q >= NGLLEM) return;

    const int inode = mesh_conn(ielem, q);
    const Real r = rho(ielem, q);
    const Real cdd = ddchi(adof);
    const Real gv[NDIM] = {g(inode,0), g(inode,1), g(inode,2)};

    const Real vx = gdc[0] + w_dot(fs,0,q);
    const Real vy = gdc[1] + w_dot(fs,1,q);
    const Real vz = gdc[2] + w_dot(fs,2,q);
    const Real cor[NDIM] = {oy*vz - oz*vy, oz*vx - ox*vz, ox*vy - oy*vx};
    const Real Aq = A(fs,0,q) * fluid_q(fs,0,q) + A(fs,1,q) * fluid_q(fs,1,q)
                  + A(fs,2,q) * fluid_q(fs,2,q);

    Real rr[NDIM];
    for(int c = 0; c < NDIM; ++c) {
        rr[c] = Real(-2) * cor[c] - r * kg(fs,c,q) * cdd - gv[c] * Aq
              - r * grad_phi(ielem,c,q);
    }
    const Real cx = oy*rr[2] - oz*rr[1];
    const Real cy = oz*rr[0] - ox*rr[2];
    const Real cz = ox*rr[1] - oy*rr[0];
    const Real Od = ox*rr[0] + oy*rr[1] + oz*rr[2];
    w_ddot(fs,0,q) = (rr[0] - dt*cx + dt*dt*Od*ox) / denom;
    w_ddot(fs,1,q) = (rr[1] - dt*cy + dt*dt*Od*oy) / denom;
    w_ddot(fs,2,q) = (rr[2] - dt*cz + dt*dt*Od*oz) / denom;
}

/** @brief Eq. (90): force_el += rho_F (n.s_S) g jacow; flat over face points */
__global__ void interface_gravity_ac2el_kernel(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= nfaces * constants::NGLLSF) return;
    const int iface = idx / constants::NGLLSF;
    const int igll2 = idx - iface * constants::NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);
    const int ig = ibool(ielem, igll3);
    const int inode_el = ig2local_el(ig);
    const Real ns = norm(iface,igll2,0) * displ_el(inode_el,0)
                  + norm(iface,igll2,1) * displ_el(inode_el,1)
                  + norm(iface,igll2,2) * displ_el(inode_el,2);
    const Real c = jacoSFw(iface, igll2) * rho(ielem, igll3) * ns;
    // faces of different elements share nodes, so always atomic
    atomicAdd(&force_el(inode_el,0), c * g(ig,0));
    atomicAdd(&force_el(inode_el,1), c * g(ig,1));
    atomicAdd(&force_el(inode_el,2), c * g(ig,2));
}

__global__ void gasi_fluid_observables_kernel(
    View<const Real,3> fluid_q, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,2> g, View<const int,2> mesh_conn,
    View<Real,3> qg, View<Real,3> u_over_rho, int fluid_offset, bool want_u)
{
    const int fs = blockIdx.x;
    const int q  = threadIdx.x;
    if(q >= NGLLEM) return;
    const int ielem = fluid_offset + fs;
    const int inode = mesh_conn(ielem, q);
    qg(fs,0,q) = fluid_q(fs,0,q) * g(inode,0) + fluid_q(fs,1,q) * g(inode,1)
               + fluid_q(fs,2,q) * g(inode,2);
    if(want_u) {
        const Real rinv = Real(1) / rho(ielem, q);
        for(int c = 0; c < NDIM; ++c) u_over_rho(fs,c,q) = rinv * w(fs,c,q);
    }
}

} // namespace

void gasi_fluid_source_gpu(
    View<const Real,2> rho, View<const Real,3> ac_displ, View<const Real,3> w,
    View<Real,3> fluid_q, int fluid_offset, int nspec_ac)
{
    if(nspec_ac <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gasi_fluid_source_kernel<<<nspec_ac, NGLL3PAD, 0, stream>>>(
        rho, ac_displ, w, fluid_q, fluid_offset);
}

void add_fluid_scalar_gravity_force_gpu(
    View<const Real,1> chi, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,3> kg, View<const int,2> conn_ac, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,1> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    fluid_scalar_gravity_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        chi, w, rho, kg, conn_ac, jacodet, jacomat,
        libgll::d_hprime.data_handle(), libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle(), force, ispec_start, offset);
}

void gasi_aux_acceleration_gpu(
    View<const Real,1> dchi, View<const Real,1> ddchi, Real half_dt,
    View<const Real,3> w_dot, View<const Real,3> fluid_q, View<const Real,3> kg,
    View<const Real,3> A, View<const Real,2> rho, View<const Real,2> g,
    View<const Real,3> grad_phi, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,4> jacomat, Real ox, Real oy, Real oz, Real dt,
    View<Real,3> w_ddot, int fluid_offset, int nspec_ac)
{
    if(nspec_ac <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const Real denom = Real(1) + dt*dt*(ox*ox + oy*oy + oz*oz);
    gasi_aux_acceleration_kernel<<<nspec_ac, NGLL3PAD, shmem_elem(), stream>>>(
        dchi, ddchi, half_dt, w_dot, fluid_q, kg, A, rho, g, grad_phi,
        conn_ac, mesh_conn, jacomat, libgll::d_hprime.data_handle(),
        ox, oy, oz, dt, denom, w_ddot, fluid_offset);
}

void add_interface_gravity_force_ac2el_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces)
{
    if(nfaces <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const int total = nfaces * constants::NGLLSF;
    interface_gravity_ac2el_kernel
        <<<gpu::grid_size(total), gpu::WAVESEM_BLOCK, 0, stream>>>(
        faces, gll_nodes, norm, jacoSFw, ibool, ig2local_el, displ_el, rho, g,
        force_el, nfaces);
}

void gasi_fluid_observables_gpu(
    View<const Real,3> fluid_q, View<const Real,3> w, View<const Real,2> rho,
    View<const Real,2> g, View<const int,2> mesh_conn, View<Real,3> qg,
    View<Real,3> u_over_rho, int fluid_offset, int nspec_ac)
{
    if(nspec_ac <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gasi_fluid_observables_kernel<<<nspec_ac, NGLL3PAD, 0, stream>>>(
        fluid_q, w, rho, g, mesh_conn, qg, u_over_rho, fluid_offset,
        u_over_rho.size() > 0);
}

// ===========================================================================
//  The reversed continuous adjoint, Elasto_Gravity.pdf Eqs. (144)-(146), and its
//  kernel accumulators (Eq. 131, stage 4 sensitivities). Line for line with the
//  host routines of kernels/gravity.cpp, which tests/unit_tests/
//  gasi_adjoint_device.cpp compares them with. The same launch shapes as the
//  forward GASI kernels above: one block of NGLL3PAD threads per element, one
//  thread per face GLL point, one block per receiver. Fluid and solid elements
//  are finite, so the plain GLL basis is used throughout.
// ===========================================================================

namespace {

/** @brief (I + dt [O]x)^-1 v in place, Eq. (143) with the mass cancelled */
__device__ __forceinline__ void coriolis_inverse_dev(Real ox, Real oy, Real oz, Real dt,
                                                     Real v[NDIM])
{
    const Real denom = Real(1) + dt*dt*(ox*ox + oy*oy + oz*oz);
    const Real cx = oy*v[2] - oz*v[1];
    const Real cy = oz*v[0] - ox*v[2];
    const Real cz = ox*v[1] - oy*v[0];
    const Real Od = ox*v[0] + oy*v[1] + oz*v[2];
    const Real x = (v[0] - dt*cx + dt*dt*Od*ox) / denom;
    const Real y = (v[1] - dt*cy + dt*dt*Od*oy) / denom;
    const Real z = (v[2] - dt*cz + dt*dt*Od*oz) / denom;
    v[0] = x; v[1] = y; v[2] = z;
}

/** @brief dl[c][l] = d_l f_c at this thread's point, f_c staged in sh0, sh1, sh2 */
__device__ __forceinline__ void vec_point_gradient(
    const Real* __restrict sh0, const Real* __restrict sh1, const Real* __restrict sh2,
    View<const Real,4> jacomat, int ielem, int q, int i, int j, int k,
    const Real* __restrict hp, Real dl[NDIM][NDIM])
{
    fluid_point_gradient(sh0, jacomat, ielem, q, i, j, k, hp, dl[0]);
    fluid_point_gradient(sh1, jacomat, ielem, q, i, j, k, hp, dl[1]);
    fluid_point_gradient(sh2, jacomat, ielem, q, i, j, k, hp, dl[2]);
}

/** @brief b_S: force -= Jw [grad(p0) div(lam) - rho (grad lam)^T g] */
__global__ void prestress_force_el_adjoint_kernel(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    const Real* __restrict hp, const Real* __restrict wgll3d,
    View<Real,2> force, int ispec_start, int offset)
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

    const bool real_pt = q < NGLLEM;
    sh0[q] = real_pt ? displ(inode,0) : Real(0);
    sh1[q] = real_pt ? displ(inode,1) : Real(0);
    sh2[q] = real_pt ? displ(inode,2) : Real(0);
    __syncthreads();
    Real dl[NDIM][NDIM];
    vec_point_gradient(sh0, sh1, sh2, jacomat, ielem, q, i, j, k, hp, dl);
    if(!real_pt) return;

    const int gnode = mesh_conn(ielem, q);
    const Real Jw = jacodet(ielem, q) * wgll3d[q];
    const Real r = rho(ielem, q);
    const Real div = dl[0][0] + dl[1][1] + dl[2][2];
    const bool shared_node = on_edge(i,j,k);
    for(int l = 0; l < NDIM; ++l) {
        const Real gdl = g(gnode,0) * dl[0][l] + g(gnode,1) * dl[1][l] + g(gnode,2) * dl[2][l];
        accum(&force(inode,l), -(Jw * (grad_p0(ielem,l,q) * div - r * gdl)), shared_node);
    }
}

/** @brief transposed Sigma_FS gravity traction: force_el += rho_F (g.lam) n jacow */
__global__ void interface_gravity_ac2el_adjoint_kernel(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= nfaces * constants::NGLLSF) return;
    const int iface = idx / constants::NGLLSF;
    const int igll2 = idx - iface * constants::NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);
    const int ig = ibool(ielem, igll3);
    const int inode_el = ig2local_el(ig);
    const Real gl = g(ig,0) * displ_el(inode_el,0) + g(ig,1) * displ_el(inode_el,1)
                  + g(ig,2) * displ_el(inode_el,2);
    const Real c = jacoSFw(iface, igll2) * rho(ielem, igll3) * gl;
    for(int c3 = 0; c3 < NDIM; ++c3) atomicAdd(&force_el(inode_el,c3), c * norm(iface,igll2,c3));
}

/** @brief Eq. (145), node-local mu_ddot; (oax,oay,oaz) is the REVERSED rotation */
__global__ void gasi_aux_adjoint_acceleration_kernel(
    View<const Real,1> eta, View<const Real,3> mu_dot, View<const Real,3> mu,
    View<const Real,3> kg, View<const Real,3> A, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,3> grad_psi, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,4> jacomat, const Real* __restrict hp,
    Real oax, Real oay, Real oaz, Real dt, View<Real,3> mu_ddot, int fluid_offset)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int fs = blockIdx.x;
    const int ielem = fluid_offset + fs;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int adof = conn_ac(fs, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    sh_u[q] = (q < NGLLEM) ? eta(adof) : Real(0);
    __syncthreads();
    Real ge[NDIM];
    fluid_point_gradient(sh_u, jacomat, ielem, q, i, j, k, hp, ge);
    if(q >= NGLLEM) return;

    const int inode = mesh_conn(ielem, q);
    const Real r = rho(ielem, q);
    const Real rinv = (r > 0) ? Real(1) / r : Real(0);
    const Real e = sh_u[q];
    const Real gm = g(inode,0) * mu(fs,0,q) + g(inode,1) * mu(fs,1,q) + g(inode,2) * mu(fs,2,q);
    const Real v[NDIM] = {mu_dot(fs,0,q), mu_dot(fs,1,q), mu_dot(fs,2,q)};
    // -2 Oa x v = +2 Omega x v, the -C_uu^T v* of Eq. (145)
    const Real cor[NDIM] = {oay*v[2] - oaz*v[1], oaz*v[0] - oax*v[2], oax*v[1] - oay*v[0]};
    Real rr[NDIM];
    for(int c = 0; c < NDIM; ++c) {
        rr[c] = -rinv * ge[c] + kg(fs,c,q) * e - A(fs,c,q) * gm
              - grad_psi(ielem,c,q) - Real(2) * cor[c];
    }
    coriolis_inverse_dev(oax, oay, oaz, dt, rr);
    for(int c = 0; c < NDIM; ++c) mu_ddot(fs,c,q) = rr[c];
}

/** @brief Eq. (146), the gravity transposes of the scalar equation */
__global__ void fluid_scalar_gravity_adjoint_kernel(
    View<const Real,1> eta, View<const Real,3> mu, View<const Real,3> mu_dot,
    View<const Real,3> mu_ddot, View<const Real,2> rho, View<const Real,3> kg,
    View<const Real,3> A, View<const Real,2> g, View<const Real,3> grad_psi,
    Real ox, Real oy, Real oz, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    const Real* __restrict hpT, const Real* __restrict wgll3d,
    View<Real,1> force, int ispec_start, int offset)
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

    const int inode = mesh_conn(ielem, igll3);
    const Real Jw = jacodet(ielem, igll3) * wgll3d[igll3];
    const Real e = eta(adof);
    const Real gm = g(inode,0) * mu(fs,0,igll3) + g(inode,1) * mu(fs,1,igll3)
                  + g(inode,2) * mu(fs,2,igll3);
    const Real md[NDIM] = {mu_dot(fs,0,igll3), mu_dot(fs,1,igll3), mu_dot(fs,2,igll3)};
    const Real cor[NDIM] = {oy*md[2] - oz*md[1], oz*md[0] - ox*md[2], ox*md[1] - oy*md[0]};
    Real v[NDIM];
    for(int c = 0; c < NDIM; ++c) {
        v[c] = Jw * (kg(fs,c,igll3) * e - gm * A(fs,c,igll3) - grad_psi(ielem,c,igll3)
                     + Real(2) * cor[c]);
    }
    // -D_u_chi^T mu_ddot: the diagonal -(rho kg . mu_ddot, psi_chi)
    const Real kmu = kg(fs,0,igll3) * mu_ddot(fs,0,igll3) + kg(fs,1,igll3) * mu_ddot(fs,1,igll3)
                   + kg(fs,2,igll3) * mu_ddot(fs,2,igll3);
    const Real diag = -Jw * rho(ielem, igll3) * kmu;

    // D^T v (v already carries J w): flux_contract with unit J
    const Real s = flux_contract(sh_u, jacomat, ielem, q, i, j, k, v[0], v[1], v[2], Real(1),
                                 hpT, hpT);
    if(q < NGLLEM) accum(&force(adof), diag + s, on_edge(i,j,k));
}

/** @brief the q.g receiver loads: mu_ddot += M^-1 v, force += D^T v, v = r l g */
__global__ void gasi_adjoint_pressure_load_kernel(
    View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    const Real* __restrict hpT, const Real* __restrict wgll3d,
    Real oax, Real oay, Real oaz, Real dt, View<Real,1> force, View<Real,3> mu_ddot,
    int fluid_offset, bool want_force, bool want_mu)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int ir = blockIdx.x;
    const int fs = recv_elemnts(ir);
    const int ielem = fluid_offset + fs;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const int inode = mesh_conn(ielem, igll3);
    const Real c = r(ir) * recv_terms(ir, igll3);
    Real v[NDIM] = {c * g(inode,0), c * g(inode,1), c * g(inode,2)};

    // two receivers may share an element, so both outputs are atomic
    if(want_mu && q < NGLLEM) {
        const Real Jw = jacodet(ielem, q) * wgll3d[q];
        Real a[NDIM] = {v[0] / Jw, v[1] / Jw, v[2] / Jw};
        coriolis_inverse_dev(oax, oay, oaz, dt, a);
        for(int cc = 0; cc < NDIM; ++cc) atomicAdd(&mu_ddot(fs,cc,q), a[cc]);
    }
    if(want_force) {
        const Real s = flux_contract(sh_u, jacomat, ielem, q, i, j, k, v[0], v[1], v[2],
                                     Real(1), hpT, hpT);
        if(q < NGLLEM) atomicAdd(&force(conn_ac(fs, q)), s);
    }
}

/** @brief Eq. (131) fluid kappa: + w kappa^-1 (chi_ddot - q.g)(eta + rho g.mu) */
__global__ void gasi_kappa_kernel_ac_kernel(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<Real,2> kappa_kl, int fluid_offset)
{
    const int fs = blockIdx.x;
    const int q  = threadIdx.x;
    if(q >= NGLLEM) return;
    const int ielem = fluid_offset + fs;
    const int adof = conn_ac(fs, q);
    const int inode = mesh_conn(ielem, q);
    const Real gv[NDIM] = {g(inode,0), g(inode,1), g(inode,2)};
    const Real qg = fluid_q(fs,0,q) * gv[0] + fluid_q(fs,1,q) * gv[1] + fluid_q(fs,2,q) * gv[2];
    const Real gm = mu(fs,0,q) * gv[0] + mu(fs,1,q) * gv[1] + mu(fs,2,q) * gv[2];
    kappa_kl(fs, q) += w / kappa(fs, q) * (ddchi(adof) - qg) * (eta(adof) + rho(ielem, q) * gm);
}

/** @brief Eq. (131) solid rho at frozen reference fields */
__global__ void gasi_rho_kernel_el_kernel(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ,
    View<const Real,2> a_veloc, View<const Real,2> a_accel,
    View<const Real,3> b_grad_phi, View<const Real,3> a_grad_psi,
    View<const Real,2> rho, View<const Real,4> H, View<const Real,2> g,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,4> jacomat,
    const Real* __restrict hp, Real ox, Real oy, Real oz,
    View<Real,2> rho_kl, int solid_offset)
{
    extern __shared__ Real shmem[];
    Real *sh0 = shmem;
    Real *sh1 = shmem + NGLL3PAD;
    Real *sh2 = shmem + 2 * NGLL3PAD;

    const int ispec = blockIdx.x;
    const int ielem = solid_offset + ispec;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int n = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const bool real_pt = q < NGLLEM;
    sh0[q] = real_pt ? a_displ(n,0) : Real(0);
    sh1[q] = real_pt ? a_displ(n,1) : Real(0);
    sh2[q] = real_pt ? a_displ(n,2) : Real(0);
    __syncthreads();
    Real dl[NDIM][NDIM];   // dl[c][l] = d_l lam_c
    vec_point_gradient(sh0, sh1, sh2, jacomat, ielem, q, i, j, k, hp, dl);
    if(!real_pt) return;

    const int gn = mesh_conn(ielem, q);
    const Real s[NDIM] = {b_displ(n,0), b_displ(n,1), b_displ(n,2)};
    const Real l[NDIM] = {a_displ(n,0), a_displ(n,1), a_displ(n,2)};
    const Real oxs[NDIM] = {oy*s[2] - oz*s[1], oz*s[0] - ox*s[2], ox*s[1] - oy*s[0]};
    Real sum = 0;
    for(int c = 0; c < NDIM; ++c) {
        Real sH = 0, sgd = 0;
        for(int d = 0; d < NDIM; ++d) {
            sH += s[d] * H(ielem, d, c, q);
            sgd += s[d] * dl[c][d];
        }
        sum += s[c] * a_accel(n,c) + Real(2) * oxs[c] * a_veloc(n,c)
             - sH * l[c] + b_grad_phi(ielem,c,q) * l[c]
             - g(gn,c) * sgd + s[c] * a_grad_psi(ielem,c,q);
    }
    rho_kl(ispec, q) -= w * rho(ielem, q) * sum;
}

/** @brief Eq. (131) fluid rho at frozen reference fields, E5 through D^T */
__global__ void gasi_rho_kernel_ac_kernel(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,3> b_grad_phi, View<const Real,2> rho,
    View<const Real,2> kappa, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<const Real,4> jacomat,
    const Real* __restrict hp, const Real* __restrict hpT, const Real* __restrict wgll3d,
    View<Real,2> rho_kl, int fluid_offset)
{
    extern __shared__ Real shmem[];
    Real *sh_u = shmem;

    const int fs = blockIdx.x;
    const int ielem = fluid_offset + fs;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int adof = conn_ac(fs, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    sh_u[q] = (q < NGLLEM) ? eta(adof) : Real(0);
    __syncthreads();
    Real ge[NDIM];
    fluid_point_gradient(sh_u, jacomat, ielem, q, i, j, k, hp, ge);

    const int gn = mesh_conn(ielem, igll3);
    const Real r = rho(ielem, igll3);
    const Real Jw = jacodet(ielem, igll3) * wgll3d[igll3];
    const Real gv[NDIM] = {g(gn,0), g(gn,1), g(gn,2)};
    const Real qv[NDIM] = {fluid_q(fs,0,igll3), fluid_q(fs,1,igll3), fluid_q(fs,2,igll3)};
    const Real gm = gv[0]*mu(fs,0,igll3) + gv[1]*mu(fs,1,igll3) + gv[2]*mu(fs,2,igll3);
    const Real gq = gv[0]*qv[0] + gv[1]*qv[1] + gv[2]*qv[2];
    const Real qge = qv[0]*ge[0] + qv[1]*ge[1] + qv[2]*ge[2];
    const Real pm = b_grad_phi(ielem,0,igll3)*mu(fs,0,igll3)
                  + b_grad_phi(ielem,1,igll3)*mu(fs,1,igll3)
                  + b_grad_phi(ielem,2,igll3)*mu(fs,2,igll3);
    const Real b = r / kappa(fs, igll3);
    const Real term = w * (qge / r - b * gm * (ddchi(adof) - gq) - r * pm);

    // the grad(delta rho / rho) part of delta A: D^T of Jw (g.mu) q, element-local.
    // flux_contract barriers before it overwrites sh_u, so the gradient reads
    // above are complete.
    const Real s = flux_contract(sh_u, jacomat, ielem, q, i, j, k,
                                 Jw * gm * qv[0], Jw * gm * qv[1], Jw * gm * qv[2],
                                 Real(1), hpT, hpT);
    if(q < NGLLEM) {
        Real kl = rho_kl(fs, q);
        kl += term;
        kl -= w * s / Jw;
        rho_kl(fs, q) = kl;
    }
}

/** @brief Eq. (131) Sigma_FS term of the fluid rho kernel, per face point */
__global__ void gasi_rho_kernel_interface_kernel(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,2> jacodet, const Real* __restrict wgll3d,
    View<Real,2> rho_kl, int fluid_offset, int nfaces)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= nfaces * constants::NGLLSF) return;
    const int iface = idx / constants::NGLLSF;
    const int igll2 = idx - iface * constants::NGLLSF;

    const int ielem = faces(iface);
    const int fs = ielem - fluid_offset;
    const int igll3 = gll_nodes(iface, igll2);
    const int ig = ibool(ielem, igll3);
    const int n = ig2local_el(ig);
    Real ns = 0, gl = 0;
    for(int c = 0; c < NDIM; ++c) {
        ns += norm(iface, igll2, c) * b_displ_el(n, c);
        gl += g(ig, c) * a_displ_el(n, c);
    }
    const Real Jw = jacodet(ielem, igll3) * wgll3d[igll3];
    // an element with two interface faces sees its edge points twice
    atomicAdd(&rho_kl(fs, igll3), w * rho(ielem, igll3) * ns * gl * jacoSFw(iface, igll2) / Jw);
}

/** @brief stage 4, solid: Lam_g (mesh nodes), Lam_H, Lam_P (element-local) */
__global__ void gasi_reference_sensitivity_el_kernel(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ, View<const Real,2> rho,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, const Real* __restrict hp, const Real* __restrict wgll3d,
    View<Real,2> lam_g, View<Real,4> lam_H, View<Real,3> lam_P, int solid_offset)
{
    extern __shared__ Real shmem[];
    Real *sh0 = shmem;
    Real *sh1 = shmem + NGLL3PAD;
    Real *sh2 = shmem + 2 * NGLL3PAD;

    const int ispec = blockIdx.x;
    const int ielem = solid_offset + ispec;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int n = conn(ispec, igll3);
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const bool real_pt = q < NGLLEM;
    sh0[q] = real_pt ? a_displ(n,0) : Real(0);
    sh1[q] = real_pt ? a_displ(n,1) : Real(0);
    sh2[q] = real_pt ? a_displ(n,2) : Real(0);
    __syncthreads();
    Real dl[NDIM][NDIM];   // dl[c][l] = d_l lam_c
    vec_point_gradient(sh0, sh1, sh2, jacomat, ielem, q, i, j, k, hp, dl);
    if(!real_pt) return;

    const int gn = mesh_conn(ielem, q);
    const Real Jw = jacodet(ielem, q) * wgll3d[q];
    const Real r = rho(ielem, q);
    const Real s[NDIM] = {b_displ(n,0), b_displ(n,1), b_displ(n,2)};
    const Real l[NDIM] = {a_displ(n,0), a_displ(n,1), a_displ(n,2)};
    const Real div = dl[0][0] + dl[1][1] + dl[2][2];
    const bool shared_node = on_edge(i,j,k);
    for(int c = 0; c < NDIM; ++c) {
        Real sd = 0;
        for(int d = 0; d < NDIM; ++d) sd += s[d] * dl[c][d];
        accum(&lam_g(gn, c), w * Jw * r * sd, shared_node);
        lam_P(ispec, c, q) -= w * Jw * s[c] * div;
        for(int d = 0; d < NDIM; ++d) lam_H(ispec, d, c, q) += w * Jw * r * s[d] * l[c];
    }
}

/** @brief stage 4, fluid: Lam_g from the scalar and the auxiliary equations */
__global__ void gasi_reference_sensitivity_ac_kernel(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,3> A, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, const Real* __restrict wgll3d,
    View<Real,2> lam_g, int fluid_offset)
{
    const int fs = blockIdx.x;
    const int q  = threadIdx.x;
    if(q >= NGLLEM) return;
    const int k  = q / NGLL2;
    const int ij = q - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const int ielem = fluid_offset + fs;
    const int adof = conn_ac(fs, q), gn = mesh_conn(ielem, q);
    const Real Jw = jacodet(ielem, q) * wgll3d[q];
    const Real c = Real(1) / kappa(fs, q);
    const Real b = rho(ielem, q) * c;
    const Real gv[NDIM] = {g(gn,0), g(gn,1), g(gn,2)};
    const Real qv[NDIM] = {fluid_q(fs,0,q), fluid_q(fs,1,q), fluid_q(fs,2,q)};
    const Real mv[NDIM] = {mu(fs,0,q), mu(fs,1,q), mu(fs,2,q)};
    const Real gm = gv[0]*mv[0] + gv[1]*mv[1] + gv[2]*mv[2];
    const Real Aq = A(fs,0,q)*qv[0] + A(fs,1,q)*qv[1] + A(fs,2,q)*qv[2];
    const Real e = eta(adof);
    const bool shared_node = on_edge(i,j,k);
    for(int d = 0; d < NDIM; ++d) {
        accum(&lam_g(gn, d), w * Jw * (c * e * qv[d]
              - (b * ddchi(adof) * mv[d] + Aq * mv[d] - b * gm * qv[d])), shared_node);
    }
}

/** @brief stage 4, Sigma_FS: Lam_g += w rho_F (n.s) lam jacow, per face point */
__global__ void gasi_reference_sensitivity_interface_kernel(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<Real,2> lam_g, int nfaces)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= nfaces * constants::NGLLSF) return;
    const int iface = idx / constants::NGLLSF;
    const int igll2 = idx - iface * constants::NGLLSF;

    const int ielem = faces(iface);
    const int igll3 = gll_nodes(iface, igll2);
    const int ig = ibool(ielem, igll3);
    const int n = ig2local_el(ig);
    Real ns = 0;
    for(int d = 0; d < NDIM; ++d) ns += norm(iface, igll2, d) * b_displ_el(n, d);
    const Real c = w * jacoSFw(iface, igll2) * rho(ielem, igll3) * ns;
    for(int d = 0; d < NDIM; ++d) atomicAdd(&lam_g(ig, d), c * a_displ_el(n, d));
}

/** @brief stage 4, the explicit d/dg of the q.g receivers: Lam_g += w r l q */
__global__ void gasi_reference_sensitivity_receivers_kernel(
    Real w, View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,3> fluid_q, View<const int,2> mesh_conn, View<Real,2> lam_g, int fluid_offset)
{
    const int ir = blockIdx.x;
    const int q  = threadIdx.x;
    if(q >= NGLLEM) return;
    const int fs = recv_elemnts(ir);
    const int gn = mesh_conn(fluid_offset + fs, q);
    const Real c = w * r(ir) * recv_terms(ir, q);
    for(int d = 0; d < NDIM; ++d) atomicAdd(&lam_g(gn, d), c * fluid_q(fs, d, q));
}

} // namespace

void add_prestress_force_el_adjoint_gpu(
    View<const Real,2> displ, View<const Real,2> rho, View<const Real,3> grad_p0,
    View<const Real,2> g, View<const int,2> conn, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,2> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    prestress_force_el_adjoint_kernel<<<nspec_used, NGLL3PAD, shmem_vec(), stream>>>(
        displ, rho, grad_p0, g, conn, mesh_conn, jacodet, jacomat,
        libgll::d_hprime.data_handle(), libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset);
}

void add_interface_gravity_force_ac2el_adjoint_gpu(
    View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> displ_el, View<const Real,2> rho, View<const Real,2> g,
    View<Real,2> force_el, int nfaces)
{
    if(nfaces <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const int total = nfaces * constants::NGLLSF;
    interface_gravity_ac2el_adjoint_kernel
        <<<gpu::grid_size(total), gpu::WAVESEM_BLOCK, 0, stream>>>(
        faces, gll_nodes, norm, jacoSFw, ibool, ig2local_el, displ_el, rho, g,
        force_el, nfaces);
}

void gasi_aux_adjoint_acceleration_gpu(
    View<const Real,1> eta, View<const Real,3> mu_dot, View<const Real,3> mu,
    View<const Real,3> kg, View<const Real,3> A, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,3> grad_psi, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,4> jacomat,
    Real ox, Real oy, Real oz, Real dt, View<Real,3> mu_ddot,
    int fluid_offset, int nspec_ac)
{
    if(nspec_ac <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    // the reversed adjoint's Coriolis block is the forward one with -Omega
    gasi_aux_adjoint_acceleration_kernel<<<nspec_ac, NGLL3PAD, shmem_elem(), stream>>>(
        eta, mu_dot, mu, kg, A, rho, g, grad_psi, conn_ac, mesh_conn, jacomat,
        libgll::d_hprime.data_handle(), -ox, -oy, -oz, dt, mu_ddot, fluid_offset);
}

void add_fluid_scalar_gravity_force_adjoint_gpu(
    View<const Real,1> eta, View<const Real,3> mu, View<const Real,3> mu_dot,
    View<const Real,3> mu_ddot, View<const Real,2> rho, View<const Real,3> kg,
    View<const Real,3> A, View<const Real,2> g, View<const Real,3> grad_psi,
    Real ox, Real oy, Real oz, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat, View<Real,1> force,
    int ispec_start, int nspec_used, int offset)
{
    if(nspec_used <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    fluid_scalar_gravity_adjoint_kernel<<<nspec_used, NGLL3PAD, shmem_elem(), stream>>>(
        eta, mu, mu_dot, mu_ddot, rho, kg, A, g, grad_psi, ox, oy, oz,
        conn_ac, mesh_conn, jacodet, jacomat,
        libgll::d_hprimeT.data_handle(), libgll::d_wgll_elem.data_handle(),
        force, ispec_start, offset);
}

void gasi_adjoint_pressure_load_gpu(
    View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<const Real,2> jacodet, View<const Real,4> jacomat,
    Real ox, Real oy, Real oz, Real dt, View<Real,1> force, View<Real,3> mu_ddot,
    int fluid_offset)
{
    const int nrecvs = static_cast<int>(r.extent(0));
    if(nrecvs <= 0) return;
    const bool want_force = force.size() > 0, want_mu = mu_ddot.size() > 0;
    if(!want_force && !want_mu) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gasi_adjoint_pressure_load_kernel<<<nrecvs, NGLL3PAD, shmem_elem(), stream>>>(
        r, recv_elemnts, recv_terms, g, conn_ac, mesh_conn, jacodet, jacomat,
        libgll::d_hprimeT.data_handle(), libgll::d_wgll_elem.data_handle(),
        -ox, -oy, -oz, dt, force, mu_ddot, fluid_offset, want_force, want_mu);
}

void gasi_kappa_kernel_ac_gpu(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,2> g, View<const int,2> conn_ac, View<const int,2> mesh_conn,
    View<Real,2> kappa_kl, int fluid_offset, int nspec_ac)
{
    if(nspec_ac <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gasi_kappa_kernel_ac_kernel<<<nspec_ac, NGLL3PAD, 0, stream>>>(
        w, ddchi, fluid_q, eta, mu, rho, kappa, g, conn_ac, mesh_conn, kappa_kl, fluid_offset);
}

void gasi_rho_kernel_el_gpu(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ,
    View<const Real,2> a_veloc, View<const Real,2> a_accel,
    View<const Real,3> b_grad_phi, View<const Real,3> a_grad_psi,
    View<const Real,2> rho, View<const Real,4> H, View<const Real,2> g,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,4> jacomat,
    Real ox, Real oy, Real oz, View<Real,2> rho_kl, int solid_offset, int nspec_el)
{
    if(nspec_el <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gasi_rho_kernel_el_kernel<<<nspec_el, NGLL3PAD, shmem_vec(), stream>>>(
        w, b_displ, a_displ, a_veloc, a_accel, b_grad_phi, a_grad_psi, rho, H, g,
        conn, mesh_conn, jacomat, libgll::d_hprime.data_handle(), ox, oy, oz,
        rho_kl, solid_offset);
}

void gasi_rho_kernel_ac_gpu(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,3> b_grad_phi, View<const Real,2> rho,
    View<const Real,2> kappa, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<const Real,4> jacomat,
    View<Real,2> rho_kl, int fluid_offset, int nspec_ac)
{
    if(nspec_ac <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gasi_rho_kernel_ac_kernel<<<nspec_ac, NGLL3PAD, shmem_elem(), stream>>>(
        w, ddchi, fluid_q, eta, mu, b_grad_phi, rho, kappa, g, conn_ac, mesh_conn,
        jacodet, jacomat, libgll::d_hprime.data_handle(), libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle(), rho_kl, fluid_offset);
}

void gasi_rho_kernel_interface_gpu(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<const Real,2> g, View<const Real,2> jacodet, View<Real,2> rho_kl,
    int fluid_offset, int nfaces)
{
    if(nfaces <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const int total = nfaces * constants::NGLLSF;
    gasi_rho_kernel_interface_kernel
        <<<gpu::grid_size(total), gpu::WAVESEM_BLOCK, 0, stream>>>(
        w, faces, gll_nodes, norm, jacoSFw, ibool, ig2local_el, b_displ_el, a_displ_el,
        rho, g, jacodet, libgll::d_wgll_elem.data_handle(), rho_kl, fluid_offset, nfaces);
}

void gasi_reference_sensitivity_el_gpu(
    Real w, View<const Real,2> b_displ, View<const Real,2> a_displ, View<const Real,2> rho,
    View<const int,2> conn, View<const int,2> mesh_conn, View<const Real,2> jacodet,
    View<const Real,4> jacomat, View<Real,2> lam_g, View<Real,4> lam_H, View<Real,3> lam_P,
    int solid_offset, int nspec_el)
{
    if(nspec_el <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gasi_reference_sensitivity_el_kernel<<<nspec_el, NGLL3PAD, shmem_vec(), stream>>>(
        w, b_displ, a_displ, rho, conn, mesh_conn, jacodet, jacomat,
        libgll::d_hprime.data_handle(), libgll::d_wgll_elem.data_handle(),
        lam_g, lam_H, lam_P, solid_offset);
}

void gasi_reference_sensitivity_ac_gpu(
    Real w, View<const Real,1> ddchi, View<const Real,3> fluid_q, View<const Real,1> eta,
    View<const Real,3> mu, View<const Real,2> rho, View<const Real,2> kappa,
    View<const Real,3> A, View<const Real,2> g, View<const int,2> conn_ac,
    View<const int,2> mesh_conn, View<const Real,2> jacodet, View<Real,2> lam_g,
    int fluid_offset, int nspec_ac)
{
    if(nspec_ac <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gasi_reference_sensitivity_ac_kernel<<<nspec_ac, NGLL3PAD, 0, stream>>>(
        w, ddchi, fluid_q, eta, mu, rho, kappa, A, g, conn_ac, mesh_conn, jacodet,
        libgll::d_wgll_elem.data_handle(), lam_g, fluid_offset);
}

void gasi_reference_sensitivity_interface_gpu(
    Real w, View<const int,1> faces, View<const int,2> gll_nodes, View<const Real,3> norm,
    View<const Real,2> jacoSFw, View<const int,2> ibool, View<const int,1> ig2local_el,
    View<const Real,2> b_displ_el, View<const Real,2> a_displ_el, View<const Real,2> rho,
    View<Real,2> lam_g, int nfaces)
{
    if(nfaces <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    const int total = nfaces * constants::NGLLSF;
    gasi_reference_sensitivity_interface_kernel
        <<<gpu::grid_size(total), gpu::WAVESEM_BLOCK, 0, stream>>>(
        w, faces, gll_nodes, norm, jacoSFw, ibool, ig2local_el, b_displ_el, a_displ_el,
        rho, lam_g, nfaces);
}

void gasi_reference_sensitivity_receivers_gpu(
    Real w, View<const Real,1> r, View<const int,1> recv_elemnts, View<const Real,2> recv_terms,
    View<const Real,3> fluid_q, View<const int,2> mesh_conn, View<Real,2> lam_g,
    int fluid_offset)
{
    const int nrecvs = static_cast<int>(r.extent(0));
    if(nrecvs <= 0) return;
    auto stream = (gpu::gpuStream_t)gpu::stream_compute;
    gasi_reference_sensitivity_receivers_kernel<<<nrecvs, NGLL3PAD, 0, stream>>>(
        w, r, recv_elemnts, recv_terms, fluid_q, mesh_conn, lam_g, fluid_offset);
}

} // namespace kernels
} // namespace WaveSem3D
