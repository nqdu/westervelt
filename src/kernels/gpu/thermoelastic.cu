#include "tensor.hpp"
#include "numerical.hpp"
#include "constants.hpp"
#include "kernels/gpu/common.cuh"        // gpu::grid_size, gpu::WAVESEM_BLOCK
// libgll.hpp BEFORE mxm.cuh: mxm.cuh uses libgll::NGLL but does not include it
#include "share/quadrature/libgll.hpp"   // libgll::d_hprime, d_hprimeT, d_wgll_elem
#include "kernels/gpu/mxm.cuh"           // detail::compute_dchidxi_single

// Device implementations of the TASI coupling operators of heat.pdf (24)-(25).
// Each *_gpu entry point mirrors its host loop in src/kernels/thermoelastic.cpp
// term for term; the host wrapper's doc comment is the reference for shapes and
// physical meaning.
//
// The four volume operators follow gpu/heat_eq.cu: one block per element,
// NGLL3PAD threads, the GLL tables staged in shared memory, and the host's
// `+=` into a shared node becoming atomicAdd only where the node really is
// shared. The two interface operators follow gpu/bc_impl.cu: one thread per
// face point, always atomic.
//
// NOTE d_wgll_elem is NGLLEM wide, NOT padded, so every read of it here sits
// inside a `q < NGLLEM` guard.
//
// The libgll tables are HOST objects that hold device pointers, so they cannot
// be named from device code; each launcher passes the raw pointers in, exactly
// as gpu/heat_eq.cu does.

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;
using constants::NGLL;
using constants::NGLLSF;
using gpu::NGLL3PAD;
constexpr int NGLL2 = NGLL * NGLL;

namespace {

/**
 * @brief gamma = 3*kappa*alpha_T of heat.pdf (5)
 *
 * The two coefficients are indexed DIFFERENTLY and that is the easiest thing to
 * get wrong here: kappa is a material array, so it takes the material-local
 * `ispec`, while alpha_T spans every element and takes the mesh `ielem`. Mirrors
 * gamma_at() in the host file.
 */
__device__ __forceinline__ Real
gamma_at(View<const Real,2> kappa, View<const Real,2> alpha_T,
         int ispec, int ielem, int q)
{
    return 3 * kappa(ispec, q) * alpha_T(ielem, q);
}

/**
 * @brief per-face-point coefficient; an EMPTY kappa means a unit coefficient
 *
 * The interface routines are used both with gamma_f (Q_theta_u) and with no
 * coefficient at all (Q_uchi), and the caller signals the latter by passing a
 * default-constructed View. The branch is uniform across the block, so it costs
 * nothing, but it must come before any indexing of kappa.
 */
__device__ __forceinline__ Real
face_coef(View<const Real,2> kappa, View<const Real,2> alpha_T,
          int offset, int ielem, int q)
{
    return kappa.extent(0) == 0 ? Real(1)
                                : gamma_at(kappa, alpha_T, ielem - offset, ielem, q);
}

/** @brief is this GLL point on the element's boundary, i.e. shared with another block? */
__device__ __forceinline__ bool
on_element_edge(int i, int j, int k)
{
    return i == 0 || i == NGLL-1 || j == 0 || j == NGLL-1 || k == 0 || k == NGLL-1;
}

/**
 * @brief accumulate into a node, atomically only when it is shared
 *
 * An element-interior GLL point belongs to exactly one element, so exactly one
 * block writes it and a plain += is safe. Boundary points are shared, hence the
 * atomic. Same split as compute_forces_heat_kernel.
 */
__device__ __forceinline__ void
accumulate(Real *dst, Real value, bool shared)
{
    if(shared) atomicAdd(dst, value);
    else       *dst += value;
}

// ---------------------------------------------------------------------------
//  add_thermal_stress_force -- weak divergence of the thermal pressure
// ---------------------------------------------------------------------------
/**
 * @brief one block per element: force += scale * C_utheta * theta (heat.pdf 24)
 *
 * F_i(a) = sum_q w J gamma theta d(N_a)/d(x_i). Per output component i the three
 * reference-space fluxes wjg*jm(a,i,q) are staged together, so one barrier
 * serves all three transpose-derivative reads instead of one each.
 */
__global__ void thermal_stress_force_kernel(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_u,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    const Real* __restrict hprimeT,
    const Real* __restrict wgll3d,
    Real scale,
    int ispec_start, int offset,
    View<Real,2> force)
{
    extern __shared__ Real shmem[];
    auto sh_g  = ViewFixed<Real, NDIM, NGLL3PAD>(shmem);          // the three fluxes
    auto sh_hT = ViewFixed<Real, NGLL, NGLL>(shmem + sh_g.size());

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    if(q < NGLL2) {
        const int r = q / NGLL, s = q % NGLL;
        sh_hT(r,s) = hprimeT[r * NGLL + s];
    }

    // the scalar the divergence acts on: the thermal pressure gamma*theta,
    // already carrying the quadrature weight and the caller's scale
    Real wjg = Real(0);
    if(q < NGLLEM) {
        wjg = scale * wgll3d[q] * jacodet(ielem, q) *
              gamma_at(kappa, alpha_T, ispec, ielem, q) *
              theta(conn_theta(ielem, igll3));
    }

    const int idst = (q < NGLLEM) ? conn_u(ispec, igll3) : 0;
    const bool shared = on_element_edge(i, j, k);

    for(int ic = 0; ic < NDIM; ++ic) {
        // barrier BEFORE the write: orders the overwrite against the previous
        // pass's reads (and, on ic == 0, against the sh_hT fill above)
        __syncthreads();
        for(int a = 0; a < NDIM; ++a) {
            sh_g(a, q) = (q < NGLLEM) ? wjg * jacomat(ielem, a, ic, q) : Real(0);
        }
        __syncthreads();

        Real out = 0, part;
        for(int a = 0; a < NDIM; ++a) {
            detail::compute_dchidxi_single(
                &sh_g(a, 0), sh_hT.data_handle(), i, j, k, a, part);
            out += part;
        }

        if(q < NGLLEM) accumulate(&force(idst, ic), out, shared);
    }
}

// ---------------------------------------------------------------------------
//  add_strain_rate_heat_solid -- the discrete transpose of the above
// ---------------------------------------------------------------------------
/**
 * @brief one block per element: load += scale * C_utheta^T * veloc (heat.pdf 24)
 *
 * Nodal under GLL collocation: w*J*gamma*(div v) at each point, so the only
 * scatter is the one conn_theta performs. div v accumulates in a register across
 * the three velocity components.
 */
__global__ void strain_rate_heat_solid_kernel(
    View<const Real,2> veloc,
    View<const int,2> conn_u,
    View<const int,2> conn_theta,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    const Real* __restrict hprime,
    const Real* __restrict wgll3d,
    Real scale,
    int ispec_start, int offset,
    View<Real,1> load)
{
    extern __shared__ Real shmem[];
    auto sh_v = ViewFixed<Real, NGLL3PAD>(shmem);
    auto sh_h = ViewFixed<Real, NGLL, NGLL>(shmem + sh_v.size());

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    if(q < NGLL2) {
        const int r = q / NGLL, s = q % NGLL;
        sh_h(r,s) = hprime[r * NGLL + s];
    }

    const int isrc = (q < NGLLEM) ? conn_u(ispec, igll3) : 0;

    // div v = sum_i sum_a jm(a,i,q) d(v_i)/d(xi_a)
    Real divv = 0;
    for(int ic = 0; ic < NDIM; ++ic) {
        __syncthreads();
        sh_v(q) = (q < NGLLEM) ? veloc(isrc, ic) : Real(0);
        __syncthreads();

        Real dv[NDIM];
        for(int a = 0; a < NDIM; ++a) {
            detail::compute_dchidxi_single(
                sh_v.data_handle(), sh_h.data_handle(), i, j, k, a, dv[a]);
        }
        if(q < NGLLEM) {
            divv += dv[0] * jacomat(ielem, 0, ic, q) +
                    dv[1] * jacomat(ielem, 1, ic, q) +
                    dv[2] * jacomat(ielem, 2, ic, q);
        }
    }

    if(q < NGLLEM) {
        const Real v = scale * wgll3d[q] *
                       jacodet(ielem, q) *
                       gamma_at(kappa, alpha_T, ispec, ielem, q) * divv;
        accumulate(&load(conn_theta(ielem, igll3)), v, on_element_edge(i, j, k));
    }
}

// ---------------------------------------------------------------------------
//  add_thermo_acoustic_coupling -- diagonal, no derivative
// ---------------------------------------------------------------------------
/**
 * @brief one block per element: out += scale * C_chitheta * theta (heat.pdf 24)
 *
 * Diagonal under GLL collocation, so gamma_f/kappa_f = 3*alpha_T and neither a
 * derivative table nor shared memory is needed.
 */
__global__ void thermo_acoustic_coupling_kernel(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_chi,
    View<const Real,2> jacodet,
    View<const Real,2> alpha_T,
    const Real* __restrict wgll3d,
    Real scale,
    int ispec_start, int offset,
    View<Real,1> out)
{
    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    if(q >= NGLLEM) return;

    const int k  = q / NGLL2;
    const int ij = q - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    const Real v = scale * wgll3d[q] * jacodet(ielem, q) *
                   3 * alpha_T(ielem, q) * theta(conn_theta(ielem, q));
    accumulate(&out(conn_chi(ispec, q)), v, on_element_edge(i, j, k));
}

// ---------------------------------------------------------------------------
//  add_strain_rate_heat_fluid -- grad-grad with an isotropic coefficient
// ---------------------------------------------------------------------------
/**
 * @brief one block per element: out += scale * (C_thetachi / T_0) * chi (heat.pdf 24)
 *
 * The same shape as compute_forces_heat_kernel -- physical gradient, scale by
 * gamma_f/rho_f, weak divergence back -- but with a scalar coefficient instead
 * of a conductivity tensor, and accumulating + rather than -.
 */
__global__ void strain_rate_heat_fluid_kernel(
    View<const Real,1> chi,
    View<const int,2> conn_chi,
    View<const int,2> conn_theta,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> rho,
    View<const Real,2> alpha_T,
    const Real* __restrict hprime,
    const Real* __restrict hprimeT,
    const Real* __restrict wgll3d,
    Real scale,
    int ispec_start, int offset,
    View<Real,1> out)
{
    extern __shared__ Real shmem[];
    auto sh_u  = ViewFixed<Real, NGLL3PAD>(shmem);
    auto sh_h  = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size());
    auto sh_hT = ViewFixed<Real, NGLL, NGLL>(shmem + sh_u.size() + sh_h.size());

    const int ispec = blockIdx.x + ispec_start;
    const int ielem = ispec + offset;
    const int q = threadIdx.x;
    const int igll3 = (q >= NGLLEM) ? NGLLEM - 1 : q;
    const int k  = igll3 / NGLL2;
    const int ij = igll3 - k * NGLL2;
    const int j  = ij / NGLL;
    const int i  = ij - j * NGLL;

    sh_u(q) = (q < NGLLEM) ? chi(conn_chi(ispec, igll3)) : Real(0);
    if(q < NGLL2) {
        const int r = q / NGLL, s = q % NGLL;
        sh_h(r,s)  = hprime[r * NGLL + s];
        sh_hT(r,s) = hprimeT[r * NGLL + s];
    }
    __syncthreads();

    Real du[NDIM];
    for(int a = 0; a < NDIM; ++a) {
        detail::compute_dchidxi_single(
            sh_u.data_handle(), sh_h.data_handle(), i, j, k, a, du[a]);
    }

    // physical gradient times the isotropic coefficient gamma_f/rho_f
    const Real c = (q < NGLLEM)
        ? gamma_at(kappa, alpha_T, ispec, ielem, q) / rho(ispec, q) : Real(0);
    Real f[NDIM];
    for(int ic = 0; ic < NDIM; ++ic) {
        f[ic] = c * (du[0] * jacomat(ielem, 0, ic, q) +
                     du[1] * jacomat(ielem, 1, ic, q) +
                     du[2] * jacomat(ielem, 2, ic, q));
    }

    const Real J = (q < NGLLEM)
        ? scale * wgll3d[q] * jacodet(ielem, q) : Real(0);

    Real res = 0, part;
    for(int a = 0; a < NDIM; ++a) {
        __syncthreads();   // orders this overwrite against the previous pass's reads
        sh_u(q) = (q < NGLLEM)
            ? J * (f[0] * jacomat(ielem, a, 0, q) +
                   f[1] * jacomat(ielem, a, 1, q) +
                   f[2] * jacomat(ielem, a, 2, q))
            : Real(0);
        __syncthreads();

        detail::compute_dchidxi_single(
            sh_u.data_handle(), sh_hT.data_handle(), i, j, k, a, part);
        res += part;
    }

    if(q < NGLLEM) {
        accumulate(&out(conn_theta(ielem, igll3)), res, on_element_edge(i, j, k));
    }
}

// ---------------------------------------------------------------------------
//  interface scatter / gather -- one thread per face point
// ---------------------------------------------------------------------------
/** @brief force += scale * Q_uchi * in, along the face normal (heat.pdf 25) */
__global__ void interface_normal_scatter_kernel(
    View<const Real,1> in,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal, int offset_scal,
    View<const int,2> conn_vec, int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T, int offset_kappa,
    Real scale,
    int ntotal,
    View<Real,2> force)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= ntotal) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem1 = face_ielem1(iface);
    const int ielem2 = face_ielem2(iface);
    const int q1 = gll_nodes1(iface, igll2);
    const int q2 = gll_nodes2(iface, igll2);

    const Real w = scale * jacoSFw(iface, igll2) *
                   face_coef(kappa, alpha_T, offset_kappa, ielem1, q1) *
                   in(conn_scal(ielem1 - offset_scal, q1));

    const int idst = conn_vec(ielem2 - offset_vec, q2);
    // always atomic: one element can carry several faces of the surface, and a
    // face point is shared with the neighbouring faces' threads
    for(int i = 0; i < NDIM; ++i) {
        atomicAdd(&force(idst, i), w * norm(iface, igll2, i));
    }
}

/** @brief out += scale * Q_uchi^T * displ, the normal component (heat.pdf 25) */
__global__ void interface_normal_gather_kernel(
    View<const Real,2> displ,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal, int offset_scal,
    View<const int,2> conn_vec, int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T, int offset_kappa,
    Real scale,
    int ntotal,
    View<Real,1> out)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= ntotal) return;

    const int iface = idx / NGLLSF;
    const int igll2 = idx - iface * NGLLSF;

    const int ielem1 = face_ielem1(iface);
    const int ielem2 = face_ielem2(iface);
    const int q1 = gll_nodes1(iface, igll2);
    const int isrc = conn_vec(ielem2 - offset_vec, gll_nodes2(iface, igll2));

    Real dotp = 0;
    for(int i = 0; i < NDIM; ++i) {
        dotp += norm(iface, igll2, i) * displ(isrc, i);
    }

    atomicAdd(&out(conn_scal(ielem1 - offset_scal, q1)),
              scale * jacoSFw(iface, igll2) *
              face_coef(kappa, alpha_T, offset_kappa, ielem1, q1) * dotp);
}

} // namespace

// ---------------------------------------------------------------------------
//  launchers
// ---------------------------------------------------------------------------
// Every one guards its own grid. A rank can legitimately hold no element of a
// material and no face of the interface; gridDim.x == 0 is an invalid launch
// whose error is STICKY, surfacing in the next unrelated CUDA call -- where
// thrust reports it as cudaErrorInvalidDevice, which it is not.

/** @brief launch thermal_stress_force_kernel; see the host wrapper for shapes */
void add_thermal_stress_force_gpu(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_u,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,2> force)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    const size_t shmem = (NDIM * NGLL3PAD + NGLL2) * sizeof(Real);
    thermal_stress_force_kernel<<<nspec_used, NGLL3PAD, shmem, stream>>>(
        theta, conn_theta, conn_u, jacodet, jacomat, kappa, alpha_T,
        libgll::d_hprimeT.data_handle(), libgll::d_wgll_elem.data_handle(),
        scale, ispec_start, offset, force);
}

/** @brief launch strain_rate_heat_solid_kernel; see the host wrapper for shapes */
void add_strain_rate_heat_solid_gpu(
    View<const Real,2> veloc,
    View<const int,2> conn_u,
    View<const int,2> conn_theta,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> load)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    const size_t shmem = (NGLL3PAD + NGLL2) * sizeof(Real);
    strain_rate_heat_solid_kernel<<<nspec_used, NGLL3PAD, shmem, stream>>>(
        veloc, conn_u, conn_theta, jacodet, jacomat, kappa, alpha_T,
        libgll::d_hprime.data_handle(), libgll::d_wgll_elem.data_handle(),
        scale, ispec_start, offset, load);
}

/** @brief launch thermo_acoustic_coupling_kernel; see the host wrapper for shapes */
void add_thermo_acoustic_coupling_gpu(
    View<const Real,1> theta,
    View<const int,2> conn_theta,
    View<const int,2> conn_chi,
    View<const Real,2> jacodet,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> out)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    thermo_acoustic_coupling_kernel<<<nspec_used, NGLL3PAD, 0, stream>>>(
        theta, conn_theta, conn_chi, jacodet, alpha_T,
        libgll::d_wgll_elem.data_handle(),
        scale, ispec_start, offset, out);
}

/** @brief launch strain_rate_heat_fluid_kernel; see the host wrapper for shapes */
void add_strain_rate_heat_fluid_gpu(
    View<const Real,1> chi,
    View<const int,2> conn_chi,
    View<const int,2> conn_theta,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const Real,2> kappa,
    View<const Real,2> rho,
    View<const Real,2> alpha_T,
    Real scale,
    int ispec_start, int nspec_used, int offset,
    View<Real,1> out)
{
    if(nspec_used <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    const size_t shmem = (NGLL3PAD + 2 * NGLL2) * sizeof(Real);
    strain_rate_heat_fluid_kernel<<<nspec_used, NGLL3PAD, shmem, stream>>>(
        chi, conn_chi, conn_theta, jacodet, jacomat, kappa, rho, alpha_T,
        libgll::d_hprime.data_handle(), libgll::d_hprimeT.data_handle(),
        libgll::d_wgll_elem.data_handle(),
        scale, ispec_start, offset, out);
}

/** @brief launch interface_normal_scatter_kernel; see the host wrapper for shapes */
void add_interface_normal_scatter_gpu(
    View<const Real,1> in,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal, int offset_scal,
    View<const int,2> conn_vec, int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T, int offset_kappa,
    Real scale,
    View<Real,2> force)
{
    const int ntotal = static_cast<int>(face_ielem1.extent(0)) * NGLLSF;
    if(ntotal <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    interface_normal_scatter_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK,
                                      0, stream>>>(
        in, face_ielem1, gll_nodes1, face_ielem2, gll_nodes2, norm, jacoSFw,
        conn_scal, offset_scal, conn_vec, offset_vec,
        kappa, alpha_T, offset_kappa, scale, ntotal, force);
}

/** @brief launch interface_normal_gather_kernel; see the host wrapper for shapes */
void add_interface_normal_gather_gpu(
    View<const Real,2> displ,
    View<const int,1> face_ielem1,
    View<const int,2> gll_nodes1,
    View<const int,1> face_ielem2,
    View<const int,2> gll_nodes2,
    View<const Real,3> norm,
    View<const Real,2> jacoSFw,
    View<const int,2> conn_scal, int offset_scal,
    View<const int,2> conn_vec, int offset_vec,
    View<const Real,2> kappa,
    View<const Real,2> alpha_T, int offset_kappa,
    Real scale,
    View<Real,1> out)
{
    const int ntotal = static_cast<int>(face_ielem1.extent(0)) * NGLLSF;
    if(ntotal <= 0) return;
    auto stream = (cudaStream_t) gpu::stream_compute;
    interface_normal_gather_kernel<<<gpu::grid_size(ntotal), gpu::WAVESEM_BLOCK,
                                     0, stream>>>(
        displ, face_ielem1, gll_nodes1, face_ielem2, gll_nodes2, norm, jacoSFw,
        conn_scal, offset_scal, conn_vec, offset_vec,
        kappa, alpha_T, offset_kappa, scale, ntotal, out);
}

} // namespace kernels
} // namespace WaveSem3D
