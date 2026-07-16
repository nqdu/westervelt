#include "solver/spmat/spmat.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

#include "solver/spmat/spmat_blas.hpp"   // real kernels (USE_GPU) or no-op stubs (CPU build)
#include "share/gpu/gpu.hpp"          // kernels::GPU_MODE

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace WaveSem3D
{

namespace {

// ---- BLAS-1 helpers ---------------------------------------------------------
// Each helper works on either host or device memory depending on gpu::GPU_MODE.
// The host path is a plain loop; the device path forwards to the CUDA kernels in
// src/gpu/spmat_blas.cu (no-op stubs in a CPU build, but gpu::GPU_MODE is always
// false there so they are never reached).

// y += a * x
inline void vec_axpy(Real a, View<const Real,1> x, View<Real,1> y) {
    if(gpu::GPU_MODE) { kernels::spmat_axpy(a, x, y); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) += a * x(i);
}
// x *= a
inline void vec_scal(Real a, View<Real,1> x) {
    if(gpu::GPU_MODE) { kernels::spmat_scal(a, x); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) x(i) *= a;
}
// dst = a * src
inline void vec_copy_scaled(Real a, View<const Real,1> src, View<Real,1> dst) {
    if(gpu::GPU_MODE) { kernels::spmat_copy_scaled(a, src, dst); return; }
    const int64_t n = src.extent(0);
    for(int64_t i = 0; i < n; ++i) dst(i) = a * src(i);
}
// dst = src
inline void vec_copy(View<const Real,1> src, View<Real,1> dst) {
    vec_copy_scaled(Real(1), src, dst);
}
// y = x + b * y
inline void vec_xpby(View<const Real,1> x, Real b, View<Real,1> y) {
    if(gpu::GPU_MODE) { kernels::spmat_xpby(x, b, y); return; }
    const int64_t n = x.extent(0);
    for(int64_t i = 0; i < n; ++i) y(i) = x(i) + b * y(i);
}

} // namespace


// ============================================================================
//  Krylov solvers built on SpMatOpBase::Adotx and SpMatOpBase::parallel_dot
// ============================================================================

void SpMatOpBase::init_workspace_()
{
    gpu_mode_ = gpu::GPU_MODE;
    dm_ = DataManager(gpu_mode_ ? detail::MemorySpace::Device
                                : detail::MemorySpace::Host);
}

Real SpMatOpBase::parallel_dot(View<const Real,1> x, View<const Real,1> y) const
{
    const int64_t n = x.extent(0);
    const bool has_w = (inv_count_.extent(0) == (size_t)n);

    double local = 0.0;
    if(gpu_mode_) {
        View<const Real,1> w = has_w
            ? View<const Real,1>(inv_count_.data_handle(), n)
            : View<const Real,1>(static_cast<const Real*>(nullptr), 0);
        local = kernels::spmat_wdot(x, y, w);
    } else {
        for(int64_t i = 0; i < n; ++i) {
            const double w = has_w ? (double)inv_count_(i) : 1.0;
            local += (double)x(i) * (double)y(i) * w;
        }
    }

    Real local_real = static_cast<Real>(local);
    Real global = 0;
    mpi::allreduce(&local_real, &global, 1, MPI_SUM);
    return global;
}

int SpMatOpBase::cg(View<const Real,1> b, View<Real,1> x,
                    Real rtol, int maxiter, bool verbose)
{
    const int64_t n = ncols;
    const bool root = (mpi::rank() == 0);

    init_workspace_();

    // work vectors (host or device, depending on gpu::GPU_MODE)
    View<Real,1> r  = dm_.add<Real>("cg/r",  n);
    View<Real,1> p  = dm_.add<Real>("cg/p",  n);
    View<Real,1> Ap = dm_.add<Real>("cg/Ap", n);

    View<const Real,1> rc(r.data_handle(), n);
    View<const Real,1> pc(p.data_handle(), n);
    View<const Real,1> Apc(Ap.data_handle(), n);
    View<const Real,1> xc(x.data_handle(), n);

    // r = b - A x
    this->Adotx(xc, r);
    vec_scal(Real(-1), r);       // r = -A x
    vec_axpy(Real(1), b, r);     // r += b

    const Real bnorm = std::sqrt(this->parallel_dot(b, b));
    const Real tol = rtol * (bnorm > 0 ? bnorm : Real(1));

    Real rs_old = this->parallel_dot(rc, rc);
    Real rnorm = std::sqrt(rs_old);
    if(verbose && root) std::printf("CG   iter %4d  residual %.6e\n", 0, rnorm);
    if(rnorm <= tol) return 0;

    // p = r
    vec_copy(rc, p);

    int iter = 0;
    for(iter = 1; iter <= maxiter; ++iter) {
        this->Adotx(pc, Ap);                       // Ap = A p
        const Real pAp = this->parallel_dot(pc, Apc);
        const Real alpha = rs_old / pAp;

        vec_axpy(alpha, pc, x);                // x += alpha p
        vec_axpy(-alpha, Apc, r);              // r -= alpha Ap

        const Real rs_new = this->parallel_dot(rc, rc);
        rnorm = std::sqrt(rs_new);
        if(verbose && root) std::printf("CG   iter %4d  residual %.6e\n", iter, rnorm);
        if(rnorm <= tol) break;

        const Real beta = rs_new / rs_old;
        vec_xpby(rc, beta, p);                 // p = r + beta p
        rs_old = rs_new;
    }

    return iter > maxiter ? maxiter : iter;
}

int SpMatOpBase::gmres(View<const Real,1> b, View<Real,1> x,
                       Real rtol, int maxiter, int restart, bool verbose)
{
    const int64_t n = ncols;
    const int m = restart < 1 ? 1 : restart;
    const bool root = (mpi::rank() == 0);

    init_workspace_();

    // Krylov basis V has (m+1) vectors of length n, plus a work vector w. These
    // large vectors live in dm_ (host or device); the small dense arrays below
    // stay on the host and are identical on every rank (their entries come from
    // parallel_dot, which is already reduced across ranks).
    View<Real,1> Vflat = dm_.add<Real>("gmres/V", (int64_t)(m + 1) * n);
    View<Real,1> w     = dm_.add<Real>("gmres/w", n);
    auto Vcol  = [&](int j) { return View<Real,1>(Vflat.data_handle() + (int64_t)j * n, n); };
    auto Vcolc = [&](int j) { return View<const Real,1>(Vflat.data_handle() + (int64_t)j * n, n); };
    View<const Real,1> wc(w.data_handle(), n);
    View<const Real,1> xc(x.data_handle(), n);

    // small dense Hessenberg system (host, replicated across ranks)
    std::vector<Real> H((int64_t)(m + 1) * m, 0); // H[i + j*(m+1)]
    std::vector<Real> cs(m, 0), sn(m, 0), g(m + 1, 0), y(m, 0);
    auto Href = [&](int i, int j) -> Real& { return H[(int64_t)i + (int64_t)j * (m + 1)]; };

    const Real bnorm = std::sqrt(this->parallel_dot(b, b));
    const Real tol = rtol * (bnorm > 0 ? bnorm : Real(1));

    int iter = 0;
    Real rnorm = 0;
    while(iter < maxiter) {
        // r = b - A x, store in V[0]
        this->Adotx(xc, Vcol(0));
        vec_scal(Real(-1), Vcol(0));           // V[0] = -A x
        vec_axpy(Real(1), b, Vcol(0));         // V[0] += b

        Real beta = std::sqrt(this->parallel_dot(Vcolc(0), Vcolc(0)));
        rnorm = beta;
        if(verbose && root) std::printf("GMRES iter %4d  residual %.6e\n", iter, rnorm);
        if(beta <= tol) break;

        vec_scal(Real(1) / beta, Vcol(0));     // V[0] = r / beta
        std::fill(g.begin(), g.end(), Real(0));
        g[0] = beta;

        int k = 0; // number of Arnoldi steps taken in this cycle
        for(int j = 0; j < m && iter < maxiter; ++j) {
            this->Adotx(Vcolc(j), w);               // w = A V[j]

            // modified Gram-Schmidt orthogonalization
            for(int i = 0; i <= j; ++i) {
                const Real hij = this->parallel_dot(wc, Vcolc(i));
                Href(i, j) = hij;
                vec_axpy(-hij, Vcolc(i), w);
            }
            const Real hnext = std::sqrt(this->parallel_dot(wc, wc));
            Href(j + 1, j) = hnext;

            bool happy = false;
            if(hnext > 0) {
                vec_copy_scaled(Real(1) / hnext, wc, Vcol(j + 1)); // V[j+1] = w / hnext
            } else {
                happy = true; // exact solution lies in current subspace
            }

            // apply previous Givens rotations to the new column of H
            for(int i = 0; i < j; ++i) {
                const Real t = cs[i] * Href(i, j) + sn[i] * Href(i + 1, j);
                Href(i + 1, j) = -sn[i] * Href(i, j) + cs[i] * Href(i + 1, j);
                Href(i, j) = t;
            }
            // new Givens rotation eliminating H[j+1][j]
            const Real denom = std::sqrt(Href(j, j) * Href(j, j) +
                                         Href(j + 1, j) * Href(j + 1, j));
            if(denom > 0) {
                cs[j] = Href(j, j) / denom;
                sn[j] = Href(j + 1, j) / denom;
            } else {
                cs[j] = 1; sn[j] = 0;
            }
            Href(j, j) = cs[j] * Href(j, j) + sn[j] * Href(j + 1, j);
            Href(j + 1, j) = 0;

            // update the residual projection
            g[j + 1] = -sn[j] * g[j];
            g[j] = cs[j] * g[j];

            ++iter;
            ++k;
            rnorm = std::abs(g[j + 1]);
            if(verbose && root) std::printf("GMRES iter %4d  residual %.6e\n", iter, rnorm);
            if(rnorm <= tol || happy) break;
        }

        // back-substitution: solve H[0..k-1][0..k-1] y = g[0..k-1]
        for(int i = k - 1; i >= 0; --i) {
            Real sum = g[i];
            for(int l = i + 1; l < k; ++l) sum -= Href(i, l) * y[l];
            y[i] = (Href(i, i) != 0) ? sum / Href(i, i) : Real(0);
        }
        // x += sum_i y[i] V[i]
        for(int i = 0; i < k; ++i) vec_axpy(y[i], Vcolc(i), x);

        if(rnorm <= tol) break;
    }

    return iter;
}

} // namespace WaveSem3D