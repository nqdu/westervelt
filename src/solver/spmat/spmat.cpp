#include "solver/spmat/spmat.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

#include "kernels/spmat_blas.hpp"   // BLAS-1 helpers (host loop / GPU dispatch)
#include "share/gpu/gpu.hpp"          // gpu::GPU_MODE

#include <fmt/base.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace WaveSem3D
{

// ============================================================================
//  Krylov solvers built on SpMatOpBase::Adotx and SpMatOpBase::parallel_dot
// ============================================================================

SpMatOpBase::SpMatOpBase()
    : gpu_mode_(gpu::GPU_MODE)
{
    // every Krylov operator is built at solver init; the Metal backend has no
    // double-precision BLAS-1 kernels for it
    if(gpu_mode_ && gpu::backend() == gpu::Backend::Metal) {
        mpi::abort("SpMatOpBase: implicit (Krylov) solves are not supported on the "
                   "Metal GPU backend; run without --gpu_mode\n");
    }
}


void SpMatOpBase::init_workspace_()
{
    gpu_mode_ = gpu::GPU_MODE;

    // Drop any Krylov workspace left over from a previous solve so the fresh
    // add<>() below cannot collide (and so a differently-sized solve reallocates).
    // Only the workspace keys are dropped; persistent fields (e.g. inv_count_)
    // stay in the pool.
    for (const char* key : {"cg/r", "cg/p", "cg/Ap", "cg/z", "cg/rs",
                           "cg/x", "cg/b", "gmres/V", "gmres/w"}) {
        if (pool_.containsDevice(key)) pool_.eraseDevice(key);
    }
}

View<const Real,1> SpMatOpBase::weights() const
{
    const SpMatOpBase *p = this;
    while(p->weight_src_ != nullptr) p = p->weight_src_;
    return View<const Real,1>(p->inv_count_.data_handle(), p->inv_count_.extent(0));
}

template<typename Tx, typename Ty>
double SpMatOpBase::parallel_dot(View<const Tx,1> x, View<const Ty,1> y) const
{
    const int64_t n = x.extent(0);
    View<const Real,1> w = this->weights();

    // weighted local dot (host loop or GPU kernel per gpu_mode_); an extent
    // other than n means unit weights.
    if(w.extent(0) != (size_t)n) {
        w = View<const Real,1>(static_cast<const Real*>(nullptr), 0);
    }
    const double local = kernels::spmat_wdot<Tx,Ty>(x, y, w, gpu_mode_);

    // reduce in double: see the note on the declaration in spmat.hpp
    double global = 0;
    mpi::allreduce(&local, &global, 1, MPI_SUM);
    return global;
}

// Explicit instantiations, kept in step with the list in spmat_blas.cpp. cg()
// takes <Real,Real> for the directions and <double,double> for ||r_||; the
// mixed pairs are here so an operator may use them without another edit.
// float/double are named literally: with WSEM_USE_DOUBLE=ON, Real IS double.
#define WSEM_INSTANTIATE_PARALLEL_DOT(TX, TY) \
    template double SpMatOpBase::parallel_dot<TX,TY>(View<const TX,1>, View<const TY,1>) const;

WSEM_INSTANTIATE_PARALLEL_DOT(double, double)
#ifndef WSEM_USE_DOUBLE
WSEM_INSTANTIATE_PARALLEL_DOT(float,  float)
WSEM_INSTANTIATE_PARALLEL_DOT(float,  double)
WSEM_INSTANTIATE_PARALLEL_DOT(double, float)
#endif

#undef WSEM_INSTANTIATE_PARALLEL_DOT

Real SpMatOpBase::rtol_floor()
{
    // Where the recursive residual stops carrying information, with headroom.
    //
    // Carrying x and r in double (see cg()) does NOT move this much: the floor
    // is set by applying A in Real, not by the accumulation. Measured on the
    // gravity Poisson solve, best ||r||/||b|| reachable is 1.75e-8 at 1 rank,
    // 1.79e-8 at 2 and 3.92e-8 at 4 -- it DEGRADES with rank count, because the
    // reduction order does, so a floor tuned to the 1-rank figure makes the same
    // solve converge at 1 rank and diverge at 4. That is the bug this clamp
    // exists to prevent, so the bound stays at 8 eps: above the worst measured
    // value, with room for operators and rank counts not measured here.
    return Real(8) * std::numeric_limits<Real>::epsilon();
}

int SpMatOpBase::cg(View<const Real,1> b, View<Real,1> x,
                    Real rtol, int maxiter, bool verbose)
{
    const int64_t n = ncols;
    const bool root = (mpi::rank() == 0);

    converged_ = false;

    // A tolerance below the working precision cannot be met, and asking for it
    // is not harmless: CG keeps iterating past the point where the residual is
    // noise, loses orthogonality and then *diverges*, so it burns maxiter
    // iterations and returns an iterate far worse than the one it had at the
    // floor. Whether it happens to slip under the threshold first depends on
    // rounding, i.e. on the rank count -- the same solve can converge on 2 ranks
    // and blow up on 4. Clamp instead.
    const Real floor_tol = rtol_floor();
    if(rtol < floor_tol) {
        static bool warned = false;
        if(root && !warned) {
            warned = true;
            fmt::print("SpMatOpBase::cg: requested rtol {:.2e} is below what this "
                       "build's precision can deliver; using {:.2e}. Build with "
                       "WSEM_USE_DOUBLE=ON for a tighter solve.\n",
                       (double)rtol, (double)floor_tol);
        }
        rtol = floor_tol;
    }

    init_workspace_();

    // MIXED PRECISION, see the note in spmat_blas.hpp.
    //
    // The Krylov DIRECTIONS stay Real: p and Ap are what Adotx consumes and
    // produces, z is what precondition() produces, and both are Real-typed
    // interfaces implemented by the derived operators. Promoting them would
    // double every mesh-sized temporary in the SEM assembly for no gain -- the
    // operator itself is a float computation either way.
    //
    // The ACCUMULATORS are double. x_ and r_ are updated once per iteration and
    // their rounding compounds over hundreds of iterations, which is precisely
    // what made the recursive residual drift away from the true one and then
    // diverge. Carrying them in double does not lower the floor set by applying
    // A in float, but it keeps the recurrences honest down to that floor.
    View<Real,1> p  = pool_.addDevice<Real>("cg/p",  n);
    View<Real,1> Ap = pool_.addDevice<Real>("cg/Ap", n);
    View<Real,1> z  = pool_.addDevice<Real>("cg/z",  n); // preconditioned residual
    View<Real,1> rs = pool_.addDevice<Real>("cg/rs", n); // Real shadow of r_

    View<double,1> x_ = pool_.addDevice<double>("cg/x", n);
    View<double,1> b_ = pool_.addDevice<double>("cg/b", n);
    View<double,1> r_ = pool_.addDevice<double>("cg/r", n);

    View<const Real,1> pc(p.data_handle(), n);
    View<const Real,1> Apc(Ap.data_handle(), n);
    View<const Real,1> zc(z.data_handle(), n);
    View<const Real,1> rsc(rs.data_handle(), n);
    View<const Real,1> xc(x.data_handle(), n);
    View<const double,1> r_c(r_.data_handle(), n);
    View<const double,1> b_c(b_.data_handle(), n);

    // promote the caller's b and initial guess
    kernels::spmat_copy_scaled(1.0, b,  b_, gpu_mode_);
    kernels::spmat_copy_scaled(1.0, xc, x_, gpu_mode_);

    // r_ = b_ - A x. A is applied in Real; only the subtraction is in double.
    this->Adotx(xc, Ap);
    kernels::spmat_copy_scaled(1.0, b_c, r_, gpu_mode_);      // r_ = b_
    kernels::spmat_axpy(-1.0, Apc, r_, gpu_mode_);            // r_ -= A x

    const double bnorm = std::sqrt(this->parallel_dot(b, b));
    const double tol = static_cast<double>(rtol) * (bnorm > 0 ? bnorm : 1.0);

    // precondition() is virtual and Real-typed (SpMatOpGravity overrides it with
    // its Jacobi diagonal), so it gets a Real shadow of r_. Only the convergence
    // test and the accumulation need the extra digits; the preconditioner does
    // not, and one extra ndof pass per iteration is nothing beside Adotx.
    kernels::spmat_copy_scaled(1.0, r_c, rs, gpu_mode_);
    this->precondition(rsc, z);
    double rs_old = this->parallel_dot(rsc, zc);
    double rnorm = std::sqrt(this->parallel_dot(r_c, r_c));
    if(verbose && root) fmt::print("CG   iter {:4d}  residual {:.6e}\n", 0, rnorm);

    int iter = 0;
    if(rnorm <= tol) {
        converged_ = true;
    }
    else {
        // Backstop for the divergence described above, in case the clamp is not
        // enough (a very ill-conditioned operator can break down above the
        // floor). Stopping at the turn keeps the iterate near its best instead
        // of letting the recurrences run away.
        double rmin = rnorm;

        kernels::spmat_copy_scaled(1.0, zc, p, gpu_mode_);    // p = z

        for(iter = 1; iter <= maxiter; ++iter) {
            this->Adotx(pc, Ap);                       // Ap = A p
            const double pAp = this->parallel_dot(pc, Apc);
            const double alpha = rs_old / pAp;

            kernels::spmat_axpy(alpha,  pc,  x_, gpu_mode_);   // x_ += alpha p
            kernels::spmat_axpy(-alpha, Apc, r_, gpu_mode_);   // r_ -= alpha Ap

            rnorm = std::sqrt(this->parallel_dot(r_c, r_c));
            if(verbose && root) fmt::print("CG   iter {:4d}  residual {:.6e}\n", iter, rnorm);
            if(rnorm <= tol) { converged_ = true; break; }

            if(rnorm < rmin) {
                rmin = rnorm;
            }
            else if(rnorm > 100.0 * rmin) {
                if(root) {
                    fmt::print("SpMatOpBase::cg: diverging at iteration {} "
                               "(residual {:.3e}, best {:.3e}); stopping. The solve "
                               "did NOT converge.\n", iter, rnorm, rmin);
                }
                break;
            }

            kernels::spmat_copy_scaled(1.0, r_c, rs, gpu_mode_);  // shadow for the virtuals
            this->precondition(rsc, z);                // z = M^-1 r
            const double rs_new = this->parallel_dot(rsc, zc);
            const double beta = rs_new / rs_old;
            kernels::spmat_xpby(zc, Real(beta), p, gpu_mode_);    // p = z + beta p
            rs_old = rs_new;
        }
    }

    // single exit: hand the double accumulator back in the caller's precision
    kernels::spmat_copy_scaled(1.0, View<const double,1>(x_.data_handle(), n),
                               x, gpu_mode_);
    return iter > maxiter ? maxiter : iter;
}

void SpMatOpBase::precondition(View<const Real,1> r, View<Real,1> z) const
{
    // default: identity
    kernels::spmat_copy_scaled(Real(1), r, z, gpu::GPU_MODE);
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
    View<Real,1> Vflat = pool_.addDevice<Real>("gmres/V", (int64_t)(m + 1) * n);
    View<Real,1> w     = pool_.addDevice<Real>("gmres/w", n);
    auto Vcol  = [&](int j) { return View<Real,1>(Vflat.data_handle() + (int64_t)j * n, n); };
    auto Vcolc = [&](int j) { return View<const Real,1>(Vflat.data_handle() + (int64_t)j * n, n); };
    View<const Real,1> wc(w.data_handle(), n);
    View<const Real,1> xc(x.data_handle(), n);

    // small dense Hessenberg system (host, replicated across ranks)
    std::vector<Real> H((int64_t)(m + 1) * m, 0); // H[i + j*(m+1)]
    std::vector<Real> cs(m, 0), sn(m, 0), g(m + 1, 0), y(m, 0);
    auto Href = [&](int i, int j) -> Real& { return H[(int64_t)i + (int64_t)j * (m + 1)]; };

    const double bnorm = std::sqrt(this->parallel_dot(b, b));
    const double tol = static_cast<double>(rtol) * (bnorm > 0 ? bnorm : 1.0);

    int iter = 0;
    Real rnorm = 0;
    while(iter < maxiter) {
        // r = b - A x, store in V[0]
        this->Adotx(xc, Vcol(0));
        kernels::spmat_scal(Real(-1), Vcol(0), gpu::GPU_MODE);           // V[0] = -A x
        kernels::spmat_axpy(Real(1), b, Vcol(0), gpu::GPU_MODE);         // V[0] += b

        Real beta = std::sqrt(this->parallel_dot(Vcolc(0), Vcolc(0)));
        rnorm = beta;
        if(verbose && root) fmt::print("GMRES iter {:4d}  residual {:.6e}\n", iter, (double)rnorm);
        if(beta <= tol) break;

        kernels::spmat_scal(Real(1) / beta, Vcol(0), gpu::GPU_MODE);     // V[0] = r / beta
        std::fill(g.begin(), g.end(), Real(0));
        g[0] = beta;

        int k = 0; // number of Arnoldi steps taken in this cycle
        for(int j = 0; j < m && iter < maxiter; ++j) {
            this->Adotx(Vcolc(j), w);               // w = A V[j]

            // modified Gram-Schmidt orthogonalization
            for(int i = 0; i <= j; ++i) {
                const Real hij = this->parallel_dot(wc, Vcolc(i));
                Href(i, j) = hij;
                kernels::spmat_axpy(-hij, Vcolc(i), w, gpu::GPU_MODE);
            }
            const Real hnext = std::sqrt(this->parallel_dot(wc, wc));
            Href(j + 1, j) = hnext;

            bool happy = false;
            if(hnext > 0) {
                kernels::spmat_copy_scaled(Real(1) / hnext, wc, Vcol(j + 1), gpu::GPU_MODE); // V[j+1] = w / hnext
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
            if(verbose && root) fmt::print("GMRES iter {:4d}  residual {:.6e}\n", iter, (double)rnorm);
            if(rnorm <= tol || happy) break;
        }

        // back-substitution: solve H[0..k-1][0..k-1] y = g[0..k-1]
        for(int i = k - 1; i >= 0; --i) {
            Real sum = g[i];
            for(int l = i + 1; l < k; ++l) sum -= Href(i, l) * y[l];
            y[i] = (Href(i, i) != 0) ? sum / Href(i, i) : Real(0);
        }
        // x += sum_i y[i] V[i]
        for(int i = 0; i < k; ++i) kernels::spmat_axpy(y[i], Vcolc(i), x, gpu::GPU_MODE);

        if(rnorm <= tol) break;
    }

    return iter;
}

} // namespace WaveSem3D