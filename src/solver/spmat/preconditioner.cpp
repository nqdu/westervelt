#include "solver/spmat/preconditioner.hpp"
#include "kernels/spmat_blas.hpp"
#include "MemoryPool.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/base.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace WaveSem3D {

BlockJacobiPrec::BlockJacobiPrec(std::vector<SpMatOpBase*> blocks,
                                 Real rtol_in, int maxiter_in)
    : rtol(rtol_in), maxiter(maxiter_in), blocks_(std::move(blocks))
{
    if(blocks_.empty()) {
        throw std::runtime_error("BlockJacobiPrec error: no diagonal blocks given.");
    }
    offsets_.resize(blocks_.size() + 1);
    offsets_[0] = 0;
    for(size_t i = 0; i < blocks_.size(); ++i) {
        if(blocks_[i] == nullptr) {
            throw std::runtime_error(
                "BlockJacobiPrec error: diagonal block " + std::to_string(i) + " is null.");
        }
        if(blocks_[i]->nrows != blocks_[i]->ncols) {
            throw std::runtime_error(
                "BlockJacobiPrec error: diagonal block " + std::to_string(i) +
                " is not square.");
        }
        offsets_[i + 1] = offsets_[i] + blocks_[i]->ncols;
    }
    total_ = offsets_.back();
    last_iters_.assign(blocks_.size(), 0);
}

void BlockJacobiPrec::apply(View<const Real,1> v, View<Real,1> y)
{
    if(v.extent(0) != static_cast<size_t>(total_) ||
       y.extent(0) != static_cast<size_t>(total_)) {
        throw std::runtime_error(
            "BlockJacobiPrec::apply error: vector length does not match the sum of "
            "the block sizes (" + std::to_string(total_) + ").");
    }

    // heat.pdf (33): three independent solves, no coupling between them
    for(size_t ib = 0; ib < blocks_.size(); ++ib) {
        const int64_t off = offsets_[ib];
        const int64_t n   = offsets_[ib + 1] - off;

        View<const Real,1> vb(v.data_handle() + off, n);
        View<Real,1>       yb(y.data_handle() + off, n);

        // start each block from zero: the Krylov vector this preconditions is a
        // residual, so the previous block solution is not a useful guess and
        // reusing it would make the preconditioner non-linear -- which GMRES,
        // built on a fixed operator, cannot tolerate.
        //
        // detail::fill, not a host loop: yb is a slice of the caller's Krylov
        // vector, which is device memory under gpu_mode.
        detail::fill(yb, Real(0));

        SpMatOpBase &A = *blocks_[ib];
        last_iters_[ib] = A.is_symmetric() ? A.cg(vb, yb, rtol, maxiter)
                                           : A.gmres(vb, yb, rtol, maxiter);
    }
}


RightPreconditionedOp::RightPreconditionedOp(const SpMatOpBase *A, PreconditionerBase *M)
    : A_(A), M_(M)
{
    if(A_ == nullptr || M_ == nullptr) {
        throw std::runtime_error("RightPreconditionedOp error: null operator or preconditioner.");
    }
    nrows = A_->nrows;
    ncols = A_->ncols;
    is_symmetric_ = false;   // A*M^-1 is not symmetric even when A is
    tmp_ = pool_.addDevice<Real>("precond/tmp", ncols);

    // the real operator owns the assembly weights (inv_count), and the
    // preconditioned system lives in the same space, so use its inner product
    borrow_weights(A_);
}

void RightPreconditionedOp::Adotx(View<const Real,1> x, View<Real,1> y) const
{
    View<Real,1> t(tmp_.data_handle(), ncols);
    M_->apply(x, t);                                             // t = M^-1 x
    A_->Adotx(View<const Real,1>(tmp_.data_handle(), ncols), y); // y = A t
}


int gmres_preconditioned(const SpMatOpBase &A, PreconditionerBase &M,
                         View<const Real,1> b, View<Real,1> x,
                         Real rtol, int maxiter, int restart, bool verbose)
{
    // Flexible GMRES (Saad 1993). M may change from one application to the next
    // -- a BlockJacobiPrec runs an inner Krylov solve to a relative tolerance, so
    // it is not a fixed linear operator -- and FGMRES keeps every preconditioned
    // basis vector z_j = M^-1 v_j and forms the correction from THEM, x += Z y.
    // Then A Z_k = V_{k+1} H holds exactly, and the residual the Givens rotations
    // track is the true residual b - A x, however inexact each M^-1 was. Plain
    // right-preconditioned GMRES would instead rebuild x = x0 + M^-1(V y) with one
    // more, different, inner solve, and leave a true residual of the order of the
    // INNER tolerance whatever rtol asked for.
    //
    // A warm start is kept as it is: each cycle starts from r = b - A x.
    const int64_t n = A.ncols;
    const int m = restart < 1 ? 1 : restart;
    const bool root = (mpi::rank() == 0);
    const bool gpu = gpu::GPU_MODE;

    // Krylov bases V (m+1 vectors) and Z (m vectors), and a work vector, where
    // the operator's arrays live (device memory under gpu_mode); a pool per call,
    // so RAII frees it. The small dense arrays are host-side and identical on
    // every rank, their entries coming from parallel_dot.
    MemoryPool pool;
    View<Real,1> Vflat = pool.addDevice<Real>("fgmres/V", (int64_t)(m + 1) * n);
    View<Real,1> Zflat = pool.addDevice<Real>("fgmres/Z", (int64_t)m * n);
    View<Real,1> w     = pool.addDevice<Real>("fgmres/w", n);
    auto Vcol  = [&](int j) { return View<Real,1>(Vflat.data_handle() + (int64_t)j * n, n); };
    auto Vcolc = [&](int j) { return View<const Real,1>(Vflat.data_handle() + (int64_t)j * n, n); };
    auto Zcol  = [&](int j) { return View<Real,1>(Zflat.data_handle() + (int64_t)j * n, n); };
    auto Zcolc = [&](int j) { return View<const Real,1>(Zflat.data_handle() + (int64_t)j * n, n); };
    View<const Real,1> wc(w.data_handle(), n);
    View<const Real,1> xc(x.data_handle(), n);

    std::vector<double> H((int64_t)(m + 1) * m, 0);   // H[i + j*(m+1)]
    std::vector<double> cs(m, 0), sn(m, 0), g(m + 1, 0), y(m, 0);
    auto Href = [&](int i, int j) -> double& { return H[(int64_t)i + (int64_t)j * (m + 1)]; };

    const double bnorm = std::sqrt(A.parallel_dot(b, b));
    const double tol = static_cast<double>(rtol) * (bnorm > 0 ? bnorm : 1.0);

    int iter = 0;
    double rnorm = 0;
    while(iter < maxiter) {
        // V[0] = b - A x
        A.Adotx(xc, Vcol(0));
        kernels::spmat_scal(Real(-1), Vcol(0), gpu);
        kernels::spmat_axpy(Real(1), b, Vcol(0), gpu);

        const double beta = std::sqrt(A.parallel_dot(Vcolc(0), Vcolc(0)));
        rnorm = beta;
        if(verbose && root) fmt::print("FGMRES iter {:4d}  residual {:.6e}\n", iter, rnorm);
        if(beta <= tol) break;

        kernels::spmat_scal(Real(1.0 / beta), Vcol(0), gpu);
        std::fill(g.begin(), g.end(), 0.0);
        g[0] = beta;

        int k = 0;
        for(int j = 0; j < m && iter < maxiter; ++j) {
            M.apply(Vcolc(j), Zcol(j));       // z_j = M^-1 v_j, kept
            A.Adotx(Zcolc(j), w);             // w = A z_j

            // modified Gram-Schmidt
            for(int i = 0; i <= j; ++i) {
                const double hij = A.parallel_dot(wc, Vcolc(i));
                Href(i, j) = hij;
                kernels::spmat_axpy(Real(-hij), Vcolc(i), w, gpu);
            }
            const double hnext = std::sqrt(A.parallel_dot(wc, wc));
            Href(j + 1, j) = hnext;

            bool happy = false;
            if(hnext > 0) {
                kernels::spmat_copy_scaled(Real(1.0 / hnext), wc, Vcol(j + 1), gpu);
            } else {
                happy = true;
            }

            // previous Givens rotations on the new column, then a new one
            for(int i = 0; i < j; ++i) {
                const double t = cs[i] * Href(i, j) + sn[i] * Href(i + 1, j);
                Href(i + 1, j) = -sn[i] * Href(i, j) + cs[i] * Href(i + 1, j);
                Href(i, j) = t;
            }
            const double denom = std::hypot(Href(j, j), Href(j + 1, j));
            if(denom > 0) {
                cs[j] = Href(j, j) / denom;
                sn[j] = Href(j + 1, j) / denom;
            } else {
                cs[j] = 1; sn[j] = 0;
            }
            Href(j, j) = cs[j] * Href(j, j) + sn[j] * Href(j + 1, j);
            Href(j + 1, j) = 0;
            g[j + 1] = -sn[j] * g[j];
            g[j] = cs[j] * g[j];

            ++iter;
            ++k;
            rnorm = std::abs(g[j + 1]);
            if(verbose && root) fmt::print("FGMRES iter {:4d}  residual {:.6e}\n", iter, rnorm);
            if(rnorm <= tol || happy) break;
        }

        // y = H^-1 g, then x += Z y
        for(int i = k - 1; i >= 0; --i) {
            double sum = g[i];
            for(int l = i + 1; l < k; ++l) sum -= Href(i, l) * y[l];
            y[i] = (Href(i, i) != 0) ? sum / Href(i, i) : 0.0;
        }
        for(int i = 0; i < k; ++i) kernels::spmat_axpy(Real(y[i]), Zcolc(i), x, gpu);

        if(rnorm <= tol) break;
    }

    return iter;
}

} // namespace WaveSem3D
