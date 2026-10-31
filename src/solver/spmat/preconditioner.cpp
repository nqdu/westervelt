#include "solver/spmat/preconditioner.hpp"
#include "kernels/spmat_blas.hpp"
#include "MemoryPool.hpp"
#include "share/gpu/gpu.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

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
    const int64_t n = A.ncols;

    // Solve for the CORRECTION rather than the solution, so a warm start is kept:
    // right preconditioning solves (A M^-1) u = rhs and recovers x = M^-1 u, which
    // would need M (not M^-1) to translate an incoming guess. Working on
    // r0 = b - A x0 sidesteps that -- the correction always starts from zero.
    //
    // These three large vectors are handed straight to A.Adotx, AM.gmres and
    // M.apply, every one of which runs CUDA kernels under gpu_mode -- so they
    // have to live where the operator's own arrays live. Host std::vectors were
    // fine only while every caller of this function was CPU-only, and a GPU
    // caller faulted inside the operator rather than here. Same reason gmres()
    // itself puts its Krylov basis in a pool.
    //
    // A pool per call so RAII frees it; this is once per solve, against maxiter
    // operator applications inside, so the two cudaMallocs do not matter.
    MemoryPool pool;
    auto r0 = pool.addDevice<Real>("gmres_pre/r0", n);
    auto u  = pool.addDevice<Real>("gmres_pre/u", n);
    auto dx = pool.addDevice<Real>("gmres_pre/dx", n);
    detail::fill(u, Real(0));

    View<const Real,1> r0c(r0.data_handle(), n);

    A.Adotx(View<const Real,1>(x.data_handle(), n), r0);
    // r0 = b - A x0, through the BLAS kernels rather than a host element loop
    kernels::spmat_scal(Real(-1), r0, gpu::GPU_MODE);
    kernels::spmat_axpy(Real(1), b, r0, gpu::GPU_MODE);

    RightPreconditionedOp AM(&A, &M);

    // gmres() measures its tolerance against the norm of the right-hand side it
    // is given, which here is r0, not b. Rescale so that rtol keeps meaning
    // "relative to b" as the caller expects -- otherwise a warm start (small r0)
    // would silently demand a far tighter solve than was asked for.
    const double bnorm  = std::sqrt(A.parallel_dot(b, b));
    const double r0norm = std::sqrt(AM.parallel_dot(r0c, r0c));
    if(r0norm <= 0) return 0;   // the initial guess already solves it
    const Real rtol_eff = (bnorm > 0) ? Real(rtol * bnorm / r0norm) : rtol;

    const int iters = AM.gmres(r0c, u, rtol_eff, maxiter, restart, verbose);

    // x = x0 + M^-1 u
    M.apply(View<const Real,1>(u.data_handle(), n), dx);
    kernels::spmat_axpy(Real(1), View<const Real,1>(dx.data_handle(), n), x,
                        gpu::GPU_MODE);

    return iters;
}

} // namespace WaveSem3D
