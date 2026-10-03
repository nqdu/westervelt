#ifndef _WAVESEM_SPMAT_H
#define _WAVESEM_SPMAT_H

#include "numerical.hpp"
#include "tensor.hpp"
#include "MemoryPool.hpp"
#include <vector>

namespace WaveSem3D {

// Base class for sparse matrix operator.
//
// A concrete operator only has to provide the matrix action (Adotx) and the
// parallel inner product (parallel_dot). Given those two primitives, this base
// class offers ready-made Krylov solvers (Conjugate Gradient and restarted
// GMRES) for the linear system A x = b.
//
// All inner products / norms inside the solvers go through parallel_dot so that
// the MPI reduction and the assembly (inv_count) normalization stay consistent
// with the rest of the code. The dense book-keeping vectors are tiny and live
// on the host; the large Krylov vectors are plain host buffers, matching the
// host-loop style used elsewhere in this file.
struct SpMatOpBase {
    // Sets gpu_mode_ from gpu::GPU_MODE. init_workspace_() sets it too, but that
    // runs at the start of a SOLVE, and parallel_dot() -- which dispatches on it
    // -- is called before any solve: gmres_preconditioned() takes the norm of its
    // residual through the operator first. An operator left at the default
    // therefore ran the HOST dot over device pointers. Construct operators after
    // gpu::initialize(), which every solver already does.
    SpMatOpBase();
    virtual ~SpMatOpBase() = default;

    int64_t nrows, ncols;
    bool is_symmetric() const { return is_symmetric_; }

    virtual void Adotx(View<const Real,1> x, View<Real,1> y) const = 0; // y = A * x

    // Apply the preconditioner, z = M^-1 r. The default is the identity, which
    // makes cg() the standard unpreconditioned CG. Derived classes may override
    // (e.g. Jacobi with the operator diagonal).
    virtual void precondition(View<const Real,1> r, View<Real,1> z) const;

    // Parallel inner product  sum_i x_i * y_i * w_i  , reduced over all MPI
    // ranks, where w is weights(): the assembly multiplicity that removes the
    // double counting of shared degrees of freedom. An empty w means unit
    // weights.
    //
    // NOT virtual. Every operator in the code uses this one formula; the two
    // classes that used to override it (RightPreconditionedOp and
    // SpMatOpConstrainedBlock) only forwarded to the operator they wrap, because
    // a wrapper owns no weights of its own. That is a data problem, not a
    // dispatch one, so they call borrow_weights() instead and weights() resolves
    // it. Being non-virtual is also what lets this be a template, which the
    // mixed-precision Krylov vectors need.
    //
    // Returns double regardless of Real. The vectors may be single precision,
    // but the reduction must not be: a Krylov method loses orthogonality at the
    // rate its inner products lose accuracy, and an MPI_SUM over NP ranks in
    // float both rounds NP times and changes its summation order with the rank
    // count, so the solver would converge differently -- or stall -- purely as a
    // function of how many ranks it runs on.
    template<typename Tx, typename Ty>
    double parallel_dot(View<const Tx,1> x, View<const Ty,1> y) const;

    // The assembly weights this operator's inner product uses: its own
    // inv_count_, or those of the operator it borrows from. Walks the chain, so
    // a wrapper around a wrapper still reaches the leaf that owns the weights --
    // the recursion the virtual overrides used to give for free. An empty view
    // means unit weights.
    View<const Real,1> weights() const;

    /**
     * @brief Solve A x = b with the Conjugate Gradient method.
     *
     * Requires A to be symmetric positive-definite with respect to the inner
     * product implemented by parallel_dot.
     *
     * @param b       right-hand side, shape = (ncols)
     * @param x       in: initial guess, out: solution, shape = (ncols)
     * @param rtol    relative residual tolerance (stop when ||r|| <= rtol*||b||)
     * @param maxiter maximum number of iterations
     * @param verbose if true, print the residual history on rank 0
     * @return number of iterations actually performed
     */
    int cg(View<const Real,1> b, View<Real,1> x,
           Real rtol = 1e-6, int maxiter = 1000, bool verbose = false);

    // Whether the last cg()/gmres() call actually reached its tolerance. The
    // iteration count alone cannot say: "stopped at maxiter" and "converged on
    // the last allowed iteration" are the same number. Callers that use the
    // solution must check this.
    bool converged() const { return converged_; }

    // Smallest relative residual the working precision can deliver. A Krylov
    // residual cannot be driven below the precision of the vectors it is built
    // from: once ||r||/||b|| reaches eps(Real) the recursive residual is noise,
    // orthogonality is lost, and the recurrences diverge instead of stalling.
    // cg() clamps rtol to this and says so once.
    static Real rtol_floor();

    /**
     * @brief Solve A x = b with restarted GMRES(restart).
     *
     * Works for general (non-symmetric) A.
     *
     * @param b       right-hand side, shape = (ncols)
     * @param x       in: initial guess, out: solution, shape = (ncols)
     * @param rtol    relative residual tolerance (stop when ||r|| <= rtol*||b||)
     * @param maxiter maximum number of iterations (matrix-vector products)
     * @param restart Krylov subspace size before a restart
     * @param verbose if true, print the residual history on rank 0
     * @return number of iterations actually performed
     */
    int gmres(View<const Real,1> b, View<Real,1> x,
              Real rtol = 1e-6, int maxiter = 1000, int restart = 30,
              bool verbose = false);

protected:
    // (Re)create dm_ on the host or device according to gpu::GPU_MODE and set
    // gpu_mode_. Called at the start of each solve; drops any previous
    // workspace. Defined in the source file so no GPU headers leak in here.
    void init_workspace_();

    MemoryPool pool_;        // Krylov-solver workspace (host or device memory)
    bool gpu_mode_ = false;  // true when dm_ lives in device memory

    View<Real,1> inv_count_; // shape = (nrows), used for inner product normalization

    // A wrapper operator (one that forwards Adotx to another) owns no assembly
    // weights; point this at the operator it wraps and weights() will find them.
    // Resolved at call time rather than copied, so it cannot go stale if the
    // wrapped operator re-initializes and its pool hands back a new buffer.
    void borrow_weights(const SpMatOpBase *src) { weight_src_ = src; }
    const SpMatOpBase *weight_src_ = nullptr;

    bool is_symmetric_ = false;
    bool converged_ = false; // set by cg()/gmres(), read through converged()
};

} // namespace WaveSem3D

#endif