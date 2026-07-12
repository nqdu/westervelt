#ifndef _WAVESEM_SPMAT_H
#define _WAVESEM_SPMAT_H

#include "numerical.hpp"
#include "tensor.hpp"
#include "DataManager.hpp"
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
    SpMatOpBase() = default;
    virtual ~SpMatOpBase() = default;

    int64_t nrows, ncols;
    bool is_symmetric() const { return is_symmetric_; }

    virtual void Adotx(View<const Real,1> x, View<Real,1> y) const = 0; // y = A * x

    // Parallel inner product  sum_i x_i * y_i * inv_count_i  , reduced over all
    // MPI ranks. inv_count_ (set by the derived class) removes the double
    // counting of shared degrees of freedom; if it is left empty every weight
    // is treated as 1. Implemented in the base class; override only if a
    // different inner product is required.
    virtual Real parallel_dot(View<const Real, 1> x, View<const Real, 1> y) const;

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

    DataManager dm_;         // Krylov-solver workspace (host or device memory)
    bool gpu_mode_ = false;  // true when dm_ lives in device memory

    View<Real,1> inv_count_; // shape = (nrows), used for inner product normalization
    bool is_symmetric_ = false;
};

} // namespace WaveSem3D

#endif