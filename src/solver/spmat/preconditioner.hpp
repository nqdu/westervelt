#ifndef _WAVESEM_SPMAT_PRECONDITIONER_H
#define _WAVESEM_SPMAT_PRECONDITIONER_H

#include "solver/spmat/spmat.hpp"

#include <array>
#include <vector>

namespace WaveSem3D {

/**
 * @brief Anything that can approximate the action of A^-1 on a vector.
 *
 * apply() is deliberately NOT const: a preconditioner that runs an inner Krylov
 * solve mutates that solver's workspace. RightPreconditionedOp holds a non-const
 * pointer, so its own const Adotx() can still drive it.
 */
struct PreconditionerBase {
    virtual ~PreconditionerBase() = default;
    virtual void apply(View<const Real,1> v, View<Real,1> y) = 0; // y ~= A^-1 v
};

/**
 * @brief Block-Jacobi preconditioner of heat.pdf (31)-(33).
 *
 * The monolithic TASI matrix of heat.pdf (29) is non-symmetric (the coupling
 * blocks Q and C are not) and badly scaled (displacement, acoustic potential and
 * temperature differ by orders of magnitude), so GMRES on its own converges
 * poorly. This preconditioner keeps only the diagonal blocks
 *
 *     A_uu = a0 M_uu + K_uu,   A_chichi = a0 M_chichi + K_chichi,
 *     A_thetatheta = b0 C_thetatheta + K_thetatheta
 *
 * each of which is SPD once the coupling is stripped away, and solves the three
 * decoupled systems independently -- never forming or inverting the global
 * matrix. Each block is solved with CG when it reports itself symmetric and
 * GMRES otherwise, so a block that is only nearly-SPD still works.
 *
 * The blocks are supplied by the caller and are NOT owned. Their sizes must sum
 * to the size of the monolithic vector, which is laid out as the blocks are
 * ordered: [U; X; Theta].
 *
 * Note the caveat heat.pdf raises at the end of section 6: dropping Q_uchi is
 * fine for a light fluid around a stiff solid, but under a strong added-mass
 * effect (a dense fluid loading a flexible structure) the outer GMRES can
 * stagnate. Nothing here detects that; watch the iteration count.
 */
class BlockJacobiPrec : public PreconditionerBase {
public:
    /**
     * @param blocks   diagonal blocks, in monolithic vector order; not owned
     * @param rtol     relative tolerance of each inner solve
     * @param maxiter  iteration cap for each inner solve
     */
    BlockJacobiPrec(std::vector<SpMatOpBase*> blocks,
                    Real rtol = 1e-3, int maxiter = 200);

    void apply(View<const Real,1> v, View<Real,1> y) override;

    int64_t size() const { return total_; }

    /** @brief inner iterations taken by each block on the last apply() */
    const std::vector<int>& last_iters() const { return last_iters_; }

    Real rtol;
    int maxiter;

private:
    std::vector<SpMatOpBase*> blocks_;
    std::vector<int64_t> offsets_;   // shape(nblocks+1), start of each block
    std::vector<int> last_iters_;
    int64_t total_ = 0;
};

/**
 * @brief The operator A*M^-1, for right-preconditioned GMRES.
 *
 * Right rather than left preconditioning because it leaves the residual GMRES
 * minimises equal to the TRUE residual b - A x: the iteration count and the
 * printed history then mean what they say, and the stopping test is not
 * distorted by the preconditioner's own scaling. The price is one extra
 * preconditioner application to recover x at the end, which
 * gmres_preconditioned() does for you.
 *
 * Holds pointers to both; neither is owned.
 */
class RightPreconditionedOp : public SpMatOpBase {
public:
    RightPreconditionedOp(const SpMatOpBase *A, PreconditionerBase *M);

    void Adotx(View<const Real,1> x, View<Real,1> y) const override;

private:
    const SpMatOpBase *A_;
    PreconditionerBase *M_;

    // Workspace for M^-1 x. From the base class's pool_, NOT a std::vector: it
    // is handed to M_->apply() and A_->Adotx(), both of which run CUDA kernels
    // under gpu_mode, so a host buffer here is an invalid device access. It
    // showed up a long way from the cause -- as an invalid read inside
    // spmat_copy_scaled, where cg() promotes the caller's Real vector into its
    // double workspace. The pool key is distinct from the Krylov ones, which
    // init_workspace_() erases per solve, so this survives.
    View<Real,1> tmp_;
};

/**
 * @brief Solve A x = b with right-preconditioned restarted GMRES.
 *
 * Runs the base-class GMRES on A*M^-1, then maps the result back with one final
 * preconditioner application. The residual history reported by that solve is the
 * true residual of the original system (see RightPreconditionedOp).
 *
 * @param A        the system operator; not modified
 * @param M        preconditioner, driven by the solve
 * @param b        right-hand side, shape(n)
 * @param x        in: initial guess, out: solution, shape(n)
 * @return number of outer GMRES iterations
 *
 * @note INEXACT PRECONDITIONING. When M is a BlockJacobiPrec, each application
 *       runs an inner Krylov solve, so M is not a fixed linear operator: the
 *       inner iteration count varies with the input vector. Standard GMRES
 *       assumes a fixed operator, so its projected residual drifts from the true
 *       one and the returned x can sit slightly outside the requested tolerance
 *       -- typically by a small factor, not an order of magnitude. Check the
 *       true residual if it matters, tighten the inner rtol, or move to FGMRES
 *       (which stores the preconditioned basis vectors and is the rigorous fix).
 */
int gmres_preconditioned(const SpMatOpBase &A, PreconditionerBase &M,
                         View<const Real,1> b, View<Real,1> x,
                         Real rtol = 1e-6, int maxiter = 1000,
                         int restart = 30, bool verbose = false);

} // namespace WaveSem3D

#endif
