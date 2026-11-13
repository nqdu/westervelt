#ifndef _WSEM_WESTERVELT_SOLVER_H
#define _WSEM_WESTERVELT_SOLVER_H

#include "solver/acoustic/AcousticSolver.hpp"

#include <memory>
#include <string>
#include <vector>

namespace WaveSem3D
{

/**
 * @brief the Westervelt equation in pressure form, docs/theory/Westervelt.pdf
 *
 *     d_t^2 (g_kappa * p) - div(rho^-1 grad p) - (beta/kappa0^2) d_t^2 (p^2) = f,   (5)
 *
 * with the power-law (or constant-Q) compliance g_kappa of the fluid's SLS model and
 * the nonlinear coefficient beta/kappa0^2 (plan U4: kappa0, the stored modulus, not
 * kappa_R). Plan .claude/plans/westervelt.md, sections 2-3.
 *
 * WHAT IS REUSED. The linear operator of (25) is the one AcousticSolver integrates for
 * its potential -- M = kappa_U^-1 (scale_kappa/kappa), K = rho^-1 grad grad, the
 * memory variables (24) in att_ddchi, PML, sponge, Dirichlet/Neumann/fixed conditions
 * -- so a wrapped AcousticSolver holds the state, with a new meaning:
 *
 *     chi, dchi, ddchi  = P, Pdot, Pddot       (the pressure, nondimensional)
 *     att_ddchi         = M_l of (24)
 *     rmassinv          = M_eff^-1 of (46)
 *
 * and this class drives the step itself (like ASISolver), replacing only the mass
 * inverse by the nodal solve of (47)-(50), kernels::westervelt_solve_accel(), with the
 * assembled D_beta of (29) in d_nl_.
 *
 * WHAT THE MEANING CHANGE BREAKS, and how it is handled:
 *  - receivers: the pressure is chi (not -ddchi), recorded here into
 *    seismograms_wv.{h5,bin}; the wrapped solver's own seismograms (displ =
 *    grad p / rho, "pressure" = -ddchi) are never written.
 *  - snapshots: only "pressure" (= chi) is offered; displ/veloc/accel fields would
 *    be gradients of p and are refused.
 *  - sources: f of (5) is the plain load, never the compliance-filtered one of the
 *    potential form. Convention: a pressure-type source of amplitude P and time
 *    function S(t) is f = (P/kappa0(x)) S(t) delta(x - x_s) -- the load the
 *    acoustic solver already assembles for its potential (evts_terms carries the
 *    1/kappa and the sign) -- i.e. in a homogeneous fluid
 *        p_tt - kappa0 div(rho^-1 grad p) - ... = P S(t) delta(x - x_s),
 *    in the solver's units. A force-type source F is the dipole f = div(F delta),
 *    the same nodal load as xfwd_ac's force source. So for the same source, the
 *    linear p of this solver IS xfwd_ac's chi (not its pressure, -chi_tt).
 *  - Neumann data are rho^-1 d_n p; Dirichlet data prescribe p, Pdot, Pddot.
 *  - not supported, refused at start-up: solids or any other material (no
 *    fluid-solid coupling), a wavefield-injection (discontinuity) surface, the
 *    NewmarkImplicit scheme, adjoint.save_state backward, seismogram/snapshot fields
 *    other than the pressure.
 *
 * ADJOINT (SIMU_TYPE 'C' and 'A', driven by AdjointOpt, xwestervelt --adjoint).
 * 'C' rebuilds the forward pressure, from checkpoints (replaying this class's own
 * nonlinear step) or from subsampled snapshots. 'A' integrates the PDF's multiplier
 * itself, lambda^dagger of Westervelt.pdf (57)-(62): the linear acoustic operator
 * with the source r = C^T (C p - d), the data residual (seismograms_adj_wv.h5,
 * misfit.py), and the time-dependent mass (60), M_eff - 2 D_beta p(tau - t), from the
 * reconstruction's pressure of the same sample (set_forward(); AdjointOpt steps the
 * reconstruction first for this solver). That is the continuous adjoint discretised
 * by the forward scheme, not the transpose of the discrete nonlinear step; see
 * WesterveltKernel for what that leaves. Nonlinear adjoints need the forward
 * pressure at every step, hence adjoint.save_state checkpointing and Newmark.
 *
 * TIME STEP. Explicit Newmark (beta_N = 0, gamma_N = 1/2) solves the nodal
 * quadratic (47)-(50) node by node, with d^2(p^2)/dt^2 discretised as the centred
 * second difference of p^2, (42)-(44) (kernels/westervelt.cpp).
 *
 * SCALING (plan D4). beta is dimensionless but multiplies p^2/kappa0^2, so in the
 * solver's units the coefficient is beta * scale_pressure / SCALE_MODULUS / kappa0'^2,
 * scale_pressure = SCALE_FORCE * SCALE_LENGTH, the pressure unit of the sources and
 * receivers. D5: beta = 0 in absorbing (PML/sponge) elements.
 */
class WesterveltSolver
{
public:
    // simulation type; only 'F' for now
    char SIMU_TYPE = 'F';

    const SolverConfig *param_ = nullptr;

    // dimensionless time step and source time origin, from the wrapped solver
    Real dt_ = 0, t0_ = 0;

    // the state container and linear operator
    std::unique_ptr<AcousticSolver> acsol;

    // D_beta of (29), assembled and halo-summed, nondimensional, shape(ndof).
    // Zero everywhere for a linear fluid
    View<Real,1> d_nl_;

    WesterveltSolver() = default;

    // 'A' only: the reconstruction ('C') whose pressure gives the mass (60) at the
    // matching sample. Set by AdjointTraits<WesterveltSolver>::collect()
    void set_forward(const WesterveltSolver *fwd) { fwd_ = fwd; }

    // the nonlinear coefficient of the D4 scaling, scale_pressure / SCALE_MODULUS,
    // for the kernels
    Real nonlinear_scale() const { return scale_pressure_ / mat_db_->SCALE_MODULUS; }

    void build(const Mesh *mesh_in, const MaterialDatabase *matdb_in,
               const SolverConfig &param_in);
    void setup_sources_receivers(const SeisOBS &system);
    void initialize();
    void check_simu_parameters() const;

    void run();
    void iterate_time(int it, bool interp_seismograms = false);
    void advance_step(int it);

    // receivers: p = chi (and Pddot = ddchi when seismograms.fields.acceleration)
    void compute_seismograms(int it);
    void write_seismograms(int it) const;

    // snapshots of the pressure chi
    void write_snapshot(int it);

    // max |p| in physical units, all ranks
    Real check_stability() const;

    // restart files of a split run: the wrapped solver's checkpoint_blocks(),
    // in OUTPUT_FILES/RESTART/westervelt_it<step>.h5
    void write_restart() const;
    void read_restart();

    void finalize();

private:
    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;
    const MaterialFluid *mat_fluid_ = nullptr;

    // pressure unit SCALE_FORCE * SCALE_LENGTH, and the time unit
    Real scale_pressure_ = 1, scale_t_ = 1;

    // device scratch for the failure count of the nodal solve
    View<int,1> nfail_;

    // 'A': the reconstruction, and a zero velocity for the adjoint's linear solve
    const WesterveltSolver *fwd_ = nullptr;
    View<Real,1> zero_;

    // receivers: p and, optionally, Pddot, shape(nt_seismo,nrecvs,1)
    bool save_ptt_ = false;
    View<Real,3> seismo_p_, seismo_ptt_;
    View<Real,3> h_seismo_p_, h_seismo_ptt_;

    MemoryPool pool_;

    void check_supported_() const;
    void assemble_nonlinear_mass_();
    void solve_acceleration_(int it);
    void reconstruct_step_(int it);   // SIMU_TYPE 'C'

};

} // namespace WaveSem3D

#endif
