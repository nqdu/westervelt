#ifndef _WSEM_GASI_SOLVER_H
#define _WSEM_GASI_SOLVER_H

#include "constants.hpp"
#include "numerical.hpp"
#include "tensor.hpp"

#include "solver/acoustic/AcousticSolver.hpp"
#include "solver/elastic/ElasticSolver.hpp"
#include "solver/gravity/GravitySolver.hpp"
#include "solver/timescheme/TimeScheme.hpp"
#include "solver/utils/memory_variables.hpp"
#include "share/io/WavefieldIO.hpp"

#include <memory>

namespace WaveSem3D
{

/**
 * @brief Gravitational-Acoustic-Solid Interaction (GASI) solver.
 *
 * Standalone top-level solver (mirrors ASISolver): it owns its own AcousticSolver,
 * ElasticSolver and GravitySolver and does not modify any of them. It adds the
 * elasto-gravity coupling of the updated Elasto_Gravity.pdf to the ASI mechanical
 * scheme:
 *
 *   - reference fields phi0, g (nodal), H and p0 come from the GravitySolver
 *     reference stage (xfwd_grav0 -> read_reference());
 *   - every step solves the quasi-static perturbation potential
 *     K_phi phi = C_phi_s s + C_phi_chi chi + C_phi_w w (Eq. 104) and feeds
 *     grad(phi) to the solid force;
 *   - the solid gets the prestress GammaS, the reference-pressure prestress
 *     Gamma_p,S (Eq. 77), the rho s.H load and the -rho grad(phi) load;
 *   - rotation enters through the exact mass-lumped 3x3 Coriolis inverse after
 *     the mass division (Eq. 115/136).
 *
 * The auxiliary fluid vector field `w` of the theory (rho s = grad(chi) + w;
 * the paper calls it `u`, renamed here to avoid clashing with velocity) is owned
 * by this solver and saved with it. When gravity is disabled and Omega = 0 the
 * solver reproduces the ASI mechanical results.
 */
class GASISolver
{
public:
    // simulation type, 'F' forward, 'C' reconstruct the forward field, 'A' adjoint; set before initialize()
    char SIMU_TYPE = 'F';

    // configs, owned by the caller and shared by every solver of the run
    const SolverConfig *param_ = nullptr;

    // dimensionless time step and source time origin, taken from the sub-solvers
    Real dt_ = 0, t0_ = 0;

    // fluid, solid and gravity sub-solvers
    std::unique_ptr<AcousticSolver> acsol;
    std::unique_ptr<ElasticSolver> elsol;
    std::unique_ptr<GravitySolver> gravsol;

    // auxiliary fluid vector field w = rho s - grad(chi) and its time
    // derivatives, integrated by the shared NewmarkTimeScheme: w is its
    // displacement u, w_dot its velocity v, w_ddot its acceleration a. The
    // scheme owns the memory; the views below alias it in the (ndof_ac,NDIM)
    // shape the coupling kernels expect.
    std::unique_ptr<NewmarkTimeScheme> w_nk;

    // NDIM halo on the acoustic dof numbering, used to assemble w_rhs across
    // ranks before the lumped-mass divide. acsol->halo_ptr is ndim = 1, so it
    // cannot carry a vector field.
    std::unique_ptr<PhysicsHalo> w_halo_;

    // Checkpoint for w. The auxiliary field is a state variable of this solver,
    // not of acsol/elsol, so their checkpoints do not carry it and a backward run
    // would restart it from whatever is in memory. Mirrors
    // AcousticSolver::{write,read}_state: SUBSAMPLE dumps w every NT_SAMP steps,
    // CKPOINTING dumps w, w_dot, w_ddot and the warm start of the Poisson solve.
    // Null when gravity is off or no state is being saved.
    std::unique_ptr<WavefieldIO> w_wfio_;

    // save / restore w at step `it`, called alongside acsol's and elsol's
    void write_state(int it);
    void read_state(int it);

private:
    // open w_wfio_; called from initialize() once w exists
    void open_state_();

    // CKPOINTING counterparts, alongside AcousticSolver/ElasticSolver::write/read_checkpoint
    void write_checkpoint_();
    void read_checkpoint_();
    std::vector<std::pair<Real*,size_t>> checkpoint_blocks_() const;
public:
    View<Real,2> w, w_dot, w_ddot;
    // lumped mass inverse of the auxiliary field, shape(ndof_ac,NDIM)
    View<Real,2> w_massinv;
    // per-step scratch: accumulated right-hand side for the auxiliary force
    View<Real,2> w_rhs;
    // element-wise fluid vector q = grad(chi) + w = rho s, indexed by the
    // acoustic element, shape(nspec_ac,NDIM,N)
    View<Real,3> fluid_q_;

    GASISolver() = default;

    GASISolver(const Mesh *mesh_in,
               const MaterialDatabase *matdb_in,
               const SolverConfig &param_in);

    void build(const Mesh *mesh_in,
               const MaterialDatabase *matdb_in,
               const SolverConfig &param_in);

    void setup_sources_receivers(const SeisOBS &system) {
        acsol->setup_sources_receivers(system);
        elsol->setup_sources_receivers(system);
        t0_ = elsol->t0_;
    }

    void initialize();
    void finalize();
    void check_simu_parameters();

    // IO
    void write_snapshot(int it);
    void sync_snapshot();
    void write_seismograms(int it) const;
    void compute_seismograms(int it);

    void forward_simulation();

    // long-time checkpointing of a split run: one file holding the fluid's, the solid's
    // and this solver's own checkpoint blocks, see AcousticSolver::write_restart()
    void write_restart() const;
    void read_restart();
    void iterate_time(int it, bool interp_seismograms = false);

private:
    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;

    // dynamic potential gradient, element order (nspec_mesh, NDIM, N)
    View<Real,3> grad_phi_;
    // element-wise grad(p0), element order (nspec_mesh, NDIM, N)
    View<Real,3> grad_p0_;

    MemoryPool pool_;

    // assemble the dynamic Poisson source from s, chi and w, solve K_phi phi,
    // and fill grad_phi_
    void solve_dynamic_potential();

    void advance_step(int it); // coupled step it, with nothing recorded or saved
    void reconstruct_step_(int it);     // SIMU_TYPE 'C' without any stepping back
};

} // namespace WaveSem3D

#endif
