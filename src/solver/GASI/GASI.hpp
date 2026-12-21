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
 * elasto-gravity coupling of Elasto_Gravity.pdf (2026-11-11) to the ASI
 * mechanical scheme:
 *
 *   - reference fields phi0, g (nodal), H and p0 come from the GravitySolver
 *     reference stage (xfwd_grav0 -> read_reference());
 *   - the fluid potential is the Eulerian-pressure one, chi_ddot = -p_E
 *     (Eq. 64), so the acoustic chi_ddot keeps its meaning only up to q.g;
 *   - every step solves the quasi-static perturbation potential
 *     K_phi phi = C_phi_s s + C_phi_chi chi + C_phi_u u (Eq. 163);
 *   - the solid gets Gamma_p,S, rho s.H, -rho grad(phi) and, on Sigma_FS,
 *     the traction chi_ddot n - rho_F (n.s) g (Eq. 104);
 *   - rotation enters through the mass-lumped 3x3 Coriolis inverse (Eq. 171).
 *
 * The auxiliary fluid vector `w` (the paper's u, rho s = grad(chi) + u) is
 * ELEMENT-LOCAL: its equation (85)/(92) has no spatial derivative of u, so it is
 * updated node by node in each fluid element, with no assembly and no halo.
 * The model may not have a density jump inside the fluid or a fluid surface on
 * the vacuum: both need duplicated chi traces (Eqs. 72, 165), which are not
 * implemented, so initialize() rejects them. When gravity is disabled the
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

    // auxiliary fluid vector field u = rho s - grad(chi), ELEMENT-LOCAL, and
    // its time derivatives, integrated by the shared NewmarkTimeScheme: w is its
    // displacement u, w_dot its velocity v, w_ddot its acceleration a. The
    // scheme owns the memory; the views below alias it in the
    // (nspec_ac,NDIM,N) shape of the other fluid element arrays.
    std::unique_ptr<NewmarkTimeScheme> w_nk;

    // Checkpoint for w. The auxiliary field is a state variable of this solver,
    // not of acsol/elsol, so their checkpoints do not carry it and a backward run
    // would restart it from whatever is in memory. Mirrors
    // AcousticSolver::{write,read}_state: SUBSAMPLE dumps w every NT_SAMP steps,
    // CKPOINTING dumps w, w_dot, w_ddot and the warm start of the Poisson solve.
    // Null when gravity is off or no state is being saved.
    std::unique_ptr<WavefieldIO> w_wfio_;

    // w of every step of the segment a CKPOINTING replay has just run,
    // shape(NT_SAMP, w.size()), like the sub-solvers' buf_ckpt; empty when
    // w_wfio_ is null
    View<Real,2> w_ckpt_;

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
    View<Real,3> w, w_dot, w_ddot;   // shape(nspec_ac,NDIM,N)
    // element-wise fluid vector q = grad(chi) + w = rho s, indexed by the
    // acoustic element, shape(nspec_ac,NDIM,N)
    View<Real,3> fluid_q_;
    // fluid coefficients of Eqs. (98)-(99): kg_ = kappa^-1 g and
    // A_ = grad(ln rho) - rho kg_, shape(nspec_ac,NDIM,N)
    View<Real,3> kg_, A_;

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
        seis_ = &system;
    }

    void initialize();
    void finalize();
    void check_simu_parameters();

    // IO
    void write_snapshot(int it);
    void sync_snapshot();
    void write_seismograms(int it) const;
    void compute_seismograms(int it);

    void run();

    // restart file of a split run: one file holding the fluid's, the solid's
    // and this solver's own checkpoint blocks, see AcousticSolver::write_restart()
    void write_restart() const;
    void read_restart();
    void iterate_time(int it, bool interp_seismograms = false);

    // solve the dynamic potential for the current state (a restored sample of a
    // 'C' run carries none), and its element-wise gradient: phi for 'F'/'C', the
    // adjoint psi~ = 4 pi G psi for 'A'; shape(nspec_mesh,NDIM,N)
    void refresh_potential() { this->solve_dynamic_potential(); }
    View<const Real,3> grad_phi() const { return grad_phi_; }
    // 'A' with gravity: the pressure residual of every local fluid receiver at the
    // last adjoint step, a row of adj_r_ (device memory under GPU_MODE)
    View<const Real,1> adjoint_pressure_residual() const {
        if(adj_r_.size() == 0) return View<const Real,1>();
        return View<const Real,1>(adj_r_.data_handle() + (size_t)adj_it_ * adj_r_.extent(1),
                                  (size_t)acsol->nrecvs);
    }

private:
    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;

    // dynamic potential gradient, element order (nspec_mesh, NDIM, N)
    View<Real,3> grad_phi_;
    // element-wise grad(p0), element order (nspec_mesh, NDIM, N)
    View<Real,3> grad_p0_;

    // fluid receivers: the element fields q.g (nspec_ac,1,N) and u/rho
    // (nspec_ac,NDIM,N), and their samples at the receivers in the layout of
    // acsol->seismo_p / seismo_d, (nt_seismo,nrecvs,1) and (nt_seismo,nrecvs,NDIM)
    View<Real,3> obs_qg_, obs_urho_;
    View<Real,3> seis_qg_, seis_u_;

    MemoryPool pool_;

    const SeisOBS *seis_ = nullptr;

    // SIMU_TYPE 'A' with gravity: the pressure residual r of every local fluid
    // receiver, reversed in time and in solver units, shape(nrecvs_ac, nt), host
    // (see read_adjoint_pressure_()); the same values time-major, so that a step's
    // residuals are one contiguous row, shape(nt, max(nrecvs_ac,1)), device under
    // GPU_MODE; and the adjoint step whose row the kernels read
    View<Real,2> h_adj_r_;
    View<Real,2> adj_r_;
    int adj_it_ = 0;
    // a zero auxiliary field, for the adjoint Poisson source rho_F mu
    View<Real,3> zero_aux_;

    // assemble the dynamic Poisson source and solve K_phi phi into grad_phi_:
    // forward from s and q = grad(chi) + u; SIMU_TYPE 'A' from the adjoint
    // lam and rho_F mu (Eq. 172), so grad_phi_ is then 4 pi G grad(psi)
    void solve_dynamic_potential();

    // the reversed continuous adjoint step, Eqs. (172)-(174)
    void advance_adjoint_step_(int it);

    // r of the Lagrangian-pressure receivers (BXR next to BXP, misfit.py)
    void read_adjoint_pressure_();

    // abort unless the fluid has no internal density jump and no surface on the
    // vacuum (Elasto_Gravity.pdf Eqs. 72-73: those need duplicated chi traces)
    void check_fluid_model_() const;

    // fluid coefficients kg_, A_ (Eqs. 98-99) and the receiver scratch
    void setup_fluid_gravity_();

    void advance_step(int it); // coupled step it, with nothing recorded or saved
    void reconstruct_step_(int it);     // SIMU_TYPE 'C' without any stepping back
};

} // namespace WaveSem3D

#endif
