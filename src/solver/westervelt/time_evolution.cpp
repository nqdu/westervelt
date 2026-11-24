#include "solver/westervelt/WesterveltSolver.hpp"
#include "kernels/westervelt.hpp"
#include "kernels/utils.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/format.h>

#include <chrono>

namespace WaveSem3D
{

/**
 * @brief Pddot from the assembled force, Westervelt.pdf (47)-(50) per node, then what the
 *        acoustic solver does after its mass inverse
 *
 * Aborts (this rank, which takes the run down) when the nonlinear mass margin (26)
 * or the Jacobian b + 2 a A = sqrt(Delta_i) of (50) is lost at any node: past that
 * point the Newmark root does not exist or is not the physical branch, i.e. the wave
 * has steepened into a shock the mesh cannot carry, or the amplitude is beyond the
 * model.
 */
void WesterveltSolver::solve_acceleration_(int it)
{
    const bool is_rk = param_->TIME_SCHEME == TimeSchemeOption::RK;
    int nbad = 0;
    if(SIMU_TYPE == 'A') {
        // Westervelt.pdf (60)-(61): lambda.. = r / (M_eff - 2 D_beta p(tau - t)), the
        // linear solve with the forward pressure of this sample; the RK formula with a
        // zero velocity is exactly that quotient (and r * rmassinv where D_beta = 0)
        if(fwd_ == nullptr) {
            mpi::abort("WesterveltSolver: an 'A' run needs set_forward() to its reconstruction\n");
        }
        nbad = kernels::westervelt_solve_accel(
            acsol->ddchi, acsol->rmassinv, d_nl_, fwd_->acsol->chi, zero_,
            dt_, true, nfail_, gpu::GPU_MODE);
    }
    else {
        nbad = kernels::westervelt_solve_accel(
            acsol->ddchi, acsol->rmassinv, d_nl_, acsol->chi, acsol->dchi,
            dt_, is_rk, nfail_, gpu::GPU_MODE);
    }

    if(nbad > 0) {
        const Real pmax = kernels::get_field_abs_max(
            View<const Real,1>(acsol->chi.data_handle(), acsol->chi.size()), gpu::GPU_MODE);
        mpi::abort_rank(mpi::rank(), fmt::format(
            "xwestervelt: step {} (global {}): the nonlinear mass of Westervelt.pdf (26) "
            "kappa_U^-1 - 2 beta p / kappa0^2, or the Jacobian sqrt(Delta) of the Newmark step (50), is "
            "not positive at {} node(s) of rank {}; max |p| on this rank = {:g} (physical). "
            "The amplitude is too large for the model, or the wave has shocked: reduce the "
            "source, refine the mesh or add loss.\n",
            it, param_->it_begin + it, nbad, mpi::rank(), pmax * scale_pressure_));
    }

    acsol->complete_acceleration();
}

/**
 * @brief one step, AcousticSolver::advance_step() with the mass inverse replaced
 *
 * Newmark (beta_N = 0, gamma_N = 1/2): phase 0 predicts P_{n+1} and Pdot^pr, the
 * forces give r = F - K P_{n+1} - H_n (compute_att_force_ac is H_n, the c2 part of
 * the memory term is in M_eff), the nodal solve gives Pddot_{n+1}, phase 1 corrects
 * Pdot. RK: every stage the same, with the algebraic Pddot of the stage state.
 */
void WesterveltSolver::advance_step(int it)
{
    AcousticSolver &ac = *acsol;
    const Real dt = dt_;
    const Real t = t0_ + (param_->it_begin + it) * dt_;

    if(it % param_->NT_STF == 0 && it >= param_->NT_STF) {
        ac.stf_window(it);
    }

    const bool is_rk = (param_->TIME_SCHEME == TimeSchemeOption::RK);
    const int nstage = is_rk ? ac.rk_ptr->nstages : 1;
    const Real t_rk = t - dt;   // see AcousticSolver::advance_step()

    for(int istage = 0; istage < nstage; istage ++) {
        Real t_stage = t;
        if(is_rk && istage + 1 < nstage) {
            t_stage = t_rk + ac.rk_ptr->gamma[istage + 1] * dt;
        }

        ac.bc_ptr->read();
        if(is_rk) ac.rk_update(istage, 0, dt);
        else      ac.newmark_update(0, dt);

        ac.compute_forces(t_stage, true);
        ac.exchange_send();
        ac.compute_forces(t_stage, false);
        ac.exchange_recv();

        this -> solve_acceleration_(it);

        if(is_rk) ac.rk_update(istage, 1, dt);
        else      ac.newmark_update(1, dt);
    }

    ac.apply_sponge_taper();
}

/**
 * @brief step `it` as SIMU_TYPE asks: forward (saving what the adjoint needs),
 *        reconstruction, or adjoint
 */
void WesterveltSolver::iterate_time(int it, bool interp_seismograms)
{
    if(SIMU_TYPE == 'C') {
        this -> reconstruct_step_(it);
        return;
    }

    const SolverConfig &param = *param_;
    // a checkpoint is the state BEFORE the segment that starts at this step
    if(SIMU_TYPE == 'F' && param.SAVE_STATE == CheckpointOption::CKPOINTING &&
       it % param.NT_SAMP == 0) {
        acsol -> write_checkpoint();
    }

    this -> advance_step(it);

    if(interp_seismograms && SIMU_TYPE == 'F') {
        this -> compute_seismograms(it);
    }
    if(SIMU_TYPE == 'F') {
        acsol -> write_state(it);
    }
}

/**
 * @brief SIMU_TYPE 'C': forward sample f = nt-1-it into chi (and chi..)
 *
 * SUBSAMPLE reads the saved [p, p..] every NT_SAMP steps (AcousticSolver::read_state).
 * CKPOINTING replays a segment from its checkpoint with THIS class's nonlinear step
 * on reaching its last sample, and keeps [p, p..] of every replayed step, as
 * ASISolver::reconstruct_step_() does for the coupled step.
 */
void WesterveltSolver::reconstruct_step_(int it)
{
    const SolverConfig &param = *param_;
    if(param.SAVE_STATE == CheckpointOption::SUBSAMPLE) {
        acsol -> read_state(it);
        return;
    }

    const int f = param.nt - 1 - it;
    if(f == param.nt - 1 || (f + 1) % param.NT_SAMP == 0) {
        acsol -> read_checkpoint();
        // segment 0 starts at window 0, which later segments have replaced
        if(f < param.NT_SAMP) acsol -> stf_window(0);
        // the boundary files restart at the segment's first step
        acsol -> bc_ptr->seek(f / param.NT_SAMP * param.NT_SAMP);
        for(int s = f / param.NT_SAMP * param.NT_SAMP; s <= f; ++s) {
            this -> advance_step(s);
            acsol -> store_ckpt_row(s % param.NT_SAMP);
        }
    }
    acsol -> load_ckpt_row(f % param.NT_SAMP);
}

Real WesterveltSolver::check_stability() const
{
    const Real m = kernels::get_field_abs_max(
        View<const Real,1>(acsol->chi.data_handle(), acsol->chi.size()), gpu::GPU_MODE);
    Real mg = 0;
    mpi::allreduce(&m, &mg, 1, MPI_MAX);
    return mg * scale_pressure_;
}

void WesterveltSolver::run()
{
    const SolverConfig &param = *param_;
    const int nt = param.nt;
    const int myrank = mpi::rank();
    auto start = std::chrono::steady_clock::now();

    if(myrank == 0) {
        fmt::print("\ntime scheme: {}, nt = {}, dt = {}\n",
                   param.time_scheme_name(), nt, param.dt);
    }

    if(SIMU_TYPE == 'F' && param.it_begin > 0) {
        this -> read_restart();
    }

    for(int it = 0; it < nt; ++it) {
        this -> iterate_time(it, true);

        if(it == nt - 1 || (it + 1) % param.NT_SEISMO == 0) {
            this -> write_seismograms(it);
        }
        if(param.SAVE_SNAPSHOT && ((it + 1) % param.NT_SNAP == 0 || it == nt - 1)) {
            this -> write_snapshot(it);
        }

        if(it == 4 || (it + 1) % param.NT_CHECK == 0 || it == nt - 1) {
            auto end = std::chrono::steady_clock::now();
            const Real pmax = this -> check_stability();
            if(myrank == 0) {
                float elapsed = std::chrono::duration<float>(end - start).count() / (it + 1);
                const Real progress = (nt > 1) ? (it * 100.0 / (nt - 1)) : 100.0;
                fmt::print("\nfinished {} out of {}: {:.2f}%\n", it + 1, nt, progress);
                fmt::print("average running time for each step is {} seconds\n", elapsed);
                fmt::print("max norm pressure = {}\n", pmax);
            }
            if(!std::isfinite(pmax)) {
                mpi::abort(fmt::format("xwestervelt: the pressure is not finite at step {}\n", it));
            }
        }
    }

    if(SIMU_TYPE == 'F' && param.SAVE_RESTART) {
        this -> write_restart();
    }
}

void WesterveltSolver::finalize()
{
    acsol -> finalize();
}

} // namespace WaveSem3D
