#include "solver/acoustic/AcousticSolver.hpp"
#include "solver/acoustic/seismogram_internal.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"

#include <fmt/base.h>

#include <chrono>
#include <stdexcept>

namespace WaveSem3D {

void AcousticSolver::exchange_send()
{
    View<Real,2> ddchi_vec(ddchi.data_handle(), ndof, 1);
    halo_ptr->async_send(ddchi_vec);
}

void AcousticSolver::exchange_recv()
{
    View<Real,2> ddchi_vec(ddchi.data_handle(), ndof, 1);
    halo_ptr->async_update(ddchi_vec);
}

void AcousticSolver::newmark_update(int iphase,Real dt)
{
    if(iphase == 0) {
        // first stage of newmark
        nk_ptr->update(0,dt);

        // park chi..n before ddchi is reused as the force accumulator: the g^p
        // recurrence of (7.15) still needs it at the end of this step. Empty, hence
        // skipped, unless the fluid attenuates
        if(ddchi_prev.size() > 0) {
            detail::deep_copy(ddchi_prev, ddchi, gpu::stream_compute);
        }

        // set force term to zero
        detail::fill(ddchi, 0, gpu::stream_compute);

        // apply dirichlet boundary conditions to displ
        View<Real,2> chi_2d(chi.data_handle(), ndof, 1);
        bc_ptr->apply_dirichlet(chi_2d, conn, 0);
    } 
    else {
        // second stage of newmark
        nk_ptr->update(1,dt);

        // apply dirichlet boundary conditions to veloc
        View<Real,2> dchi_2d(dchi.data_handle(), ndof, 1);
        bc_ptr->apply_dirichlet(dchi_2d, conn, 1);
    }

    // backward: the forces need the recorded chi on abs_inner, and no PML force
    // reaches those nodes, so their dchi/ddchi have to come from the record too
    if(SIMU_TYPE == 'C' && param.SAVE_STATE == CheckpointOption::BACKWARD) {
        this -> trans_abs_inner_field(true);
    }
}

/**
 * @brief LDDRK counterpart of newmark_update(), bracketing one stage's force evaluation
 *
 * iphase == 0 runs before the forces: the force scatter accumulates into ddchi (the
 * ddchi slot of y_rhs), so that slot has to start from zero. The PML/attenuation slots
 * are assigned rather than accumulated by their kernels, so they need no clearing.
 *
 * iphase == 1 runs after the forces: it completes y_rhs with the one slot the kernels
 * do not fill (d(chi)/dt = dchi), applies both phases of the 2N-storage recurrence,
 * then loads the boundary row of the time it reached and imposes its Dirichlet data.
 *
 * @param istage current LDDRK stage index
 * @param iphase 0 before the force evaluation, 1 after it (matching newmark_update();
 *               note RKTimeScheme::update() numbers its own two phases 1 and 2)
 * @param dt time step (negative for backward/adjoint stepping)
 */
void AcousticSolver::rk_update(int istage,int iphase,Real dt)
{
    if(iphase == 0) {
        detail::fill(ddchi, 0, gpu::stream_compute);
        return;
    }

    // d(chi)/dt = dchi: fill the first slot, the kernels filled the rest
    auto dchi_rhs = View<Real,1>(rk_ptr->y_rhs.data_handle(), ndof);
    detail::deep_copy(dchi_rhs, dchi, gpu::stream_compute);

    // 2N-storage recurrence: residual register first, then the solution
    rk_ptr->update(istage,1,dt);
    rk_ptr->update(istage,2,dt);

    // the solution moved, so load the boundary row at its new time and impose it
    bc_ptr->read();
    View<Real,2> chi_2d(chi.data_handle(), ndof, 1);
    View<Real,2> dchi_2d(dchi.data_handle(), ndof, 1);
    bc_ptr->apply_dirichlet(chi_2d, conn, 0);
    bc_ptr->apply_dirichlet(dchi_2d, conn, 1);
}

/**
 * @brief run step `it` of the simulation, as SIMU_TYPE and param.SAVE_STATE ask for
 *
 * Forward: advance, record and save. Reconstruction: BACKWARD steps back with -dt from
 * state f = nt-1-it to f-1, so the forces belong at t0 + (f-1)*dt. The other two modes
 * restore the field of forward step f, see reconstruct_step_().
 */
void AcousticSolver::iterate_time(int it, bool interp_seismograms)
{
    // NewmarkImplicit names the coupled TASI scheme of heat.pdf section 5, which
    // TASISolver owns. Running it through this explicit step would silently give
    // plain Newmark, so refuse rather than produce a plausible wrong answer.
    if(param.TIME_SCHEME == TimeSchemeOption::NEWMARK_IMPLICIT) {
        mpi::abort("AcousticSolver::iterate_time: simulation.time_scheme is "
                   "\"NewmarkImplicit\", which only xtasi can run.\n");
    }

    const bool backward = SIMU_TYPE == 'C' && param.SAVE_STATE == CheckpointOption::BACKWARD;
    if(SIMU_TYPE == 'C' && !backward) {
        this -> reconstruct_step_(it);
        return;
    }

    Real dt = param.dt;
    Real t = param.t0 + it * dt;
    if(backward) {
        t = param.t0 + (param.forward_step(it) - 1) * dt;
        dt = -dt;
        this -> read_state(it);
    }

    // a checkpoint is the state BEFORE the segment that starts at this step
    if(SIMU_TYPE == 'F' && param.SAVE_STATE == CheckpointOption::CKPOINTING &&
       it % param.NT_SAMP == 0) {
        this -> write_checkpoint();
    }

    this -> advance_step(dt, t);

    // update seismograms
    if(interp_seismograms && SIMU_TYPE == 'F') {
        this->compute_seismograms(it);
    }

    // save the forward state required by the backward/adjoint run
    if(SIMU_TYPE == 'F') {
        this->write_state(it);
    }
}

/**
 * @brief SIMU_TYPE 'C' for SUBSAMPLE (read) and CKPOINTING (replay on entering a segment)
 */
void AcousticSolver::reconstruct_step_(int it)
{
    if(param.SAVE_STATE == CheckpointOption::SUBSAMPLE) {
        this -> read_state(it);
        return;
    }

    const int f = param.forward_step(it);
    if(param.ckpt_enters_segment(f)) {
        this -> read_checkpoint();
        for(int s = param.ckpt_segment_first(f); s <= f; ++s) {
            this -> advance_step(param.dt, param.t0 + s * param.dt);
            this -> store_ckpt_row(param.ckpt_row(s));
        }
    }
    this -> load_ckpt_row(param.ckpt_row(f));
}

/**
 * @brief advance one time step, with either Newmark or the low-storage Runge-Kutta scheme
 *
 * Newmark runs as a single stage with its two update phases around the force
 * evaluation. LDDRK runs rk_ptr->nstages stages, each evaluating the right hand
 * side y_rhs = [dchi,ddchi,datt,dM,dN] at the stage node and handing it to
 * rk_update(). The PML/attenuation memory variables live inside y under RK, so the
 * kernels only write their time derivatives (see the is_rk branches in
 * kernels/acoustic*.cpp).
 */
void AcousticSolver::advance_step(Real dt, Real t)
{
    // timescheme
    const bool is_rk = (param.TIME_SCHEME == TimeSchemeOption::RK);
    int nstage = 1;
    if(is_rk) {
        nstage = rk_ptr->nstages;
    }

    // Time labelling: sample `it` of the seismograms is t0 + it*dt. Newmark reaches
    // that convention by cancelling two offsets -- it samples the source at t while
    // its predictor has already advanced the state to t + dt, then records the
    // result as sample it. So the state entering this step is labelled t - dt, and
    // rk, which is internally consistent, has to say so explicitly: basing its stage
    // nodes on t instead would put its samples one whole step ahead of newmark's.
    const Real t_rk = t - dt;

    for(int istage = 0; istage < nstage; istage ++) {
        // newmark takes the whole step at t; rk evaluates stage istage at its own node
        Real t_stage = is_rk ? t_rk + rk_ptr->gamma[istage] * dt : t;

        // newmark reads its row here, rk at the end of rk_update()
        if(!is_rk) {
            bc_ptr->read();
        }

        // newmark: first phase advances chi. rk: clear the accumulated rhs slot
        if(is_rk) {
            this -> rk_update(istage,0,dt);
        }
        else {
            this -> newmark_update(0,dt);
        }

        // compute internal forces at MPI boundaries and add source terms
        this -> compute_forces(t_stage, true);

        // send data for halo exchange
        this -> exchange_send();

        // compute internal forces at inner elements
        this -> compute_forces(t_stage, false);

        // receive data for halo exchange
        this -> exchange_recv();

        // apply inverse mass matrix
        this -> invert_mass_matrix();

        // newmark: second phase advances dchi. rk: advance the whole state vector
        if(is_rk) {
            this -> rk_update(istage,1,dt);
        }
        else {
            this -> newmark_update(1,dt);
        }
    }

    // damp the wavefield inside the sponge layer, if there is one. this is a
    // per-step multiplicative mask, so it belongs outside the stage loop: applying
    // it per rk stage would compound it nstages times per step
    this -> apply_sponge_taper();
}

/**
 * @brief forward simulation function, including time iteration and seismogram computation
 */
void AcousticSolver::forward_simulation()
{
    const int nt = param.nt;
    const int myrank = mpi::rank();
    auto start = std::chrono::steady_clock::now();

    if(myrank == 0) {
        fmt::print("\ntime scheme: {}, nt = {}, dt = {}\n",
                   param.time_scheme_name(), nt, param.dt);
    }

    for(int it = 0; it < nt; ++it) {
        // iterate_time dispatches on param.TIME_SCHEME internally
        this -> iterate_time(it, true);

        // write seismograms
        if(it == nt-1 || (it + 1) % param.NT_SEISMO == 0) {
            this -> write_seismograms(it);
        }

        // save snapshot
        if(param.SAVE_SNAPSHOT && ((it + 1)% param.NT_SNAP == 0 || it == nt-1)) {
            this -> write_snapshot(it);
        }

        if(it == 4 || (it + 1) % param.NT_CHECK == 0 || it == nt - 1) {
            auto end = std::chrono::steady_clock::now();
            if(myrank == 0) {
                float time_elapsed = std::chrono::duration<float>(end - start).count();
                time_elapsed /= static_cast<float>(it + 1);
                const Real progress = (nt > 1) ? (it * 100.0 / (nt - 1)) : 100.0;
                fmt::print("\nfinished {} out of {}: {:.2f}%\n", it + 1, nt, progress);
                fmt::print("average running time for each step is {} seconds\n", time_elapsed);
            }

            const Real maxnorm = this->check_stability();
            if(myrank == 0) {
                fmt::print("max norm pressure = {}\n", maxnorm);
            }
        }
    }
}

} // namespace WaveSem3D
