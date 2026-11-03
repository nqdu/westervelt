#include "solver/elastic/ElasticSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/utils.hpp"

#include <fmt/base.h>

namespace WaveSem3D
{

void ElasticSolver::
exchange_send()
{
    halo_ptr->async_send(accel);
}

void ElasticSolver::
exchange_recv()
{
    halo_ptr->async_update(accel);
}

void ElasticSolver::
newmark_update(int iphase,Real dt)
{
    if(iphase == 0) {
        // first stage of newmark
        nk_ptr->update(0,dt);

        // set acceleration to 0 for the next stage, since the force calculation will accumulate into it
        detail::fill(accel, 0, gpu::stream_compute);

        // apply dirichlet boundary conditions to displ
        bc_ptr->apply_dirichlet(displ,conn,0);
    } 
    else {
        // second stage of newmark
        nk_ptr->update(1,dt);

        // apply dirichlet boundary conditions to velocity
        bc_ptr->apply_dirichlet(veloc,conn,1);
    }

    // backward: the forces need the recorded displ on abs_inner, and no PML force
    // reaches those nodes, so their veloc/accel have to come from the record too
    if(SIMU_TYPE == 'C' && param.SAVE_STATE == CheckpointOption::BACKWARD) {
        this -> trans_abs_inner_field(true);
    }
}


/**
 * @brief LDDRK counterpart of newmark_update(), bracketing one stage's force evaluation
 *
 * iphase == 0 runs before the forces: the force scatter accumulates into accel (the
 * a slot of y_rhs), so that slot has to start from zero. The PML/attenuation slots
 * are assigned rather than accumulated by their kernels, so they need no clearing.
 *
 * iphase == 1 runs after the forces: it completes y_rhs with the one slot the kernels
 * do not fill (d(displ)/dt = veloc), applies both phases of the 2N-storage recurrence,
 * then loads the boundary row of the time it reached and imposes its Dirichlet data.
 *
 * @param istage current LDDRK stage index
 * @param iphase 0 before the force evaluation, 1 after it (matching newmark_update();
 *               note RKTimeScheme::update() numbers its own two phases 1 and 2)
 * @param dt time step (negative for backward/adjoint stepping)
 */
void ElasticSolver::
rk_update(int istage,int iphase,Real dt)
{
    if(iphase == 0) {
        detail::fill(accel, 0, gpu::stream_compute);
        return;
    }

    // d(displ)/dt = veloc: fill the v slot, the kernels filled the rest
    auto veloc_rhs = View<Real,2>(rk_ptr->y_rhs.data_handle(),ndof,constants::NDIM);
    detail::deep_copy(veloc_rhs, veloc, gpu::stream_compute);

    // 2N-storage recurrence: residual register first, then the solution
    rk_ptr->update(istage,1,dt);
    rk_ptr->update(istage,2,dt);

    // the solution moved, so load the boundary row at its new time and impose it
    bc_ptr->read();
    bc_ptr->apply_dirichlet(displ,conn,0);
    bc_ptr->apply_dirichlet(veloc,conn,1);
}

/**
 * @brief run step `it` of the simulation, as SIMU_TYPE and param.SAVE_STATE ask for
 *
 * Forward: advance, record and save. Reconstruction: BACKWARD steps back with -dt from
 * state f = nt-1-it to f-1, so the forces belong at t0 + (f-1)*dt. The other two modes
 * restore the field of forward step f, see reconstruct_step_().
 */
void ElasticSolver::
iterate_time(int it,bool interp_seismograms)
{
    // NewmarkImplicit names the coupled TASI scheme of heat.pdf section 5, which
    // TASISolver owns. Running it through this explicit step would silently give
    // plain Newmark, so refuse rather than produce a plausible wrong answer.
    if(param.TIME_SCHEME == TimeSchemeOption::NEWMARK_IMPLICIT) {
        mpi::abort("ElasticSolver::iterate_time: simulation.time_scheme is "
                   "\"NewmarkImplicit\", which only xtasi can run.\n");
    }

    const bool backward = SIMU_TYPE == 'C' && param.SAVE_STATE == CheckpointOption::BACKWARD;
    if(SIMU_TYPE == 'C' && !backward) {
        this -> reconstruct_step_(it);
        return;
    }

    // some parameters
    Real dt = param.dt, t = param.t0 + it * dt;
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
        this -> compute_seismograms(it);
    }

    // save the forward state required by the backward/adjoint run
    if(SIMU_TYPE == 'F') {
        this -> write_state(it);
    }

}

/**
 * @brief SIMU_TYPE 'C' for SUBSAMPLE (read) and CKPOINTING (replay on entering a segment)
 */
void ElasticSolver::
reconstruct_step_(int it)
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
 * @brief advance the wavefield one step of size dt (negative to replay backward),
 *        with nothing recorded or saved
 */
void ElasticSolver::
advance_step(Real dt, Real t)
{
    // timescheme
    bool is_rk = (param.TIME_SCHEME == TimeSchemeOption::RK);
    int nstages = 1;
    if(is_rk) {
        nstages = rk_ptr->nstages;
    }

    // Time labelling: sample `it` of the seismograms is t0 + it*dt. Newmark reaches
    // that convention by cancelling two offsets -- it samples the source at t while
    // its predictor has already advanced the state to t + dt, then records the
    // result as sample it. So the state entering this step is labelled t - dt, and
    // rk, which is internally consistent, has to say so explicitly: basing its stage
    // nodes on t instead would put its samples one whole step ahead of newmark's.
    const Real t_rk = t - dt;

    for(int istage = 0; istage < nstages; istage ++) {
        // newmark takes the whole step at t; rk evaluates stage istage at its own node
        Real t_stage = is_rk ? t_rk + rk_ptr->gamma[istage] * dt : t;

        // newmark reads its row here, rk at the end of rk_update()
        if(!is_rk) {
            bc_ptr->read();
        }

        // newmark: first phase advances displ. rk: clear the accumulated rhs slot
        if(is_rk) {
            this -> rk_update(istage,0,dt);
        }
        else {
            this -> newmark_update(0,dt);
        }

        // compute internal forces at MPI boundaries and add source terms
        this -> compute_forces(t_stage,true);

        // send data for halo exchange
        this -> exchange_send();

        // compute internal forces at inner elements
        this -> compute_forces(t_stage,false);

        // sync data at MPI boundaries
        this -> exchange_recv();

        // apply inverse mass matrix
        this -> invert_mass_matrix();

        // newmark: second phase advances veloc. rk: advance the whole state vector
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
void ElasticSolver::
forward_simulation()
{
    const int nt = param.nt;
    int myrank = mpi::rank();
    auto start = std::chrono::steady_clock::now();

    if(myrank == 0) {
        fmt::print("\ntime scheme: {}, nt = {}, dt = {}\n",
                   param.time_scheme_name(), nt, param.dt);
    }

    // now iterate to solve wave equation
    for(int it = 0; it < nt; it++) {        // save snapshot

        // run simulation (iterate_time dispatches on param.TIME_SCHEME internally)
        this -> iterate_time(it,true);

        // write seismograms
        if(it == nt-1 || (it + 1) % param.NT_SEISMO == 0) {
            this -> write_seismograms(it);
        }

        // save snapshot
        if(param.SAVE_SNAPSHOT && ((it + 1)% param.NT_SNAP == 0 || it == nt-1)) {
            this -> write_snapshot(it);
        }

        // check stability and print info
        if(it == 4 || (it + 1)% param.NT_CHECK == 0 || it == nt-1){
            auto end = std::chrono::steady_clock::now();
            if(myrank == 0){
                float time_elapsed = std::chrono::duration<float>(end-start).count();
                time_elapsed /= (it + 1);
                fmt::print("\nfinished {} out of {}: {:.2f}%\n", it + 1, nt , it * 100. / (nt-1));
                fmt::print("average running time for each step is {} seconds\n", time_elapsed);
            }
            Real maxnorm = this -> check_stability();

            // print 
            if(myrank == 0) {
                fmt::print("max norm displacement = {}\n", maxnorm);
            }
        }
    }
}

} // namespace WaveSem3D