#include "solver/multiphy/FSI.hpp"

#include "kernels/coupling_impl.hpp"

namespace WaveSem3D
{

void FSISolver::iterate_time(int it,bool interp_seismograms)
{
    // some parameters
    const auto &param = fluid_solver_->param;
    Real dt = param.dt, t = param.t0 + it * dt;
    const bool backward = param.SIMU_TYPE == 'B';
    if(backward) {
        dt = -dt;
        t = param.t0 + (param.nt - it) * dt;
    }
    const char SIMU_TYPE = param.SIMU_TYPE;

    // read subsampled wavefield from disk for backward simulation
    if(param.SAVE_FWD && SIMU_TYPE == 'B') {
        if((it + 1) % param.NT_SAMP == 0) {

            // read subsampled wavefield for both fluid and solid solvers
            fluid_solver_ -> read_subsample_field(it);
            solid_solver_ -> read_subsample_field(it);

            // compute strain for backward simulation, since we don't compute forces in PML for backward simulation, we need to compute strain here to update the memory variables in PML
            solid_solver_ -> compute_strain();
            fluid_solver_-> compute_displ();
        }

        // for backward simulation, we need to read the wavefield from disk and overwrite the current wavefield, so we don't need to compute forces and update the wavefield
        return; 
    }

    // read bcs
    fluid_solver_->bc_ptr->read();
    solid_solver_->bc_ptr->read();

    // newmark update
    fluid_solver_->newmark_update(0);
    solid_solver_->newmark_update(0);

    // compute internal forces on fluid
    fluid_solver_-> compute_forces(t,true);

    // add coupling terms if required 
    // not implemented yet, but we can add it here if needed
    // add_coupling_el2ac();

    // send data for halo exchange
    fluid_solver_->exchange_send();

    // compute internal forces on solid
    solid_solver_-> compute_forces(t,true);

    // compute internal forces on fluid for inner elements
    fluid_solver_-> compute_forces(t,false);

    // receive data for halo exchange
    fluid_solver_->exchange_recv();

    // update fluid forces
    fluid_solver_->invert_mass_matrix();

    // now I have updated ddchi, I can update the coupling terms if needed
    // not implemented yet, but we can add it here if needed
    // add_coupling_ac2el();

    // update solid forces
    solid_solver_->exchange_send();
    solid_solver_->compute_forces(t,false);
    solid_solver_->exchange_recv();

    // apply inverse mass matrix for solid
    solid_solver_->invert_mass_matrix();

    // newmark update for both fluid and solid solvers
    fluid_solver_->newmark_update(1);
    solid_solver_->newmark_update(1);


    // update seismograms
    if(interp_seismograms && SIMU_TYPE == 'F') {
        fluid_solver_ -> compute_seismograms(it);
        solid_solver_ -> compute_seismograms(it);
    }

    // write subsampled wavefield to disk
    if(param.SAVE_FWD && ((it + 1) % param.NT_SAMP == 0) && SIMU_TYPE == 'F') {
        fluid_solver_ -> write_subsample_field(it);
        solid_solver_ -> write_subsample_field(it);
    }

}
    
} // namespace WaveSem3D
