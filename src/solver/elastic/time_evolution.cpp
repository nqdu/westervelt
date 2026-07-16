#include "solver/elastic/ElasticSolver.hpp"
#include "share/gpu/gpu.hpp"
#include <fmt/core.h>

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
iterate_time(int it,bool interp_seismograms)
{
    // some parameters
    Real dt = param.dt, t = param.t0 + it * dt;
    char SIMU_TYPE = param.SIMU_TYPE;
    const bool backward = SIMU_TYPE == 'B';
    if(backward) {
        dt = -dt;
        t = param.t0 + (param.nt - it) * dt;
    }

    // read subsampled wavefield from disk for backward simulation
    if(param.SAVE_FWD && SIMU_TYPE == 'B') {
        if((it + 1) % param.NT_SAMP == 0) {
            this -> read_subsample_field(it);

            // compute strain for backward simulation, since we don't compute forces in PML for backward simulation, we need to compute strain here to update the memory variables in PML
            this -> compute_strain();
        }

        // for backward simulation, we need to read the wavefield from disk and overwrite the current wavefield, so we don't need to compute forces and update the wavefield
        return; 
    }
    
    // copy PML field back to wavefield for force computation
    if(param.SAVE_ABS_FIELD && SIMU_TYPE == 'B') {
        this -> trans_abs_inner_field(it,backward);
    }

    // load boundary conditions for this time step
    bc_ptr->read();

    // first stage of newmark
    nk_ptr -> update(0,dt);

    // apply fixed and dirichlet boundary conditions
    bc_ptr->apply_dirichlet(it,displ,conn,0);
    bc_ptr->apply_fixed(it,displ,conn);

    // compute internal forces at MPI boundaries and add source terms
    this -> compute_forces(t,true);

    // apply neumann boundary conditions, as an surface integral 
    bc_ptr->apply_neumann(it,accel,conn);

    // apply discontinuity boundary conditions, as an surface integral
    bc_ptr->apply_discontinuity_force(it,mat_solid_->d_xrho, accel, conn);

    // send data for halo exchange
    this -> exchange_send();

    // compute internal forces at inner elements
    this -> compute_forces(t,false);

    // sync data at MPI boundaries
    this -> exchange_recv();

    // apply inverse mass matrix
    this -> invert_mass_matrix();

    // fixed and dirichlet boundary conditions for acceleration
    bc_ptr->apply_dirichlet(it,accel,conn,2);
    bc_ptr->apply_fixed(it,accel,conn);

    // second stage of newmark
    nk_ptr->update(1,dt);

    // apply fixed and dirichlet boundary conditions
    bc_ptr->apply_dirichlet(it,veloc,conn,1);
    bc_ptr->apply_fixed(it,veloc,conn);

    // update seismograms
    if(interp_seismograms && SIMU_TYPE == 'F') {
        this -> compute_seismograms(it);
    }

    // cache PML field for backward reconstruction
    if(param.SAVE_ABS_FIELD && SIMU_TYPE == 'F') {
        this -> trans_abs_inner_field(it,false);
    }

    // write subsampled wavefield to disk
    if(param.SAVE_FWD && ((it + 1) % param.NT_SAMP == 0) && SIMU_TYPE == 'F') {
        this -> write_subsample_field(it);
    }

}


void ElasticSolver::
iterate_time_rk(int it,bool interp_seismograms)
{
    // some parameters
    Real dt = param.dt;
    Real t0 = param.t0 + it  * dt;
    const char SIMU_TYPE = param.SIMU_TYPE;
    bool backward = SIMU_TYPE == 'B';
    if(backward) {
        dt = -dt;
        t0 = param.t0 + (param.nt - it) * dt;
    }
    int nstage = rk_ptr->nstages;

    // loop each stage
    for(int istage = 0; istage < nstage; istage ++) {
        Real t = t0 + rk_ptr->gamma[istage] * dt; 

        // set zero
        detail::memset(accel, 0,gpu::stream_compute);
        detail::memset(rk_ptr->dy, 0, gpu::stream_compute);

        // apply stiff matrix and add source terms to accel
        // first only update accel on outer elements
        this -> compute_forces(t,true);

        // send accel on contact points to buffer
        this -> exchange_send();
        
        // update accel on inner elements
        this -> compute_forces(t,false);

        // update accel on contact points
        this -> exchange_recv();

        // apply inverse mass matrix and update rk variables for this stage, also update PML and attenuation memory variables
        this -> invert_mass_matrix();

        // copy dy = [veloc,accel,]
        auto veloc_dy = View<Real,2>(rk_ptr->dy.data_handle(),ndof,constants::NDIM);
        auto accel_dy = View<Real,2>(rk_ptr->dy.data_handle() + accel.size(),ndof,constants::NDIM);
        detail::deep_copy(veloc, veloc_dy, gpu::stream_compute);
        detail::deep_copy(accel, accel_dy, gpu::stream_compute);

        // rk scheme
        rk_ptr -> update(istage,1,dt);
        rk_ptr -> update(istage,2,dt);
    }

    // update seismograms
    if(interp_seismograms && SIMU_TYPE == 'F') {
        this -> compute_seismograms(it);
    }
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
    // const bool SAVE_FWD = param.SAVE_FWD;

    // now iterate to solve wave equation
    for(int it = 0; it < nt; it++) {        // save snapshot

        // run simulation 
        if(param.TIME_SCHEME == 1) {
            this-> iterate_time(it,true);
        }
        else {
            this -> iterate_time_rk(it,true);
        }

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