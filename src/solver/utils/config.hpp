#ifndef _WSEM_SOLVER_CONFIG_H
#define _WSEM_SOLVER_CONFIG_H

#include "numerical.hpp"
#include <vector>
#include <string>

// SEM solver
namespace WaveSem3D {

enum class CheckpointOption {
    NONE = 0,       // no forward state is saved
    SUBSAMPLE = 1,  // dump the wavefield at it = NT_SAMP-1, 2*NT_SAMP-1, ...
    BACKWARD = 2,   // cache the abs field at the inner edge, replay the forward run backward
    CKPOINTING      // save the state before every NT_SAMP-th step, re-simulate each segment
};

enum class TimeSchemeOption {
    NEWMARK = 1,      // explicit Newmark
    RK,               // low-storage Runge-Kutta
    NEWMARK_IMPLICIT, // not wired into the solvers yet
    CRANK_NICOLSON,   // heat solver only
    SIZE
};

struct SolverConfig
{
    // time steps and time interval
    int nt;
    Real dt,t0;

    // simulation parameters
    TimeSchemeOption TIME_SCHEME = TimeSchemeOption::NEWMARK;

    // if print STF 
    bool PRINT_STF = false;

    // seismograms
    bool SAVE_SEISMO_DISPL,SAVE_SEISMO_VELOC,SAVE_SEISMO_ACCEL;
    bool SAVE_SEISMO_STRAIN,SAVE_SEISMO_PRESSURE;
    int NT_SEISMO = 0;
    bool SEISMO_FORMAT_AS_H5; // "bin" or "h5"

    // check simulation
    int NT_CHECK = 100;

    // scale factor source
    Real SCALE_FORCE = 1.0;

    // ---- elasto-gravity (config.yaml [gravity], [simulation].rotation) ------
    // Self-gravity is off by default: with GRAVITY_ENABLED false and
    // OMEGA = 0 the solvers reproduce the original results.
    bool GRAVITY_ENABLED = false;
    Real GRAVITY_TOL = 1.0e-8;    // relative CG tolerance of the Poisson solve
    int GRAVITY_MAXITER = -1;     // CG cap; <= 0 means ndof (exact for a SPD system)
    std::string GRAVITY_FIXED_SURFACE = "fixed_gravity"; // Dirichlet far-field surface
    std::string GRAVITY_REFERENCE_FILE = "gravity_field"; // reference field base
    Real OMEGA[3] = {0.0, 0.0, 0.0}; // rotating-frame angular velocity, rad/s

    // snapshot
    bool SAVE_SNAPSHOT, SNAPSHOT_HIGH_RESOLUTION;
    bool SAVE_SNAP_AS_VTK;
    std::vector<std::string> SNAPSHOT_FIELDS;
    int NT_SNAP = 100;

    // how the forward state is saved for the adjoint/backward run
    CheckpointOption SAVE_STATE = CheckpointOption::NONE;
    int NT_SAMP = 0, SAMP_SPP = 0; // time invervals to save, samples per period;
    Real DUMP_F0 = 0.;
    std::string FWD_TMP_DIR; // directory to save temporary wavefield files

    // ---- reconstruction of the forward field, SIMU_TYPE 'C' ------------------
    // A 'C' run walks it = 0..nt-1 while the forward field goes back in time, so
    // reverse-walk step `it` stands for forward step f = forward_step(it).
    int forward_step(int it) const { return nt - 1 - it; }

    // SUBSAMPLE: is forward step f one of the saved samples?
    bool is_subsample_step(int f) const { return (f + 1) % NT_SAMP == 0; }

    // CKPOINTING: segment k runs forward steps k*NT_SAMP .. min((k+1)*NT_SAMP,nt)-1 from
    // the state saved just before its first step, f_{-1}. So there is one record per
    // segment, and the last segment is short when nt % NT_SAMP != 0.
    int ckpt_segment_first(int f) const { return f / NT_SAMP * NT_SAMP; }
    bool ckpt_enters_segment(int f) const { return f == nt - 1 || (f + 1) % NT_SAMP == 0; }
    int ckpt_row(int f) const { return f % NT_SAMP; }

    // nstep to open a CKPOINTING file with: WavefieldIO keeps floor(nstep/NT_SAMP)
    // records and a short last segment still needs one
    int ckpt_file_nstep() const { return (nt + NT_SAMP - 1) / NT_SAMP * NT_SAMP; }

    // Time weight of reverse-walk step `it` in int f f^dagger dt: NT_SAMP*dt at a
    // SUBSAMPLE sample and 0 between samples, where nothing should be accumulated;
    // dt for the modes that restore the field at every step.
    Real state_weight(int it) const {
        if(SAVE_STATE != CheckpointOption::SUBSAMPLE) return dt;
        return is_subsample_step(forward_step(it)) ? NT_SAMP * dt : Real(0);
    }

    // functions
    void read();
    void compute_ntsamp();
    void check() const;
    void initialize();

    // abort if SIMU_TYPE is unknown or cannot run with SAVE_STATE/TIME_SCHEME
    void check_simu_type(char SIMU_TYPE) const;

    // Name of TIME_SCHEME, as spelled in simulation.time_scheme. Each forward
    // simulation prints this before its time loop.
    std::string time_scheme_name() const;
};

} // end namespace WaveSem3D

#endif 