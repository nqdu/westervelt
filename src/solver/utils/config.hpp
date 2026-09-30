#ifndef _WAVESEM_SOLVER_CONFIG_H
#define _WAVESEM_SOLVER_CONFIG_H

#include "numerical.hpp"
#include <vector>
#include <string>

// SEM solver
namespace WaveSem3D {

enum class CheckpointOption {
    NONE = 0,       // no forward state is saved
    SUBSAMPLE = 1,  // dump the whole wavefield every NT_SAMP steps
    BACKWARD = 2,   // cache the abs field at the inner edge, replay the forward run backward
    CKPOINTING      // periodic checkpoints, not implemented yet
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
    char SIMU_TYPE = 'F'; // = F for forward, = B for backward = A for adjoint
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
    
    // functions
    void read();
    void compute_ntsamp();
    void check() const;
    void initialize();

    // Name of TIME_SCHEME, as spelled in simulation.time_scheme. Each forward
    // simulation prints this before its time loop.
    std::string time_scheme_name() const;

    Real get_stf_by_interp(Real t, const Real *__restrict wvlet) const;
};

} // end namespace WaveSem3D

#endif 