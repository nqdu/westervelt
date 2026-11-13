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
    // time steps and time interval, dt in physical units. Each solver keeps its own
    // dimensionless dt_ and the source time origin t0_.
    int nt;
    Real dt;

    // long runs split into consecutive jobs: this job's first step is global step
    // it_begin, and an F job with SAVE_RESTART dumps its final state, global step
    // it_begin + nt - 1, to OUTPUT_FILES/RESTART for the next one to load
    int it_begin = 0;
    bool SAVE_RESTART = false;

    // simulation parameters
    TimeSchemeOption TIME_SCHEME = TimeSchemeOption::NEWMARK;

    // if print STF 
    bool PRINT_STF = false;

    // seismograms
    bool SAVE_SEISMO_DISPL,SAVE_SEISMO_VELOC,SAVE_SEISMO_ACCEL;
    bool SAVE_SEISMO_STRAIN,SAVE_SEISMO_PRESSURE;
    int NT_SEISMO = 0;
    bool SEISMO_FORMAT_AS_H5; // "bin" or "h5"

    // source time functions (forward and adjoint) are kept on the device one chunk of
    // NT_STF steps at a time, source.nt_chunk; 0 or more than nt is the whole job
    int NT_STF = 0;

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

    // adjoint.boundary_kernels: an adjoint run also computes the interface kernels
    // (solid-solid, and fluid-solid for ASI), see src/adjoint
    bool BOUNDARY_KERNELS = false;

    // adjoint.reference_fields (GASI): "total" (default) differentiates the density
    // kernels through the reference fields g, H, p0 as well; "frozen" holds them
    // fixed (Elasto_Gravity.pdf Eq. 131 without delta g, delta H, delta p0)
    bool REFERENCE_FROZEN = false;

    // read config.yaml on rank 0, broadcast it, then check() it and fix NT_SAMP
    void read();

    // estimate NT_SAMP from the samples per period of kernel_f0, in physical units
    void compute_ntsamp();

    // sanity check for simulation parameters
    void check() const;

    // abort if SIMU_TYPE is unknown or cannot run with SAVE_STATE/TIME_SCHEME
    void check_simu_type(char SIMU_TYPE) const;

    // Name of TIME_SCHEME, as spelled in simulation.time_scheme. Each forward
    // simulation prints this before its time loop.
    std::string time_scheme_name() const;
};

} // end namespace WaveSem3D

#endif 