#ifndef _WAVESEM_SOLVER_CONFIG_H
#define _WAVESEM_SOLVER_CONFIG_H

#include "numerical.hpp"
#include <vector>
#include <string>

// SEM solver
namespace WaveSem3D {

struct SolverConfig
{
    // time steps and time interval
    int nt;
    Real dt,t0;

    // simulation parameters
    char SIMU_TYPE = 'F'; // = F for forward, = B for backward = A for adjoint
    bool SAVE_ABS_FIELD = false; // if cache ABS field at the inner edge
    int TIME_SCHEME; // 1: Newmark, 2: RK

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
    
    // snapshot
    bool SAVE_SNAPSHOT, SNAPSHOT_HIGH_RESOLUTION;
    bool SAVE_SNAP_AS_VTK;
    std::vector<std::string> SNAPSHOT_FIELDS;
    int NT_SNAP = 100;

    // save forward wavefield
    bool SAVE_FWD = false;  // if save the whole wavefield
    int NT_SAMP, SAMP_SPP; // time invervals to save, samples per period;
    Real DUMP_F0;
    std::string FWD_TMP_DIR; // directory to save temporary wavefield files
    
    // functions
    void read();
    void compute_ntsamp();
    void check() const;
    void initialize();

    Real get_stf_by_interp(Real t, const Real *__restrict wvlet) const;
};

} // end namespace WaveSem3D

#endif 