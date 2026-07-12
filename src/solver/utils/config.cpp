#include "constants.hpp"
#include "solver/utils/config.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"

#include <yaml-cpp/yaml.h>
#include <fmt/core.h>

namespace WaveSem3D
{

/**
 * @brief read paramters from parameter file, regex based
 * 
 * @param par_file parameter file
 */
void SolverConfig::
read()
{
    // read dt and nt
    int myrank = mpi::rank();
    if(myrank == 0){
        // load yaml file
        YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);

        // simulation parameters
        const auto &simu_node = config["simulation"];
        dt = simu_node["dt"].as<Real>();
        nt = simu_node["nstep"].as<int>();
        std::string time_scheme = simu_node["time_scheme"].as<std::string>();
        if (time_scheme == "Newmark") {
            TIME_SCHEME = 1;
        }
        else if (time_scheme == "RK") {
            TIME_SCHEME = 2;
        }
        else {
            fmt::print("Unknown time scheme {}, should be one of [Newmark, RK]!\n", time_scheme);
            mpi::abort_rank(0);
        }
        NT_CHECK = simu_node["stability_check_interval"].as<int>();
        PRINT_STF = simu_node["print_source_time_func"].as<bool>();

        // seismograms
        const auto &seis_node = config["seismograms"];
        std::string format = seis_node["format"].as<std::string>(); 
        if(format == "h5"){
            SEISMO_FORMAT_AS_H5 = true;
        }
        else if(format == "bin"){
            SEISMO_FORMAT_AS_H5 = false;
        }
        else {
            fmt::print("Seismogram format {} not recognized, should be one of [bin,h5]!\n", format);
            mpi::abort_rank(0);
        }
        SAVE_SEISMO_DISPL = seis_node["fields"]["displacement"].as<bool>();
        SAVE_SEISMO_VELOC = seis_node["fields"]["velocity"].as<bool>();
        SAVE_SEISMO_ACCEL = seis_node["fields"]["acceleration"].as<bool>();
        SAVE_SEISMO_STRAIN = seis_node["fields"]["strain"].as<bool>();
        SAVE_SEISMO_PRESSURE = seis_node["fields"]["pressure"].as<bool>();
        if(seis_node["nt_chunk"].IsDefined()) {
            NT_SEISMO = seis_node["nt_chunk"].as<int>();
        }
        else {
            NT_SEISMO = 0; // default to save entire seismogram
        }
        // if NT_SEISMO is negative or larger than nt, set to nt
        if(NT_SEISMO <= 0 || NT_SEISMO > nt) {
            NT_SEISMO = nt;
        }


        // snapshot
        const auto &snap_node = config["snapshots"];
        SAVE_SNAPSHOT = snap_node["enabled"].as<bool>();
        NT_SNAP = snap_node["interval"].as<int>();
        SNAPSHOT_FIELDS = snap_node["fields"].as<std::vector<std::string>>();
        SNAPSHOT_HIGH_RESOLUTION = snap_node["high_resolution"].as<bool>();
        std::string save_snap_type = snap_node["save_type"].as<std::string>();
        if(save_snap_type != "vtk" && save_snap_type != "h5") {
            fmt::print("Snapshot save_type {} not recognized, should be one of [vtk,h5]!\n", save_snap_type);
            mpi::abort_rank(0);
        }
        SAVE_SNAP_AS_VTK = (save_snap_type == "vtk");

        // make SNAPSHOT_FIELDS unique
        std::set<std::string> unique_fields;
        for(const auto &field : SNAPSHOT_FIELDS){
            unique_fields.insert(field);
        }
        SNAPSHOT_FIELDS.assign(unique_fields.begin(),unique_fields.end());

        // read adjoint parameters
        const auto &adj_node = config["adjoint"];
        SAVE_FWD = adj_node["save_forward"]["enabled"].as<bool>();
        if(SAVE_FWD) {
            SAMP_SPP = adj_node["save_forward"]["points_per_period"].as<int>();
            DUMP_F0 = adj_node["save_forward"]["kernel_f0"].as<Real>();
        }
        SAVE_ABS_FIELD = adj_node["backward_reconstruction"]["enabled"].as<bool>();
        if(SAVE_FWD && SAVE_ABS_FIELD) {
            fmt::print("You should NOT turn on both SAVE_FWD and SAVE_ABS_FIELD flag!\n");
            exit(1);
        }
        FWD_TMP_DIR = IO::OUTPUT_DIR + "/TMP/";

        if(SAVE_ABS_FIELD) {
            NT_SAMP = adj_node["backward_reconstruction"]["nt_dump"].as<int>();
        }

        // get units 
        const auto &scale_node = config["scaling"];
        SCALE_FORCE = scale_node["force"].as<Real>();
    }

    // broadcast
    mpi::bcast_from_root(
        mpi::GLOB_COMM,dt,nt,
        SAVE_SEISMO_DISPL,SAVE_SEISMO_ACCEL,
        SAVE_SEISMO_VELOC,SAVE_SEISMO_PRESSURE,
        SAVE_SEISMO_STRAIN,
        NT_CHECK,PRINT_STF,SAVE_FWD,
        NT_SAMP, SAVE_ABS_FIELD,
        SAMP_SPP,SAVE_SNAPSHOT,NT_SNAP,
        NT_SEISMO,SEISMO_FORMAT_AS_H5,
        TIME_SCHEME,DUMP_F0,
        SNAPSHOT_HIGH_RESOLUTION,
        SAVE_SNAP_AS_VTK
    );

    mpi::bcast(FWD_TMP_DIR);

    int ntypes = SNAPSHOT_FIELDS.size();
    mpi::bcast_from_root(mpi::GLOB_COMM,ntypes);
    if(myrank != 0) SNAPSHOT_FIELDS.resize(ntypes);
    for(int i = 0; i < ntypes; i ++) {
        mpi::bcast(SNAPSHOT_FIELDS[i]);
    }
}

/**
 * @brief estimate NT_SAMP by using # of samples per period
 */
void SolverConfig::
compute_ntsamp() 
{
    // get period
    Real period = 1. / DUMP_F0;
    int samp = SAMP_SPP;

    int sit = std::floor(period / samp / dt);
    Real dt_c = std::max(dt,dt * sit);
    samp = (int)(period / dt_c);
    NT_SAMP = std::floor(period / samp / dt);

}

/**
 * @brief sanity check for simulation parameters
 * 
 */
void SolverConfig::
check()  const 
{
    // make sure SIMU_TYPE is in [F,A,B]
    if(SIMU_TYPE != 'F' && SIMU_TYPE != 'B' && SIMU_TYPE != 'A') {
        std::string info = "make sure SIMU_TYPE :" + std::string(1,SIMU_TYPE)
                           + " is in [F,A,B]\n";
        mpi::abort(info);
    }

    // check if NGLLX == 5 for unroll mode
#ifdef USE_UNROLL
    using constants::NGLLX;
    if(NGLLX != 5) {
        int myrank = mpi::rank();
        if(myrank == 0) {
            fmt::print("The NGLLX = {} should be 5 for UNROLL mode\n", NGLLX);
        }
        mpi::abort();
    }
#endif 

    if(dt <= 0) {
        std::string info = "simulation.dt = " + std::to_string(dt) + " should be positive!\n";
        mpi::abort(info);
    }
    if(nt <= 0) {
        std::string info = "simulation.nstep = " + std::to_string(nt) + " should be positive!\n";
        mpi::abort(info);
    }

    // make sure SAVE_FWD and SAVE_ABS_FIELD are not both true
    if(SAVE_FWD && SAVE_ABS_FIELD) {
        std::string info = "Both adjoint.save_forward.enabled and adjoint.backward_reconstruction.enabled are true, only one of them should be true!\n";
        mpi::abort(info);
    }

    if(SAVE_ABS_FIELD) {
        if(NT_SAMP <= 0) {
            std::string info = "adjoint.backward_reconstruction.nt_dump = " + std::to_string(NT_SAMP) + " should be positive when adjoint.backward_reconstruction.enabled is true!\n";
            mpi::abort(info);
        }
    }

    if(NT_CHECK <= 0) {
        std::string info = "simulation.stability_check_interval = " + std::to_string(NT_CHECK) + " should be positive!\n";
        mpi::abort(info);
    }

    if(SAVE_SNAPSHOT && NT_SNAP <= 0) {
        std::string info = "snapshots.interval = " + std::to_string(NT_SNAP) + " should be positive when snapshots are enabled!\n";
        mpi::abort(info);
    }

    if(SCALE_FORCE <= 0) {
        std::string info = "scaling.force = " + std::to_string(SCALE_FORCE) + " should be positive!\n";
        mpi::abort(info);
    }
}

/**
 * @brief initialize simulation parameters
 * @param mesh Mesh class
 */
void SolverConfig::
initialize()
{
    // sanity check
    this -> check();

    // get current rank
    int myrank = mpi::rank();

    // recompute NT_SAMP if required
    if(SAVE_FWD){
        // determine NT_SAMP if required
        if(NT_SAMP == 0){
            this -> compute_ntsamp();
            if(myrank == 0){
                fmt::print("\nrecompute NT_SAMP ...\n");
                fmt::print("dumping wavefields every {} step, dt_coarse = {}\n:",
                           NT_SAMP, NT_SAMP * dt);
            }
        }
    }

    // make sure all procs get here.
    mpi::barrier_all();
}
    
} // namespace WaveSem3D


