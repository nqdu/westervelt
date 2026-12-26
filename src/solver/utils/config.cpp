#include "constants.hpp"
#include "solver/utils/config.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"

#include <yaml-cpp/yaml.h>
#include <fmt/format.h>
#include <cmath>
#include <set>

namespace WaveSem3D
{

/**
 * @brief convert the adjoint.save_state.type string to a CheckpointOption
 *
 * @param name       type string used in the parameter file
 * @param ok         set to false if name is not a known type
 * @return           corresponding CheckpointOption, NONE if unknown
 */
static CheckpointOption
checkpoint_option_from_string(const std::string &name,bool &ok)
{
    ok = true;
    if(name == "none") return CheckpointOption::NONE;
    if(name == "subsample") return CheckpointOption::SUBSAMPLE;
    if(name == "backward") return CheckpointOption::BACKWARD;
    if(name == "checkpointing") return CheckpointOption::CKPOINTING;

    ok = false;
    return CheckpointOption::NONE;
}

/**
 * @brief convert the simulation.time_scheme string to a TimeSchemeOption
 *
 * @param name       time scheme string used in the parameter file
 * @param ok         set to false if name is not a known scheme
 * @return           corresponding TimeSchemeOption, NEWMARK if unknown
 */
static TimeSchemeOption
time_scheme_from_string(const std::string &name,bool &ok)
{
    ok = true;
    if(name == "Newmark") return TimeSchemeOption::NEWMARK;
    if(name == "RK") return TimeSchemeOption::RK;
    if(name == "NewmarkImplicit") return TimeSchemeOption::NEWMARK_IMPLICIT;
    if(name == "CrankNicolson") return TimeSchemeOption::CRANK_NICOLSON;

    ok = false;
    return TimeSchemeOption::NEWMARK;
}

/**
 * @brief name of TIME_SCHEME, the inverse of time_scheme_from_string()
 *
 * Defined next to the parser so the two lists cannot drift. The strings are the
 * ones the parameter file uses, so what a run prints can be pasted straight
 * back into simulation.time_scheme.
 */
std::string SolverConfig::time_scheme_name() const
{
    switch(TIME_SCHEME) {
        case TimeSchemeOption::NEWMARK:          return "Newmark";
        case TimeSchemeOption::RK:               return "RK";
        case TimeSchemeOption::NEWMARK_IMPLICIT: return "NewmarkImplicit";
        case TimeSchemeOption::CRANK_NICOLSON:   return "CrankNicolson";
        default:                                 return "unknown";
    }
}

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
        if(simu_node["it_begin"]) it_begin = simu_node["it_begin"].as<int>();
        if(simu_node["save_restart"])
            SAVE_RESTART = simu_node["save_restart"].as<bool>();
        std::string time_scheme = simu_node["time_scheme"].as<std::string>();
        bool scheme_ok = true;
        TIME_SCHEME = time_scheme_from_string(time_scheme,scheme_ok);
        if(!scheme_ok) {
            fmt::print("Unknown time scheme {}, should be one of "
                       "[Newmark, RK, NewmarkImplicit, CrankNicolson]!\n", time_scheme);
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

        // source time functions on the device, one chunk of NT_STF steps at a time
        const YAML::Node src_node = config["source"];
        NT_STF = (src_node.IsMap() && src_node["nt_chunk"]) ? src_node["nt_chunk"].as<int>() : 0;
        if(NT_STF <= 0 || NT_STF > nt) {
            NT_STF = nt;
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
        const auto &state_node = adj_node["save_state"];
        std::string state_type = state_node["type"].as<std::string>();
        bool type_ok = true;
        SAVE_STATE = checkpoint_option_from_string(state_type,type_ok);
        if(!type_ok) {
            fmt::print("adjoint.save_state.type {} not recognized, should be one of "
                       "[none,subsample,backward,checkpointing]!\n", state_type);
            mpi::abort_rank(0);
        }

        // the remaining entries are only used by some of the types
        if(SAVE_STATE == CheckpointOption::SUBSAMPLE) {
            SAMP_SPP = state_node["points_per_period"].as<int>();
            DUMP_F0 = state_node["kernel_f0"].as<Real>();
        }
        else if(SAVE_STATE == CheckpointOption::BACKWARD ||
                SAVE_STATE == CheckpointOption::CKPOINTING) {
            NT_SAMP = state_node["nt_dump"].as<int>();
        }
        // interface kernels of an adjoint run, off unless asked for
        if(adj_node["boundary_kernels"].IsDefined()) {
            BOUNDARY_KERNELS = adj_node["boundary_kernels"].as<bool>();
        }
        if(adj_node["reference_fields"].IsDefined()) {
            const std::string rf = adj_node["reference_fields"].as<std::string>();
            if(rf != "total" && rf != "frozen") {
                fmt::print("config.yaml: adjoint.reference_fields must be total or frozen, got {}\n", rf);
                mpi::abort_rank(0);
            }
            REFERENCE_FROZEN = rf == "frozen";
        }

        FWD_TMP_DIR = IO::OUTPUT_DIR + "/TMP/";
        if(state_node["tmp_dir"].IsDefined()) {
            FWD_TMP_DIR = state_node["tmp_dir"].as<std::string>();
        }

        // get units 
        const auto &scale_node = config["scaling"];
        SCALE_FORCE = scale_node["force"].as<Real>();

        // elasto-gravity: self-gravity switch and the Poisson solve controls.
        // The whole [gravity] block is optional so existing configs are
        // unchanged (gravity stays off).
        const auto &grav_node = config["gravity"];
        if(grav_node) {
            if(grav_node["enabled"]) GRAVITY_ENABLED = grav_node["enabled"].as<bool>();
            if(grav_node["solve_tolerance"]) GRAVITY_TOL = grav_node["solve_tolerance"].as<Real>();
            if(grav_node["max_iterations"]) GRAVITY_MAXITER = grav_node["max_iterations"].as<int>();
            if(grav_node["fixed_surface"]) GRAVITY_FIXED_SURFACE = grav_node["fixed_surface"].as<std::string>();
            // deprecated alias from the Robin-truncation version
            else if(grav_node["boundary_surface"]) GRAVITY_FIXED_SURFACE = grav_node["boundary_surface"].as<std::string>();
            if(grav_node["reference_file"]) GRAVITY_REFERENCE_FILE = grav_node["reference_file"].as<std::string>();
        }

        // rotating frame, rad/s, physical units (nondimensionalized later with
        // the same L, rho*, M* as the gravity term)
        const auto &rot_node = simu_node["rotation"];
        if(rot_node) {
            if(rot_node.size() != 3) {
                fmt::print("simulation.rotation must have exactly 3 components [Ox,Oy,Oz]!\n");
                mpi::abort_rank(0);
            }
            for(int i = 0; i < 3; i ++) OMEGA[i] = rot_node[i].as<Real>();
        }
    }

    // broadcast, the enums go through an int since MPI has no enum type
    int save_state_id = static_cast<int>(SAVE_STATE);
    int time_scheme_id = static_cast<int>(TIME_SCHEME);
    mpi::bcast_from_root(
        mpi::GLOB_COMM,dt,nt,it_begin,SAVE_RESTART,
        SAVE_SEISMO_DISPL,SAVE_SEISMO_ACCEL,
        SAVE_SEISMO_VELOC,SAVE_SEISMO_PRESSURE,
        SAVE_SEISMO_STRAIN,
        NT_CHECK,PRINT_STF,save_state_id,
        NT_SAMP,
        SAMP_SPP,SAVE_SNAPSHOT,NT_SNAP,
        NT_SEISMO,SEISMO_FORMAT_AS_H5,NT_STF,
        time_scheme_id,DUMP_F0,
        SNAPSHOT_HIGH_RESOLUTION,
        SAVE_SNAP_AS_VTK,
        GRAVITY_ENABLED,GRAVITY_TOL,GRAVITY_MAXITER,
        OMEGA[0],OMEGA[1],OMEGA[2],
        BOUNDARY_KERNELS,REFERENCE_FROZEN,
        SCALE_FORCE
    );
    SAVE_STATE = static_cast<CheckpointOption>(save_state_id);
    TIME_SCHEME = static_cast<TimeSchemeOption>(time_scheme_id);

    mpi::bcast(FWD_TMP_DIR);
    mpi::bcast(GRAVITY_FIXED_SURFACE);
    mpi::bcast(GRAVITY_REFERENCE_FILE);

    int ntypes = SNAPSHOT_FIELDS.size();
    mpi::bcast_from_root(mpi::GLOB_COMM,ntypes);
    if(myrank != 0) SNAPSHOT_FIELDS.resize(ntypes);
    for(int i = 0; i < ntypes; i ++) {
        mpi::bcast(SNAPSHOT_FIELDS[i]);
    }

    // sanity check, then fix NT_SAMP, both on the physical dt
    this -> check();
    if(SAVE_STATE == CheckpointOption::SUBSAMPLE && NT_SAMP == 0) {
        this -> compute_ntsamp();
        if(myrank == 0) {
            fmt::print("\nrecompute NT_SAMP ...\n");
            fmt::print("dumping wavefields every {} step, dt_coarse = {}\n",
                       NT_SAMP, NT_SAMP * dt);
        }
    }
    // a CKPOINTING replay starts at multiples of NT_SAMP, which must start source
    // windows: the largest divisor of NT_SAMP not above NT_STF
    if(SAVE_STATE == CheckpointOption::CKPOINTING && NT_SAMP > 0 && NT_SAMP % NT_STF != 0) {
        int n = std::min(NT_STF, NT_SAMP);
        while(NT_SAMP % n != 0) n --;
        if(myrank == 0) {
            fmt::print("\nsource.nt_chunk {} -> {}, a divisor of adjoint.save_state.nt_dump = {}\n",
                       NT_STF, n, NT_SAMP);
        }
        NT_STF = n;
    }
    if(myrank == 0 && (it_begin > 0 || SAVE_RESTART)) {
        fmt::print("\nlong run: this job starts at global step {}, save_restart {}\n",
                   it_begin, SAVE_RESTART ? "on" : "off");
    }
}


/**
 * @brief estimate NT_SAMP from the samples per period of kernel_f0, in physical units
 */
void SolverConfig::compute_ntsamp()
{
    Real period = 1. / DUMP_F0;
    int samp = SAMP_SPP;

    int sit = std::floor(period / samp / dt);
    Real dt_c = std::max(dt,dt * sit);
    samp = (int)(period / dt_c);
    // a step longer than period / points_per_period leaves samp = 0: save every step
    NT_SAMP = samp > 0 ? std::max(1, (int)std::floor(period / samp / dt)) : 1;
}

/**
 * @brief sanity check for simulation parameters
 */
void SolverConfig::check() const
{
    // check if NGLLX == 5 for unroll mode
#ifdef WSEM_USE_UNROLL
    using constants::NGLLX;
    if(NGLLX != 5) {
        mpi::abort("The NGLLX = " + std::to_string(NGLLX) + " should be 5 for UNROLL mode\n");
    }
#endif

    if(dt <= 0) {
        mpi::abort("simulation.dt = " + std::to_string(dt) + " should be positive!\n");
    }
    if(nt <= 0) {
        mpi::abort("simulation.nstep = " + std::to_string(nt) + " should be positive!\n");
    }
    if(it_begin < 0) {
        mpi::abort("simulation.it_begin = " + std::to_string(it_begin) + " should be >= 0!\n");
    }

    if(SAVE_STATE == CheckpointOption::BACKWARD || SAVE_STATE == CheckpointOption::CKPOINTING) {
        if(NT_SAMP <= 0) {
            mpi::abort("adjoint.save_state.nt_dump = " + std::to_string(NT_SAMP) +
                       " should be positive when adjoint.save_state.type = backward/checkpointing!\n");
        }
    }

    if(NT_CHECK <= 0) {
        mpi::abort("simulation.stability_check_interval = " + std::to_string(NT_CHECK) +
                   " should be positive!\n");
    }

    if(SAVE_SNAPSHOT && NT_SNAP <= 0) {
        mpi::abort("snapshots.interval = " + std::to_string(NT_SNAP) +
                   " should be positive when snapshots are enabled!\n");
    }

    if(SCALE_FORCE <= 0) {
        mpi::abort("scaling.force = " + std::to_string(SCALE_FORCE) + " should be positive!\n");
    }
}

/**
 * @brief abort if SIMU_TYPE is unknown or cannot run with SAVE_STATE/TIME_SCHEME,
 * or if TIME_SCHEME is not one a wave solver steps with
 *
 * @param SIMU_TYPE 'F' forward, 'A' adjoint, 'C' reconstruct the forward field
 */
void SolverConfig::check_simu_type(char SIMU_TYPE) const
{
    // Only the wave solvers call this; the heat solver runs CrankNicolson, so the
    // scheme cannot be checked in check(), which read() runs for every solver.
    // The wave solvers dispatch on NEWMARK/RK only, and anything else would be
    // silently treated as RK. NewmarkImplicit is allowed through because it
    // names the whole COUPLED scheme of heat.pdf section 6 -- TASISolver owns
    // the step and drives the elastic and acoustic solvers as state containers,
    // never through their own time loop, which is where they refuse it instead.
    if(TIME_SCHEME != TimeSchemeOption::NEWMARK && TIME_SCHEME != TimeSchemeOption::RK &&
       TIME_SCHEME != TimeSchemeOption::NEWMARK_IMPLICIT) {
        mpi::abort("simulation.time_scheme should be one of "
                   "[Newmark, RK, NewmarkImplicit]; CrankNicolson is the heat "
                   "solver's alone!\n");
    }

    if(SIMU_TYPE != 'F' && SIMU_TYPE != 'C' && SIMU_TYPE != 'A') {
        mpi::abort("make sure SIMU_TYPE :" + std::string(1,SIMU_TYPE) + " is in [F,A,C]\n");
    }

    // a job of a split run continues a forward run only; the forward save it would
    // make is for a C run, which cannot be split
    if(it_begin > 0 && SIMU_TYPE != 'F') {
        mpi::abort("simulation.it_begin = " + std::to_string(it_begin) +
                   " is only supported for SIMU_TYPE = F!\n");
    }
    if(it_begin > 0 && SAVE_STATE != CheckpointOption::NONE) {
        mpi::abort("simulation.it_begin = " + std::to_string(it_begin) +
                   " requires adjoint.save_state.type = none!\n");
    }
    if(SIMU_TYPE != 'C') return;

    if(SAVE_STATE == CheckpointOption::NONE) {
        mpi::abort("SIMU_TYPE = C reconstructs the saved forward field, but "
                   "adjoint.save_state.type = none saved nothing!\n");
    }
    // the abs file holds one record per step, and undoing a run through the rk
    // stages has no implementation yet
    if(SAVE_STATE == CheckpointOption::BACKWARD && TIME_SCHEME == TimeSchemeOption::RK) {
        mpi::abort("SIMU_TYPE = C with adjoint.save_state.type = backward only "
                   "supports the Newmark time scheme!\n");
    }
    if(SAVE_STATE == CheckpointOption::SUBSAMPLE && nt < NT_SAMP) {
        mpi::abort("SIMU_TYPE = C with adjoint.save_state.type = subsample: nt = "
                   + std::to_string(nt) + " is shorter than the sampling interval "
                   + std::to_string(NT_SAMP) + ", so no sample was saved!\n");
    }
}

} // namespace WaveSem3D
