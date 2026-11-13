#ifndef _WSEM_IO_H
#define _WSEM_IO_H

#include <iostream>
#include <fstream>
#include <regex.h>
#include <type_traits>
#include <sstream>

#include <unordered_set>
#include <string>
#include <vector>
#include <utility>

#include "mesh/MaterialType.hpp"

namespace WaveSem3D {

namespace IO {

// working directories
inline const std::string OUTPUT_DIR = "./OUTPUT_FILES/";
inline const std::string DATA_DIR = "./DATA/";

// config filenames 
inline const std::string MESH_PAR_FILE = DATA_DIR + "/mesh.yaml";
inline const std::string CONFIG_PAR_FILE = DATA_DIR + "/config.yaml";

// external mesh: every external_*.dat file (MeshParams::read_external_mesh)
// lives here, beside DATA/ and OUTPUT_FILES/
inline const std::string EXTERNAL_MESH_DIR = "./MESH/";

// database filenames
inline const std::string DATABASE_FILE = OUTPUT_DIR + "/database.h5";
inline const std::string KERNEL_FILE = OUTPUT_DIR + "/frechet.h5";
inline const std::string MESH_FILE = OUTPUT_DIR + "/mesh.h5";

// boundary condition filenames
inline const std::string BCFIELD_DIR = "BC_FIELD/";

// restart files of a split run, <physics>_it<step>.h5 (acoustic, elastic, asi, gasi), see
// AcousticSolver::write_restart()
inline const std::string RESTART_DIR = OUTPUT_DIR + "RESTART/";

// digits of the step in snapshot and restart file names, e.g. snap_it00000149.h5 and
// acoustic_it00000149.h5; a larger step just gets more digits
const int FORMATTED_SNAPSHOT_BASE = 8;

const inline std::unordered_set<std::string> VALID_FIELD_NAMES = {
    "displ_x","displ_y","displ_z",
    "veloc_x","veloc_y","veloc_z",
    "accel_x","accel_y","accel_z",
    "veloc_norm","accel_norm",
    "displ_norm", 
    "pressure",
    "strain_xx","strain_yy","strain_zz",
    "strain_xy","strain_xz","strain_yz",
    "strain_yx","strain_zx","strain_zy"
};

const inline std::unordered_set<std::string> VALID_MATERIAL_NAMES = {
        "rho",
        "vp",
        "vs",
        "c11", "c12", "c13", "c14", "c15", "c16",
        "c22", "c23", "c24", "c25", "c26",
        "c33", "c34", "c35", "c36",
        "c44", "c45", "c46",
        "c55", "c56",
        "c66",
        "Qk",
        "Qm",
        // heat, written by MaterialHeat only
        "rhocv",
        "kx", "ky", "kz",
        "alpha_T"
    };

// supported boundary condition types
const inline std::unordered_set<std::string> VALID_BC_NAMES = {
    "fixed",
    "free",
    "discontinuity", // from now on we need store external fields for them
    "dirichlet", 
    "neumann",
    "robin",
};

// The physics: what a solver produces is named after it (seismogram files, the
// abs_/forward_ state files, the solver apps). Each material has exactly one
// solver today, so these are indexed by MaterialType for now; a material with a
// second solver (Westervelt in a fluid, ...) will need a physics index of its own.
const inline std::vector<std::string> PHYSICS_SUFFIX = {
    "ac",
    "el",
    "poro",
    "gr"
};

// The second solver of the fluid: the Westervelt equation (src/solver/westervelt),
// whose unknown is the pressure rather than the acoustic potential. Its outputs carry
// this suffix/name so they can never be mistaken for, or overwrite, xfwd_ac's.
inline const std::string WESTERVELT_SUFFIX = "wv";
inline const std::string WESTERVELT_NAME = "westervelt";

const inline std::vector<std::string> PHYSICS_NAMES = {
    "acoustic",
    "elastic",
    "poroelastic",
    "gravity"
};

// The media, indexed by MaterialType. Everything that belongs to the elements is
// named after the material, not the physics run on it: the database.h5 and
// frechet.h5 groups (fluid/, solid/), the materials.attenuation and heat.materials
// config keys, and the coupling surfaces between two materials (fluid_solid).
const inline std::vector<std::string> MATERIAL_TYPE_NAMES = {
    "fluid",
    "solid",
    "porous",
    "gravity"
};
static_assert(static_cast<int>(MaterialType::SIZE) == 4,
              "MATERIAL_TYPE_NAMES, PHYSICS_NAMES and PHYSICS_SUFFIX list every MaterialType");

// the name of a material, MATERIAL_TYPE_NAMES[t]
inline const std::string &material_name(MaterialType t)
{
    return MATERIAL_TYPE_NAMES[static_cast<int>(t)];
}
inline const std::string &material_name(int t) { return MATERIAL_TYPE_NAMES[t]; }

// the HDF5 group holding a material's per-element data, "<name>/"
inline std::string material_group(MaterialType t) { return material_name(t) + "/"; }

// the MaterialType a name means (exactly one of MATERIAL_TYPE_NAMES), -1 if none
inline int material_type(const std::string &name)
{
    for(size_t i = 0; i < MATERIAL_TYPE_NAMES.size(); i ++) {
        if(MATERIAL_TYPE_NAMES[i] == name) return static_cast<int>(i);
    }
    return -1;
}

// the coupling surface between two materials, lower MaterialType first:
// fluid_solid, solid_solid, ... (generate_mesh/get_discon.cpp builds them)
inline std::string coupling_surface_name(MaterialType a, MaterialType b)
{
    if(static_cast<int>(a) > static_cast<int>(b)) std::swap(a, b);
    return material_name(a) + "_" + material_name(b);
}

// the coupling surfaces the solvers and kernels look up by name
inline const std::string FLUID_SOLID = coupling_surface_name(MaterialType::FLUID, MaterialType::SOLID);
inline const std::string SOLID_SOLID = coupling_surface_name(MaterialType::SOLID, MaterialType::SOLID);

// Heat is not a MaterialType (it owns no elements, see mesh/MaterialType.hpp),
// so it cannot be indexed out of the tables above. Its output filenames use
// these standalone names instead.
const inline std::string HEAT_SUFFIX = "heat";
const inline std::string HEAT_NAME = "heat";


// useful functions
void inline read_line(std::ifstream &infile,std::string &line)
{
    getline(infile,line);
    while(line.length() ==0 || line[0] == '#'){
        getline(infile,line);
    }
}

#if __cplusplus < 201703L
void inline read_string_param(std::istringstream &info){}
#endif

/**
 * @brief read parameters from stringstream
 * @example read_string_param(info,dt,dx,mystring)
 * 
 * @tparam Args you could read in many parameters
 * @param infile std::ifstream
 * @param args argments, arithmetic or string type 
 *
 */
template<typename T,typename ...Args>
void read_string_param(std::istringstream &info, T & first,Args& ...args)
{
    static_assert(std::is_arithmetic_v<T> ||
                    std::is_same_v<std::string,T>,
                    "input type is not arithmetic/string!");
    info >> first;
    #if __cplusplus < 201703L 
        read_string_param(info,args...);
    #else 
        if constexpr(sizeof...(args) > 0){
            read_string_param(info,args...);
        }
    #endif
}

/**
 * @brief read parameters from file
 * @example read_fmt_param(infile,dt,dx,mystring)
 * 
 * @tparam Args you could read in many parameters
 * @param infile std::ifstream
 * @param args argments, arithmetic or string type 
 *
 */
template<typename... Args>
void read_file_param(std::ifstream &infile,Args& ...args)
{
    std::string line;

    while(getline(infile,line)){
        if(line.length() ==0 || line[0] == '#'){
            continue;
        }
        else{
            break;
        }
    }
    std::istringstream info(line);
    read_string_param(info,args...);
    info.clear();
}


/**
 * @brief template function to read parameters by using regex
 * @example read_par_regex("NX",nx,"Par_file")
 * 
 * @tparam T datatype
 * @param filename filename
 * @param varname  variable name
 * @param var      reference to a variable
 */
template<typename T>
bool read_par_regex(const std::string &varname,T&var,const std::string &filename)
{   
    // open file
    std::ifstream infile;
    infile.open(filename);
    std::string tempname = "^" + varname + " ",dummy;
    std::istringstream info;
    bool ierr = true;

    // read line by line and find the match str
    std::string line;
    while(getline(infile,line)){
        if(line.length() == 0 || line[0] == '#') continue;;

        // match 
        regex_t reg;
        regmatch_t pmatch[1];
        regcomp(&reg,tempname.data(),REG_NEWLINE);
        int status = regexec(&reg,line.c_str(),1,pmatch,0);
        if(status == 0){
            info.str(line);
            info >> dummy; info >> dummy;
            info >> var;
            info.clear();
            ierr = false;
            break;
        }
        regfree(&reg);
    }

    return ierr;
}

/**
 * @brief create a directory
 * 
 * @param dirname name of this directory
 */
void sys_mkdir(const std::string &dirname);

/**
 * @brief check if file exist 
 * 
 * @param filename filename
 * @return true if exist
 * @return false 
 */
bool sys_inquire(const std::string &filename);


} // end IO

} // end WaveSEM3D

#endif