#include "database/database.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"
#include "share/io/IO.hpp"

#include "yaml-cpp/yaml.h"

#include <fstream>
#include <fmt/core.h>

namespace WaveSem3D
{

/**
 * @brief check if the model file contains attenuation/anisotropy information
 * 
 * @param filename model file name
 * @param att output, true if contains attenuation info
 * @param aniso output, true if contains anisotropy info
 */
static void 
check_file(
    const std::string &filename,
    bool &att,bool &aniso,
    int &intp_flag
)
{
    std::ifstream fp(filename);
    if(!fp.is_open()) {
        throw std::runtime_error("MaterialDatabase::check_file error: cannot open file " + filename);
    }

    // read line by line
    double dummy_db;
    int dummy_int;
    for(int i = 0; i < 6; i ++) {
        if(!(fp >> dummy_db)) {
            throw std::runtime_error("MaterialDatabase::check_file error: file " + filename + " has invalid format.");
        }
    }
    for(int i = 0; i < 3; i ++) {
        if(!(fp >> dummy_int)) {
            throw std::runtime_error("MaterialDatabase::check_file error: file " + filename + " has invalid format.");
        }
    }

    // next is tag
    int tag_mat, tag_att;
    if(!(fp >> tag_mat >> tag_att)) {
        throw std::runtime_error("MaterialDatabase::check_file error: file " + filename + " has invalid format.");
    }

    // check now 
    if(tag_mat == 0 || tag_mat == 1) {
        aniso = false;
    }
    else {
        aniso = true;
    }
    intp_flag = tag_mat;

    // att 
    att = (tag_att == 1);
}

/**
 * @brief build material database from mesh and parameter file
 * @param mesh Mesh class
 * @param filename Parameter file name, like config.yaml
 */
void MaterialDatabase::
build(
    const Mesh &mesh)
{
    using namespace constants;

    // mpi info
    int myrank = mpi::rank();
    if (myrank == 0) {

        fmt::print("\nbuilding material database...\n");
        fmt::print("====================================\n\n");
    }

    // read parameter file
    YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);
    const auto &node = config["materials"]["domain"];

    // read scaling factors
    SCALE_RHO = config["scaling"]["density"].as<Real>();
    SCALE_MODULUS = config["scaling"]["modulus"].as<Real>();

    // first check all material file, let me know if it contains att/aniso
    int nmat_ids = mesh.mat_id_list.size();
    std::map<int,std::string> tomo_files;
    std::map<int,int> tomo_intp_flags;
    bool att = true, aniso = true;
    for(int i = 0; i < nmat_ids; i ++) {
        int mat_id = mesh.mat_id_list[i];

        // find file name
        bool has_file = false;
        std::string filename;
        for(const auto &item : node) {
            int tag = item["tag"].as<int>();
            if(tag == mat_id) {
                filename = item["filename"].as<std::string>();
                filename = IO::DATA_DIR + "/" + filename;
                has_file = true;
                break;
            }
        }
        if(!has_file) {
            throw std::runtime_error("MaterialDatabase::build error: material id " + std::to_string(mat_id) + " not found in config file.");
        }
        tomo_files[mat_id] = filename;

        // check filename 
        bool att1, aniso1;
        int intp_flag;
        check_file(filename,att1,aniso1,intp_flag);
        att = att && att1;
        aniso = aniso && aniso1;
        tomo_intp_flags[mat_id] = intp_flag;
    }
    HAS_ATT = att;

    // create material objects and add to database
    for(int imat = 0; imat < static_cast<int>(MaterialType::SIZE); imat ++) {
        if(mesh.has_material[imat]) {
            if(myrank == 0) {
                std::string mat_name = IO::PHYSICS_NAMES[imat];
                fmt::print("MaterialDatabase::build info: material type {} ({}) will be created.\n",imat, mat_name);
            }

            switch (imat)
            {
            case static_cast<int>(MaterialType::FLUID):
                {
                    int nelmnts_ac = mesh.elem_counts[imat];
                    auto mat = std::make_unique<MaterialFluid>();
                    mat->initialize(nelmnts_ac,att);
                    this -> add_material(std::move(mat));
                }
                break;
            case static_cast<int>(MaterialType::SOLID):
                {
                    int nelmnts_el = mesh.elem_counts[imat];
                    auto mat = std::make_unique<MaterialSolid>();
                    mat->initialize(nelmnts_el,aniso,att,mesh.is_spherical);
                    this -> add_material(std::move(mat));
                }
                break;

            case static_cast<int>(MaterialType::HEAT):
                {
                    // heat is a whole-domain property (coexists with the
                    // mechanical materials), so it spans all local elements.
                    auto mat = std::make_unique<MaterialHeat>();
                    mat->initialize(mesh.nelmnts);
                    this -> add_material(std::move(mat));
                }
                break;

            case static_cast<int>(MaterialType::POROUS):
                throw std::runtime_error("MaterialDatabase::build error: POROUS material not implemented yet.");
                break;
            
            default:
                throw std::runtime_error("MaterialDatabase::build error: unknown material type " + std::to_string(imat));
                break;
            }
        }
    }

    // now loop every domain
    if(myrank == 0) {
        fmt::print("\nMaterialDatabase::build info: material attenuation = {}, anisotropy = {}\n",
            att, aniso);
        fmt::print("\ninterpolating material parameters from external files...\n");
    }
    mpi::barrier_all();

    // interpolate
    for(int i = 0; i < nmat_ids; i ++) {
        int mat_id = mesh.mat_id_list[i];
        std::string filename = tomo_files[mat_id];

        // mask elements
        bool *interp_me = new bool[mesh.nelmnts];
        for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
            interp_me[ielem] = false;
        }
        for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
            if(mesh.elem_mat_id[ielem] == mat_id) {
                interp_me[ielem] = true;
            }
        }

        // interpolate
        this -> interp_from_external_file(
            mesh,filename,
            interp_me,
            tomo_intp_flags[mat_id]
        );

        // free memory
        delete[] interp_me;
    }
    mpi::barrier_all();

    // rescale materials
    if (myrank == 0) {
        fmt::print("\nMaterialDatabase::build info: rescaling material parameters with SCALE_RHO = {}, SCALE_MODULUS = {}\n",
            SCALE_RHO, SCALE_MODULUS);
    }
    for(auto &mat : map_){
        if(mat == nullptr) continue;
        mat->rescale(); // physical -> nondimensional, factors from config.yaml
    }

    // read attenutaion model if exists
    if(att) {
        auto node_att = config["materials"]["attenuation"];
        bool user_att = node_att["user_att"] ? node_att["user_att"].as<bool>() : false;
        if(user_att) {
            if(myrank == 0) {
                fmt::print("\nMaterialDatabase::build info: using user-provided attenuation model...\n");
            }
            // read w_sls and tau_sls
            std::vector<double> w_sls_vec, tau_sls_vec;
            w_sls_vec = node_att["w_sls"].as<std::vector<double>>();
            tau_sls_vec = node_att["tau_sls"].as<std::vector<double>>();
            if(w_sls_vec.size() != NSLS || tau_sls_vec.size() != NSLS) {
                throw std::runtime_error("MaterialDatabase::build error: size of w_sls and tau_sls do not match");
            }

            // copy to tau_ref_sls and w_sls
            for(int i = 0; i < NSLS; i ++) {
                tau_ref_sls[i] = tau_sls_vec[i];
                w_sls[i] = w_sls_vec[i];
            }
        }
        else {
            if(myrank == 0) {
                fmt::print("\nMaterialDatabase::build info: using automatic attenuation model...\n");
            }
            this -> compute_global_att_ref(mesh);
        }

        // set sls model to materials
        this -> create_attenuation_arrays();
    }

    // create abs profile
    this -> compute_abs_aux_profiles(mesh);

    // scale the materials
}

void MaterialDatabase::
check(const Mesh &mesh) const
{
    int myrank = mpi::rank();

    if(myrank == 0) {
        fmt::print("\nMaterialDatabase::check info: checking material database...\n");
    }

    // first get mesh resolution
    Real dmax,dmin;
    Real elsize_min,elsize_max;
    mesh.check_distance(dmin,dmax);
    mesh.check_elemsize(elsize_min,elsize_max);

    // get min velocity in the mesh, for fluid
    Real vmin,vmax;
    Real vmin_fl, vmax_fl;
    bool HAS_FLUID = this->check_material_exists(MaterialType::FLUID);
    bool HAS_SOLID = this->check_material_exists(MaterialType::SOLID);
    if(HAS_FLUID == false){
        vmin_fl = std::numeric_limits<Real>::max();
        vmax_fl = 0.0;
    }
    else {
        const auto mat_fluid_ = dynamic_cast<const MaterialFluid*>(this->get(MaterialType::FLUID));
        auto info = mat_fluid_->get_info(false);
        vmin_fl = info["min_vp"];
        vmax_fl = info["max_vp"];
    }

    // get min velocity in the mesh, for solid
    Real vmin_so, vmax_so;
    if(HAS_SOLID == false){
        vmin_so = std::numeric_limits<Real>::max();
        vmax_so = 0.0;
    }
    else {
        const auto mat_solid_ = dynamic_cast<const MaterialSolid*>(this->get(MaterialType::SOLID));
        auto info_so = mat_solid_->get_info(false);
        vmin_so = info_so["min_vs"];
        vmax_so = info_so["max_vp"];
    }

    // get overall min/max velocity
    vmin = std::min(vmin_fl, vmin_so);
    vmax = std::max(vmax_fl, vmax_so);

    // get scale factors
    const auto SCALE_MODULUS = this->SCALE_MODULUS;
    const auto SCALE_RHO = this->SCALE_RHO;

    if(myrank == 0){
        std::string info = "";
        if(HAS_FLUID && HAS_SOLID) {
            info = "Acoustic + (visco)Elastic";
        }
        else if(HAS_FLUID) {
            info = "Acoustic";
        }
        else if(HAS_SOLID) {
            info = "(visco)Elastic";
        }
        else {
            info = "No material";
        }
        // print simulation informations (CFL, max frequency)
        fmt::print("{} Simulation\n", info);

        // print dt/nt/t0 in physical unit
        double scale_t = mesh.SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);

        // get recommended dt
        double dt_recommend = dmin / vmax * 0.5 * scale_t;

        // compute the minimum period resolved
        using constants::NGLLX;
        double avg_size = elsize_max / (NGLLX - 1);
        double pmax = avg_size / vmin * 5;
        double maxf = 1. / pmax;
        maxf /= scale_t;
        fmt::print("Maximum Frequency Resolved {:g}\n", maxf);
        fmt::print("Recommended Time Step {:g} with CFL = 0.5\n", dt_recommend);
    }

    mpi::barrier_all();
}

} // namespace WaveSem3D
