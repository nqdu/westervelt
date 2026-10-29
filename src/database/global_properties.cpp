#include "database/database.hpp"
#include "constants.hpp"
#include "share/io/IO.hpp"
#include <cmath>

namespace WaveSem3D
{

const auto &valid_properties_ = IO::VALID_MATERIAL_NAMES;

/**
 * @brief Assemble global properties for fluid material
 * @param elem_offset offset of element index in global array
 * @param name name of the property to assemble
 * @param glob_data pointer to global data array
 */
void MaterialFluid ::
assemble_global_properties(
    int elem_offset,
    const std::string &name,
    Real *__restrict glob_data)
{
    using namespace constants;

    if(valid_properties_.find(name) == valid_properties_.end()) {
        throw std::runtime_error("MaterialFluid::assemble_global_properties error: invalid property name!");
    }


    // loop over all elements
    for(int ispec = 0; ispec < nelmnts; ispec ++) {
    for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
        size_t idx_glob = (elem_offset + ispec) * NGLLEM + igll3;
        Real value;
        if(name == "rho") {
            // density
            value = xrho(ispec,igll3);
        }
        else if(name == "vp") {
            // P wave velocity
            Real rho = xrho(ispec,igll3);
            Real kappa = xkappa(ispec,igll3);
            value = std::sqrt(kappa / rho);
        }
        else if (name == "vs") {
            // S wave velocity
            value = 0.; // vs = 0 for fluid
        }
        else if(name == "Qk") {
            // bulk attenuation factor
            if(ATTENUATION) {
                value = 1.0 / xQkinv(ispec,igll3);
            }
            else {
                value = std::numeric_limits<Real>::infinity();
            }
        }
        else {
            value = std::numeric_limits<Real>::quiet_NaN();
        }

        // set value
        glob_data[idx_glob] = value;
    }}
}

/**
 * @brief Assemble properties for the gravity (vacuum) material.
 *
 * The vacuum stores nothing: its density is exactly zero, and every other
 * property is physically undefined, written as NaN so a caller cannot mistake a
 * vacuum sample for a real one. `nelmnts` is set by the owning
 * MaterialDatabase::assemble_global_property from the mesh element count.
 */
void MaterialGravity ::
assemble_global_properties(
    int elem_offset,
    const std::string &name,
    Real *__restrict glob_data)
{
    using namespace constants;

    if(valid_properties_.find(name) == valid_properties_.end()) {
        throw std::runtime_error("MaterialGravity::assemble_global_properties error: invalid property name!");
    }

    const Real value = (name == "rho")
        ? Real(0)
        : std::numeric_limits<Real>::quiet_NaN();

    for(int ispec = 0; ispec < nelmnts; ispec ++) {
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
            glob_data[(size_t)(elem_offset + ispec) * NGLLEM + igll3] = value;
        }
    }
}

/**
 * @brief Assemble global properties for heat material.
 *
 * Heat spans every element, so it is always called with elem_offset = 0 and runs
 * after the mechanical materials. It claims only the heat-specific names and
 * returns without touching glob_data for anything else, so a mechanical property
 * already written there survives.
 *
 * @param elem_offset offset of element index in global array (always 0 for heat)
 * @param name name of the property to assemble
 * @param glob_data pointer to global data array
 */
void MaterialHeat ::
assemble_global_properties(
    int elem_offset,
    const std::string &name,
    Real *__restrict glob_data)
{
    using namespace constants;

    if(valid_properties_.find(name) == valid_properties_.end()) {
        throw std::runtime_error("MaterialHeat::assemble_global_properties error: invalid property name!");
    }

    // the scalar fields, and the conductivity component a name selects
    const bool is_rhocv = (name == "rhocv");
    const bool is_alpha = (name == "alpha_T");
    int idim = -1;
    if     (name == "kx") idim = 0;
    else if(name == "ky") idim = 1;
    else if(name == "kz") idim = 2;
    else if(!is_rhocv && !is_alpha) return; // a mechanical property, not ours

    for(int ispec = 0; ispec < nelmnts; ispec ++) {
    for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
        size_t idx_glob = (elem_offset + ispec) * NGLLEM + igll3;
        glob_data[idx_glob] = is_rhocv ? Cvxrho(ispec,igll3)
                            : is_alpha ? xalpha_T(ispec,igll3)
                                       : xkappa_T(ispec,idim,igll3);
    }}
}

/**
 * @brief Assemble global properties for solid material
 * @param elem_offset offset of element index in global array
 * @param name name of the property to assemble
 * @param glob_data pointer to global data array, shape(nelmnts,NGLLEM)
 */
void MaterialSolid ::
assemble_global_properties(
    int elem_offset,
    const std::string &name,
    Real *__restrict glob_data)
{
    using namespace constants;
    if(valid_properties_.find(name) == valid_properties_.end()) {
        throw std::runtime_error("MaterialSolid::assemble_global_properties error: invalid property name!");
    }

    // loop over all elements
    for(int ispec = 0; ispec < nelmnts; ispec ++) {
    for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
        size_t idx_glob = (elem_offset + ispec) * NGLLEM + igll3;
        Real value;
        if(name == "rho") {
            // density
            value = xrho(ispec,igll3);
        }
        else if(name == "vp") {
            // P wave velocity (approximate for anisotropic)
            Real kappa = xkappa(ispec,igll3);
            Real mu = xmu(ispec,igll3);
            Real rho = xrho(ispec,igll3);
            value = std::sqrt((kappa + 4.0 * mu / 3.0) / rho);
        }
        else if(name == "vs") {
            // S wave velocity (approximate for anisotropic)
            Real mu = xmu(ispec,igll3);
            Real rho = xrho(ispec,igll3);
            value = std::sqrt(mu / rho);
        }
        else if(name.substr(0,1) == "c") {
            // stiffness coefficients
            int cij_index = -1;
            if(name == "c11") cij_index = 0;
            else if(name == "c12") cij_index = 1;
            else if(name == "c13") cij_index = 2;
            else if(name == "c14") cij_index = 3;
            else if(name == "c15") cij_index = 4;
            else if(name == "c16") cij_index = 5;
            else if(name == "c22") cij_index = 6;
            else if(name == "c23") cij_index = 7;
            else if(name == "c24") cij_index = 8;
            else if(name == "c25") cij_index = 9;
            else if(name == "c26") cij_index = 10;
            else if(name == "c33") cij_index = 11;
            else if(name == "c34") cij_index = 12;
            else if(name == "c35") cij_index = 13;
            else if(name == "c36") cij_index = 14;
            else if(name == "c44") cij_index = 15;
            else if(name == "c45") cij_index = 16;
            else if(name == "c46") cij_index = 17;
            else if(name == "c55") cij_index = 18;
            else if(name == "c56") cij_index = 19;
            else if(name == "c66") cij_index = 20;
            else {
                throw std::runtime_error("MaterialSolid::assemble_global_properties error: invalid stiffness name!");
            }

            value = xcij(ispec,cij_index,igll3);
        }
        else if(name == "Qm") {
            // shear attenuation factor
            if(ATTENUATION)
                value = 1.0 / xQminv(ispec,igll3);
            else
                value = std::numeric_limits<Real>::infinity();
        }
        else if(name == "Qk") {
            // bulk attenuation factor
            if(ATTENUATION) {
                value = 1.0 / xQkinv(ispec,igll3);
            }
            else {
                value = std::numeric_limits<Real>::infinity();
            }
        }
        else {
            value = std::numeric_limits<Real>::quiet_NaN();
        }
        // set value 
        glob_data[idx_glob] = value;
    }}
}

/**
 * @brief Assemble a global property array from all material in the library
 * @param name The name of the property to assemble
 * @param glob_data Pointer to the array where the global property data will be stored
 */
void MaterialDatabase :: 
assemble_global_property(
    const std::string &name,
    const Mesh &mesh,
    Real *glob_data) const
{

    if(valid_properties_.find(name) == valid_properties_.end()) {
        throw std::runtime_error("MaterialDatabase::assemble_global_property error: invalid property name!");
    }

    // Every material assembles its own element range. The gravity (vacuum)
    // material stores nothing, so it reads its range from the mesh here: give
    // each material its global element count before handing it the offset.
    for(int id = 0; id < NMAT_MAX; id ++) {
        const auto mat_ptr = map_[id].get();
        if(mat_ptr == nullptr) continue;
        mat_ptr->nelmnts = mesh.elem_counts[id];
        mat_ptr->assemble_global_properties(
            mesh.elem_offset[id],
            name,
            glob_data);
    }

    // heat spans every element, so it writes at offset 0. It runs last and only
    // claims the heat-specific names, leaving the mechanical ones untouched.
    if(heat_ != nullptr) {
        heat_->assemble_global_properties(0, name, glob_data);
    }
}


} // namespace WaveSem3D
