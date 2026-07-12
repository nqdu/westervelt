#include "database/material.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"
#include "database/aniso_model.hpp"

#include <set>
#include <fmt/core.h>

namespace WaveSem3D
{

/**
 * @brief Initialize solid material properties
 * 
 * @param nelmnts_in number of elements
 * @param aniso is anisotropic
 * @param att has attenuation
 * @param spherical is spherical coordinates
 * @param scale_rho scale factor for density
 * @param scale_modulus scale factor for modulus
 */
void MaterialSolid::
initialize(int nelmnts_in,bool aniso,bool att,
            bool spherical)
{
    using namespace constants;
    nelmnts = nelmnts_in;
    ANISOTROPY = aniso;
    ATTENUATION = att;
    SPHERICAL = spherical;

    // allocate arrays
    xrho = dm_host_.add<Real>("MaterialSolid/xrho", nelmnts,NGLLEM);
    xkappa = dm_host_.add<Real>("MaterialSolid/xkappa", nelmnts,NGLLEM);
    xmu = dm_host_.add<Real>("MaterialSolid/xmu", nelmnts,NGLLEM);
    if(ANISOTROPY) {
        xcij = dm_host_.add<Real>("MaterialSolid/xcij", nelmnts,21,NGLLEM);
        int nrot = 0;
        if(spherical) nrot = 9;
        rot_matrix = dm_host_.add<Real>("MaterialSolid/rot_matrix", nelmnts,nrot,NGLLEM);
        // set value
        int ndim = nrot / NDIM;
        for(int ispec = 0; ispec < nelmnts; ispec ++){
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
                for(int i = 0; i < ndim; i++){
                    for(int j = 0; j < NDIM; j++){
                        if(i == j) 
                            rot_matrix(ispec,i*NDIM+j,igll3) = 1.0;
                        else
                            rot_matrix(ispec,i*NDIM+j,igll3) = 0.0;
                    }
                }
            }
        }
    }

    // attenuation
    ATTENUATION = att;
    if(ATTENUATION) {
        xQkinv = dm_host_.add<Real>("MaterialSolid/xQkinv", nelmnts,NGLLEM);
        xQminv = dm_host_.add<Real>("MaterialSolid/xQminv", nelmnts,NGLLEM);
        scale_kappa = dm_host_.add<Real>("MaterialSolid/scale_kappa", nelmnts,NGLLEM);
        scale_mu = dm_host_.add<Real>("MaterialSolid/scale_mu", nelmnts,NGLLEM);
        Dfactor_k = dm_host_.add<Real>("MaterialSolid/Dfactor_k", nelmnts,NSLS,NGLLEM);
        Dfactor_m = dm_host_.add<Real>("MaterialSolid/Dfactor_m", nelmnts,NSLS,NGLLEM);
    }
}

/**
 * @brief Rotate the stiffness tensor c21 between local and global coordinate systems
 * @param c21 The stiffness tensor to be rotated
 * @param to_global If true, rotate from local to global; otherwise, rotate from global to local
 */
void MaterialSolid::
rotate_cijkl(View<Real,3> c21, bool to_global) const
{
    using namespace constants;

    // loop over all elements
    for(int ispec = 0; ispec < nelmnts; ispec ++){
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            Real c21_rotated[21];

            // copy c21 model
            for(int i = 0; i < 21; i++) {
                c21_rotated[i] = c21(ispec,i,igll3);
            }

            // get rotation matrix
            Real rot[NDIM*NDIM];
            for(int i = 0; i < NDIM; i++){
                for(int j = 0; j < NDIM; j++){
                    rot[i*NDIM+j] = rot_matrix(ispec,i*NDIM+j,igll3);
                }
            }
            // rotate
            rotate_cijkl_model(c21_rotated,rot,to_global);
           
            // store back
            for(int i = 0; i < 21; i++) {
                c21(ispec,i,igll3) = c21_rotated[i];
            }
        }
    }
}

void MaterialFluid::
initialize(int nelmnts_in,bool att)
{
    using namespace constants;
    nelmnts = nelmnts_in;
    ATTENUATION = att;

    // resize arrays
    xrho = dm_host_.add<Real>("MaterialFluid/xrho", nelmnts,NGLLEM);
    xkappa = dm_host_.add<Real>("MaterialFluid/xkappa", nelmnts,NGLLEM);
    if(ATTENUATION) {
        xQkinv = dm_host_.add<Real>("MaterialFluid/xQkinv", nelmnts,NGLLEM);
        scale_kappa = dm_host_.add<Real>("MaterialFluid/scale_kappa", nelmnts,NGLLEM);
        Dfactor_k = dm_host_.add<Real>("MaterialFluid/Dfactor_k", nelmnts,NSLS,NGLLEM);
    }
}

static double
get_global_minmax(double local_min, bool min) 
{
    double global_min;
    if(min)
        mpi::allreduce(&local_min, &global_min, 1, MPI_MIN);
    else
        mpi::allreduce(&local_min, &global_min, 1, MPI_MAX);
    return global_min;
}

/**
 * @brief Perform Voigt averaging on the solid material properties when anisotropy is enabled
 */
void MaterialSolid ::create_voigt_average()
{
    using namespace constants;

    if(!ANISOTROPY) return;

    // loop over all elements
    for(int ispec = 0; ispec < nelmnts; ispec ++){
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            double kappa,mu;
            Real cij[21];
            // get model
            for(int i = 0; i < 21; i++) {
                cij[i] = xcij(ispec,i,igll3);
            }
            // voigt average
            voigt_model(cij,kappa,mu);
            // store back
            xkappa(ispec,igll3) = kappa;
            xmu(ispec,igll3) = mu;
        }
    }
}

/**
 * @brief Get information about the material properties
 * @param disp Whether to display the information
 * @return A map containing the material property information
 */
std::map<std::string, double> MaterialSolid::
get_info(bool disp) const
{
    using namespace constants;
    std::map<std::string, double> info; 

    using constants:: NGLLEM;
    int myrank = mpi::rank();

    // initialize
    info["min_vp"] = std::numeric_limits<double> ::infinity();;
    info["max_vp"] = -std::numeric_limits<double> ::infinity();;
    info["min_vs"] = std::numeric_limits<double> ::infinity();;
    info["max_vs"] = -std::numeric_limits<double> ::infinity();
    info["min_rho"] = std::numeric_limits<double> ::infinity();;
    info["max_rho"] = -std::numeric_limits<double> ::infinity();
    info["min_qk"] = std::numeric_limits<double> ::infinity();
    info["max_qk"] = -std::numeric_limits<double> ::infinity();
    info["min_qm"] = std::numeric_limits<double> ::infinity();;
    info["max_qm"] = -std::numeric_limits<double> ::infinity();

    // loop over all elements
    for(int ispec = 0; ispec < nelmnts; ispec ++){
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            Real rho = xrho(ispec,igll3);
            Real vp_modulus,vs_modulus,vp,vs;
            Real qk = 9999., qm = 9999.;
            vp_modulus = xkappa(ispec,igll3) + 4.0 / 3.0 * xmu(ispec,igll3);
            vs_modulus = xmu(ispec,igll3);

            if(ATTENUATION) {
                qk = 1. / xQkinv(ispec,igll3);
                qm = 1. / xQminv(ispec,igll3);

                info["min_qk"] = std::min(info["min_qk"] ? info["min_qk"] : qk, (double)qk);
                info["max_qk"] = std::max(info["max_qk"] ? info["max_qk"] : qk, (double)qk);
                info["min_qm"] = std::min(info["min_qm"] ? info["min_qm"] : qm, (double)qm);
                info["max_qm"] = std::max(info["max_qm"] ? info["max_qm"] : qm, (double)qm);
            }
            vs = std::sqrt(vs_modulus / rho);
            vp = std::sqrt(vp_modulus / rho);

            // update info
            info["min_vp"] = std::min(info["min_vp"] ? info["min_vp"] : vp, (double)vp);
            info["max_vp"] = std::max(info["max_vp"] ? info["max_vp"] : vp, (double)vp);
            info["min_vs"] = std::min(info["min_vs"] ? info["min_vs"] : vs, (double)vs);
            info["max_vs"] = std::max(info["max_vs"] ? info["max_vs"] : vs, (double)vs);
            info["min_rho"] = std::min(info["min_rho"] ? info["min_rho"] : rho, (double)rho);
            info["max_rho"] = std::max(info["max_rho"] ? info["max_rho"] : rho, (double)rho);
        }
    }

    // gather info from all ranks
    info["min_vp"] = get_global_minmax(info["min_vp"], true);
    info["max_vp"] = get_global_minmax(info["max_vp"], false);
    info["min_vs"] = get_global_minmax(info["min_vs"], true);
    info["max_vs"] = get_global_minmax(info["max_vs"], false);
    info["min_rho"] = get_global_minmax(info["min_rho"], true);
    info["max_rho"] = get_global_minmax(info["max_rho"], false);

    if(ATTENUATION) {
        info["min_qk"] = get_global_minmax(info["min_qk"], true);
        info["max_qk"] = get_global_minmax(info["max_qk"], false);
        info["min_qm"] = get_global_minmax(info["min_qm"], true);
        info["max_qm"] = get_global_minmax(info["max_qm"], false);
    }

    // display
    if(disp && myrank == 0) {
        fmt::print("\nSolid Material:\n");
        fmt::print("min and max density = {} {}\n",info["min_rho"],info["max_rho"]);
        fmt::print("min and max vp = {} {}\n",info["min_vp"],info["max_vp"]);
        fmt::print("min and max vs = {} {}\n",info["min_vs"],info["max_vs"]);
        if(ATTENUATION) {
            fmt::print("min and max Qkappa = {} {}\n",info["min_qk"],info["max_qk"]);
            fmt::print("min and max Qmu = {} {}\n",info["min_qm"],info["max_qm"]);
        }
        fmt::print("\n");
    }

    return info;
}

/**
 * @brief get information about the fluid material properties
 * @param disp Whether to display the information
 * @return A map containing the material property information
 */
std::map<std::string, double> MaterialFluid::
get_info(bool disp) const
{
    using namespace constants;
    std::map<std::string, double> info;
    using constants:: NGLLEM;
    int myrank = mpi::rank();
    // initialize
    info["min_vp"] = std::numeric_limits<double> ::infinity();;
    info["max_vp"] = -std::numeric_limits<double> ::infinity();;
    info["min_rho"] = std::numeric_limits<double> ::infinity();;
    info["max_rho"] = -std::numeric_limits<double> ::infinity();
    info["min_qk"] = std::numeric_limits<double> ::infinity();
    info["max_qk"] = -std::numeric_limits<double> ::infinity();

    // loop over all elements
    for(int ispec = 0; ispec < nelmnts; ispec ++){
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            Real rho = xrho(ispec,igll3);
            Real kappa = xkappa(ispec,igll3);
            Real vp = std::sqrt(kappa / rho);
            Real qk = 9999.;
            if(ATTENUATION) {
                qk = 1. / xQkinv(ispec,igll3);
                info["min_qk"] = std::min(info["min_qk"] ? info["min_qk"] : qk, (double)qk);
                info["max_qk"] = std::max(info["max_qk"] ? info["max_qk"] : qk, (double)qk);
            }

            // update info
            info["min_vp"] = std::min(info["min_vp"] ? info["min_vp"] : vp, (double)vp);
            info["max_vp"] = std::max(info["max_vp"] ? info["max_vp"] : vp, (double)vp);
            info["min_rho"] = std::min(info["min_rho"] ? info["min_rho"] : rho, (double)rho);
            info["max_rho"] = std::max(info["max_rho"] ? info["max_rho"] : rho, (double)rho); 
        }
    }

    // gather info from all ranks
    info["min_vp"] = get_global_minmax(info["min_vp"], true);
    info["max_vp"] = get_global_minmax(info["max_vp"], false);
    info["min_rho"] = get_global_minmax(info["min_rho"], true);
    info["max_rho"] = get_global_minmax(info["max_rho"], false);
    info["min_qk"] = get_global_minmax(info["min_qk"], true);
    info["max_qk"] = get_global_minmax(info["max_qk"], false);

    // display
    if(disp && myrank == 0) {
        fmt::print("\nFluid Material:\n");
        fmt::print("min and max density = {} {}\n",info["min_rho"],info["max_rho"]);
        fmt::print("min and max vp = {} {}\n",info["min_vp"],info["max_vp"]);
        if(ATTENUATION) {
            fmt::print("min and max Qkappa = {} {}\n",info["min_qk"],info["max_qk"]);
        }
    }

    return info;
}

static void 
apply_scale(Real *value,size_t n, Real scale) {
    for(size_t i = 0; i < n; i++){
        value[i] *= scale;
    }
};

/**
 * @brief rescale material properties to dimension/less database values

 * @param to_nodim if true, rescale to dimensionless, else rescale to physical
 */
void MaterialSolid::
rescale(Real scale_rho, Real scale_modulus, bool to_nodim)
{
    if(to_nodim){
        scale_rho = 1. / scale_rho;
        scale_modulus = 1. / scale_modulus;
    }

    // rescale density
    apply_scale(xrho.data_handle(), xrho.size(), scale_rho);


    // rescale modulus
    if(ANISOTROPY){
        apply_scale(xcij.data_handle(), xcij.size(), scale_modulus);
    }
    else{
        apply_scale(xkappa.data_handle(), xkappa.size(), scale_modulus);
        apply_scale(xmu.data_handle(), xmu.size(), scale_modulus);
    }
}

/**
 * @brief rescale fluid material properties to dimension/less database values
 * @param to_nodim if true, rescale to dimensionless, else rescale to physical
 */
void MaterialFluid::
rescale(Real scale_rho, Real scale_modulus, bool to_nodim)
{
    if(to_nodim){
        scale_rho = 1. / scale_rho;
        scale_modulus = 1. / scale_modulus;
    }

    apply_scale(xrho.data_handle(), xrho.size(), scale_rho);
    apply_scale(xkappa.data_handle(), xkappa.size(), scale_modulus);
}

static Real 
get_mpi_mean(double val) {
    double local_sum = val;
    double global_sum;
    mpi::sum_all(&local_sum, &global_sum, 1);
    return global_sum / mpi::size();
};

/**
 * @brief get scale factors for density and modulus
 * @param scale_rho 
 * @param scale_modulus 
 */
void MaterialSolid::
get_quantity_scale(Real &scale_rho, 
               Real &scale_modulus) const
{
    // for density
    double rho_avg = 0.;
    for(size_t i = 0; i < xrho.size(); i++){
        rho_avg += xrho.data_handle()[i];
    }
    rho_avg /= xrho.size();
    scale_rho = get_mpi_mean(rho_avg);

    // loop over all elements to get modulus
    double modulus = 0.;
    double n = 0.;
    for(int ispec = 0; ispec < nelmnts; ispec ++){
    for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
        double avg_c;
        if(ANISOTROPY){
            avg_c = 0.;
            for(int i = 0; i < 21; i++) {
                avg_c += std::abs(xcij(ispec,i,igll3));
            }
            avg_c /= 21.;
        }
        else {
            double kappa = xkappa(ispec,igll3);
            double mu = xmu(ispec,igll3);
            avg_c = (kappa + 4.0 /3 * mu) * 0.5;
        }

        // renew
        n += 1;
        modulus += avg_c;
    }}

    // global average
    scale_modulus = get_mpi_mean(modulus / n);
}


/**
 * @brief get scale factors for density and modulus
 * @param scale_rho 
 * @param scale_modulus 
 */
void MaterialFluid::
get_quantity_scale(Real &scale_rho, 
               Real &scale_modulus) const
{
    // for density
    double rho_avg = 0.;
    for(size_t i = 0; i < xrho.size(); i++){
        rho_avg += xrho.data_handle()[i];
    }
    rho_avg /= xrho.size();
    scale_rho = get_mpi_mean(rho_avg);

    // loop over all elements to get modulus
    double modulus = 0.;
    double n = 0.;
    for(int ispec = 0; ispec < nelmnts; ispec ++){
    for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
        double kappa = xkappa(ispec,igll3);

        // renew
        n += 1;
        modulus += kappa;
    }}

    // global average
    scale_modulus = get_mpi_mean(modulus / n);
}
} // namespace WaveSem3D
