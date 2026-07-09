#include "material/material.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"
#include "material/aniso_model.hpp"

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
    h_xrho = HostArray<Real,2>("MaterialSolid/xrho", nelmnts,NGLLEM);
    h_xkappa = HostArray<Real,2>("MaterialSolid/xkappa", nelmnts,NGLLEM);
    h_xmu = HostArray<Real,2>("MaterialSolid/xmu", nelmnts,NGLLEM);
    if(ANISOTROPY) {
        h_xcij = HostArray<Real,3>("MaterialSolid/xcij", nelmnts,21,NGLLEM);
        int nrot = 0;
        if(spherical) nrot = 9;
        h_rot_matrix = HostArray<Real,3>("MaterialSolid/rot_matrix", nelmnts,nrot,NGLLEM);
        // set value
        int ndim = nrot / NDIM;
        for(int ispec = 0; ispec < nelmnts; ispec ++){
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
                for(int i = 0; i < ndim; i++){
                    for(int j = 0; j < NDIM; j++){
                        if(i == j) 
                            h_rot_matrix(ispec,i*NDIM+j,igll3) = 1.0;
                        else
                            h_rot_matrix(ispec,i*NDIM+j,igll3) = 0.0;
                    }
                }
            }
        }
    }

    // attenuation
    ATTENUATION = att;
    if(ATTENUATION) {
        h_xQkinv = HostArray<Real,2>("MaterialSolid/xQkinv", nelmnts,NGLLEM);
        h_xQminv = HostArray<Real,2>("MaterialSolid/xQminv", nelmnts,NGLLEM);
        h_scale_kappa = HostArray<Real,2>("MaterialSolid/scale_kappa", nelmnts,NGLLEM);
        h_scale_mu = HostArray<Real,2>("MaterialSolid/scale_mu", nelmnts,NGLLEM);
        h_Dfactor_k = HostArray<Real,3>("MaterialSolid/Dfactor_k", nelmnts,NSLS,NGLLEM);
        h_Dfactor_m = HostArray<Real,3>("MaterialSolid/Dfactor_m", nelmnts,NSLS,NGLLEM);
    }
}

/**
 * @brief Rotate the stiffness tensor c21 between local and global coordinate systems
 * @param c21 The stiffness tensor to be rotated
 * @param to_global If true, rotate from local to global; otherwise, rotate from global to local
 */
void MaterialSolid::
rotate_cijkl(HostArray<Real,3> &c21, bool to_global) const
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
                    rot[i*NDIM+j] = h_rot_matrix(ispec,i*NDIM+j,igll3);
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
    h_xrho = HostArray<Real,2>("MaterialFluid/xrho", nelmnts,NGLLEM);
    h_xkappa = HostArray<Real,2>("MaterialFluid/xkappa", nelmnts,NGLLEM);
    if(ATTENUATION) {
        h_xQkinv = HostArray<Real,2>("MaterialFluid/xQkinv", nelmnts,NGLLEM);
        h_scale_kappa = HostArray<Real,2>("MaterialFluid/scale_kappa", nelmnts,NGLLEM);
        h_Dfactor_k = HostArray<Real,3>("MaterialFluid/Dfactor_k", nelmnts,NSLS,NGLLEM);
    }
}

void MaterialSolid::
to_device()
{
    using namespace constants;

    xrho = Array<Real,2>("MaterialSolid/xrho", nelmnts, NGLLEM);
    xkappa = Array<Real,2>("MaterialSolid/xkappa", nelmnts, NGLLEM);
    xmu = Array<Real,2>("MaterialSolid/xmu", nelmnts, NGLLEM);
    Kokkos::deep_copy(xrho, h_xrho);
    Kokkos::deep_copy(xkappa, h_xkappa);
    Kokkos::deep_copy(xmu, h_xmu);

    if(ANISOTROPY) {
        xcij = Array<Real,3>("MaterialSolid/xcij", nelmnts, 21, NGLLEM);
        Kokkos::deep_copy(xcij, h_xcij);

        rot_matrix = Array<Real,3>(
            "MaterialSolid/rot_matrix",
            h_rot_matrix.extent(0),
            h_rot_matrix.extent(1),
            h_rot_matrix.extent(2)
        );
        Kokkos::deep_copy(rot_matrix, h_rot_matrix);
    }

    if(ATTENUATION) {
        xQkinv = Array<Real,2>("MaterialSolid/xQkinv", nelmnts, NGLLEM);
        xQminv = Array<Real,2>("MaterialSolid/xQminv", nelmnts, NGLLEM);
        scale_kappa = Array<Real,2>("MaterialSolid/scale_kappa", nelmnts, NGLLEM);
        scale_mu = Array<Real,2>("MaterialSolid/scale_mu", nelmnts, NGLLEM);
        Dfactor_k = Array<Real,3>("MaterialSolid/Dfactor_k", nelmnts, NSLS, NGLLEM);
        Dfactor_m = Array<Real,3>("MaterialSolid/Dfactor_m", nelmnts, NSLS, NGLLEM);

        Kokkos::deep_copy(xQkinv, h_xQkinv);
        Kokkos::deep_copy(xQminv, h_xQminv);
        Kokkos::deep_copy(scale_kappa, h_scale_kappa);
        Kokkos::deep_copy(scale_mu, h_scale_mu);
        Kokkos::deep_copy(Dfactor_k, h_Dfactor_k);
        Kokkos::deep_copy(Dfactor_m, h_Dfactor_m);
    }
}

void MaterialFluid::
to_device()
{
    using namespace constants;

    xrho = Array<Real,2>("MaterialFluid/xrho", nelmnts, NGLLEM);
    xkappa = Array<Real,2>("MaterialFluid/xkappa", nelmnts, NGLLEM);
    Kokkos::deep_copy(xrho, h_xrho);
    Kokkos::deep_copy(xkappa, h_xkappa);

    if(ATTENUATION) {
        xQkinv = Array<Real,2>("MaterialFluid/xQkinv", nelmnts, NGLLEM);
        scale_kappa = Array<Real,2>("MaterialFluid/scale_kappa", nelmnts, NGLLEM);
        Dfactor_k = Array<Real,3>("MaterialFluid/Dfactor_k", nelmnts, NSLS, NGLLEM);

        Kokkos::deep_copy(xQkinv, h_xQkinv);
        Kokkos::deep_copy(scale_kappa, h_scale_kappa);
        Kokkos::deep_copy(Dfactor_k, h_Dfactor_k);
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
                cij[i] = h_xcij(ispec,i,igll3);
            }
            // voigt average
            voigt_model(cij,kappa,mu);
            // store back
            h_xkappa(ispec,igll3) = kappa;
            h_xmu(ispec,igll3) = mu;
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
            Real rho = h_xrho(ispec,igll3);
            Real vp_modulus,vs_modulus,vp,vs;
            Real qk = 9999., qm = 9999.;
            vp_modulus = h_xkappa(ispec,igll3) + 4.0 / 3.0 * h_xmu(ispec,igll3);
            vs_modulus = h_xmu(ispec,igll3);

            if(ATTENUATION) {
                qk = 1. / h_xQkinv(ispec,igll3);
                qm = 1. / h_xQminv(ispec,igll3);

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
            Real rho = h_xrho(ispec,igll3);
            Real kappa = h_xkappa(ispec,igll3);
            Real vp = std::sqrt(kappa / rho);
            Real qk = 9999.;
            if(ATTENUATION) {
                qk = 1. / h_xQkinv(ispec,igll3);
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
    apply_scale(h_xrho.data(), h_xrho.size(), scale_rho);


    // rescale modulus
    if(ANISOTROPY){
        apply_scale(h_xcij.data(), h_xcij.size(), scale_modulus);
    }
    else{
        apply_scale(h_xkappa.data(), h_xkappa.size(), scale_modulus);
        apply_scale(h_xmu.data(), h_xmu.size(), scale_modulus);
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

    apply_scale(h_xrho.data(), h_xrho.size(), scale_rho);
    apply_scale(h_xkappa.data(), h_xkappa.size(), scale_modulus);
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
    for(size_t i = 0; i < h_xrho.size(); i++){
        rho_avg += h_xrho.data()[i];
    }
    rho_avg /= h_xrho.size();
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
                avg_c += std::abs(h_xcij(ispec,i,igll3));
            }
            avg_c /= 21.;
        }
        else {
            double kappa = h_xkappa(ispec,igll3);
            double mu = h_xmu(ispec,igll3);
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
    for(size_t i = 0; i < h_xrho.size(); i++){
        rho_avg += h_xrho.data()[i];
    }
    rho_avg /= h_xrho.size();
    scale_rho = get_mpi_mean(rho_avg);

    // loop over all elements to get modulus
    double modulus = 0.;
    double n = 0.;
    for(int ispec = 0; ispec < nelmnts; ispec ++){
    for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
        double kappa = h_xkappa(ispec,igll3);

        // renew
        n += 1;
        modulus += kappa;
    }}

    // global average
    scale_modulus = get_mpi_mean(modulus / n);
}
} // namespace WaveSem3D
