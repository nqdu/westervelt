#include "database/material.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"
#include "constants.hpp"
#include "database/aniso_model.hpp"

#include <yaml-cpp/yaml.h>
#include <set>
#include <fmt/base.h>
#include <cmath>
#include <algorithm>

namespace WaveSem3D
{

/**
 * @brief Initialize solid material properties
 * 
 * @param nelmnts_in number of elements
 * @param aniso is anisotropic
 * @param att has attenuation
 * @param spherical is spherical coordinates
 * @param nsls number of standard linear solids, ignored unless att
 */
void MaterialSolid::
initialize(int nelmnts_in,bool aniso,bool att,
            bool spherical,int nsls)
{
    using namespace constants;
    nelmnts = nelmnts_in;
    ANISOTROPY = aniso;
    ATTENUATION = att;
    SPHERICAL = spherical;
    nsls_att = att ? nsls : 0;

    // allocate arrays
    xrho = pool_.addHost<Real>("MaterialSolid/xrho", nelmnts,NGLLEM);
    xkappa = pool_.addHost<Real>("MaterialSolid/xkappa", nelmnts,NGLLEM);
    xmu = pool_.addHost<Real>("MaterialSolid/xmu", nelmnts,NGLLEM);
    if(ANISOTROPY) {
        xcij = pool_.addHost<Real>("MaterialSolid/xcij", nelmnts,21,NGLLEM);
        rot_matrix = pool_.addHost<Real>("MaterialSolid/rot_matrix", nelmnts,NDIM*NDIM,NGLLEM);
        // set value
        for(int ispec = 0; ispec < nelmnts; ispec ++){
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
                for(int i = 0; i < NDIM; i++){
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
        xQkinv = pool_.addHost<Real>("MaterialSolid/xQkinv", nelmnts,NGLLEM);
        xQminv = pool_.addHost<Real>("MaterialSolid/xQminv", nelmnts,NGLLEM);
        scale_kappa = pool_.addHost<Real>("MaterialSolid/scale_kappa", nelmnts,NGLLEM);
        scale_mu = pool_.addHost<Real>("MaterialSolid/scale_mu", nelmnts,NGLLEM);
        Dfactor_k = pool_.addHost<Real>("MaterialSolid/Dfactor_k", nelmnts,nsls_att,NGLLEM);
        Dfactor_m = pool_.addHost<Real>("MaterialSolid/Dfactor_m", nelmnts,nsls_att,NGLLEM);
        tau_ref_sls.assign(nsls_att, 0);
        w_sls.assign(nsls_att, 0);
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

/**
 * @brief Initialize fluid material properties
 *
 * @param nelmnts_in number of elements
 * @param att has attenuation
 * @param nsls number of standard linear solids, ignored unless att
 * @param model the law the SLS series represents; only meaningful with att,
 *              POWER_LAW additionally allocates xalpha0
 */
void MaterialFluid::
initialize(int nelmnts_in,bool att,int nsls,FluidAttModel model)
{
    using namespace constants;
    nelmnts = nelmnts_in;
    ATTENUATION = att;
    nsls_att = att ? nsls : 0;
    att_model = att ? model : FluidAttModel::CONSTANT_Q;

    // resize arrays
    xrho = pool_.addHost<Real>("MaterialFluid/xrho", nelmnts,NGLLEM);
    xkappa = pool_.addHost<Real>("MaterialFluid/xkappa", nelmnts,NGLLEM);
    if(ATTENUATION) {
        xQkinv = pool_.addHost<Real>("MaterialFluid/xQkinv", nelmnts,NGLLEM);
        scale_kappa = pool_.addHost<Real>("MaterialFluid/scale_kappa", nelmnts,NGLLEM);
        Dfactor_k = pool_.addHost<Real>("MaterialFluid/Dfactor_k", nelmnts,nsls_att,NGLLEM);
        tau_ref_sls.assign(nsls_att, 0);
        w_sls.assign(nsls_att, 0);

        if(att_model == FluidAttModel::POWER_LAW) {
            xalpha0 = pool_.addHost<Real>("MaterialFluid/xalpha0", nelmnts,NGLLEM);
            std::fill(xalpha0.data_handle(), xalpha0.data_handle() + xalpha0.size(), (Real)0.);
        }
    }

    // beta is independent of attenuation (a lossless nonlinear fluid is legal),
    // and zero -- linear -- wherever the model does not give it
    xbeta = pool_.addHost<Real>("MaterialFluid/xbeta", nelmnts,NGLLEM);
    std::fill(xbeta.data_handle(), xbeta.data_handle() + xbeta.size(), (Real)0.);
}

/**
 * @brief NONLINEAR = beta != 0 at some point of some rank
 *
 * Global, not per rank: it decides whether the database carries a beta dataset,
 * and that write is collective.
 */
void MaterialFluid::
update_nonlinear_flag()
{
    int local = 0;
    for(size_t i = 0; i < xbeta.size(); i ++) {
        if(xbeta.data_handle()[i] != (Real)0.) {
            local = 1;
            break;
        }
    }
    int global = 0;
    mpi::allreduce(&local, &global, 1, MPI_MAX);
    NONLINEAR = (global != 0);
}

/**
 * @brief the gravity (vacuum) material stores nothing; only the element count
 *        is kept so the region can be visited.
 */
void MaterialGravity::
initialize(int nelmnts_in)
{
    nelmnts = nelmnts_in;
}

/**
 * @brief allocate heat material arrays. Heat covers the whole domain, so
 *        nelmnts_in is nelmnts_all.
 */
void MaterialHeat::
initialize(int nelmnts_in)
{
    using namespace constants;
    nelmnts = nelmnts_in;

    Cvxrho   = pool_.addHost<Real>("MaterialHeat/Cvxrho",   nelmnts, NGLLEM);
    xkappa_T = pool_.addHost<Real>("MaterialHeat/xkappa_T", nelmnts, NDIM, NGLLEM);
    xalpha_T = pool_.addHost<Real>("MaterialHeat/xalpha_T", nelmnts, NGLLEM);
}

/**
 * @brief allocate the optional off-diagonal conductivity (kxy, kxz, kyz), zeroed.
 *        Call after initialize(). Not persisted by the database I/O.
 */
void MaterialHeat::
allocate_offdiag()
{
    using namespace constants;
    xkappa_T_off = pool_.addHost<Real>("MaterialHeat/xkappa_T_off", nelmnts, NDIM, NGLLEM);
    detail::fill(xkappa_T_off, 0.0);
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

                // Report the UNRELAXED moduli, so vp/vs below are vp_U/vs_U.
                // Those are the speeds that matter: the analytic memory-variable
                // scheme is unconditionally stable in dt/tau, so the time step is
                // limited only by the CFL condition evaluated with c_U
                // (CPML.pdf sec. 7.6). The stored moduli are M(omega_0) at f_ref,
                // and set_sls_model(is_modulus = true) tabulates
                // scale = M_U / M(omega_0), so the solid MULTIPLIES by it.
                vp_modulus = scale_kappa(ispec,igll3) * xkappa(ispec,igll3)
                           + 4.0 / 3.0 * scale_mu(ispec,igll3) * xmu(ispec,igll3);
                vs_modulus = scale_mu(ispec,igll3) * xmu(ispec,igll3);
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
        fmt::print("min and max density = {:g} {:g}\n",info["min_rho"],info["max_rho"]);
        // the names say which modulus the speeds came from, since with
        // attenuation on min_vp/min_vs hold the UNRELAXED speeds
        fmt::print("min and max {} = {:g} {:g}\n",
                   ATTENUATION ? "vp_U" : "vp", info["min_vp"], info["max_vp"]);
        fmt::print("min and max {} = {:g} {:g}\n",
                   ATTENUATION ? "vs_U" : "vs", info["min_vs"], info["max_vs"]);
        if(ATTENUATION) {
            fmt::print("min and max Qkappa = {:g} {:g}\n",info["min_qk"],info["max_qk"]);
            fmt::print("min and max Qmu = {:g} {:g}\n",info["min_qm"],info["max_qm"]);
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
    info["min_alpha0"] = std::numeric_limits<double> ::infinity();
    info["max_alpha0"] = -std::numeric_limits<double> ::infinity();
    info["min_beta"] = std::numeric_limits<double> ::infinity();
    info["max_beta"] = -std::numeric_limits<double> ::infinity();
    const bool power_law = ATTENUATION && att_model == FluidAttModel::POWER_LAW;

    // loop over all elements
    for(int ispec = 0; ispec < nelmnts; ispec ++){
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            Real rho = xrho(ispec,igll3);
            Real kappa = xkappa(ispec,igll3);
            if(power_law) {
                info["min_alpha0"] = std::min(info["min_alpha0"], (double)xalpha0(ispec,igll3));
                info["max_alpha0"] = std::max(info["max_alpha0"], (double)xalpha0(ispec,igll3));
            }
            if(NONLINEAR) {
                info["min_beta"] = std::min(info["min_beta"], (double)xbeta(ispec,igll3));
                info["max_beta"] = std::max(info["max_beta"], (double)xbeta(ispec,igll3));
            }
            Real qk = 9999.;
            if(ATTENUATION) {
                qk = 1. / xQkinv(ispec,igll3);
                info["min_qk"] = std::min(info["min_qk"] ? info["min_qk"] : qk, (double)qk);
                info["max_qk"] = std::max(info["max_qk"] ? info["max_qk"] : qk, (double)qk);

                // Report the UNRELAXED modulus, so vp below is vp_U -- the speed
                // the CFL limit sees (CPML.pdf sec. 7.6). The fluid fits the
                // COMPLIANCE, so set_sls_model(is_modulus = false) tabulates
                // scale_kappa = J_U / J_0 with J_0 = 1/kappa; the unrelaxed
                // modulus is kappa / scale_kappa. The fluid DIVIDES by the stored
                // modulus where the solid multiplies (attenuation_model.cpp).
                kappa = kappa / scale_kappa(ispec,igll3);
            }
            Real vp = std::sqrt(kappa / rho);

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
    info["min_alpha0"] = get_global_minmax(info["min_alpha0"], true);
    info["max_alpha0"] = get_global_minmax(info["max_alpha0"], false);
    info["min_beta"] = get_global_minmax(info["min_beta"], true);
    info["max_beta"] = get_global_minmax(info["max_beta"], false);

    // display
    if(disp && myrank == 0) {
        fmt::print("\nFluid Material:\n");
        fmt::print("min and max density = {:g} {:g}\n",info["min_rho"],info["max_rho"]);
        // with attenuation on min_vp/max_vp hold the UNRELAXED speed
        fmt::print("min and max {} = {:g} {:g}\n",
                   ATTENUATION ? "vp_U" : "vp", info["min_vp"], info["max_vp"]);
        if(ATTENUATION) {
            // for the power law Q is derived, Q^-1(omega_0) of the restored model
            fmt::print("min and max Qkappa{} = {:g} {:g}\n",
                       power_law ? " (at f_ref, derived)" : "",
                       info["min_qk"],info["max_qk"]);
        }
        if(power_law) {
            fmt::print("power-law attenuation: y0 = {:g}, f_ref = {:g} Hz\n", y0_att, f_ref_att);
            fmt::print("min and max alpha0 = {:g} {:g}\n",info["min_alpha0"],info["max_alpha0"]);
        }
        if(NONLINEAR) {
            fmt::print("min and max beta = {:g} {:g}\n",info["min_beta"],info["max_beta"]);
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
 * @brief rescale solid material properties using config.yaml [scaling].
 * @param to_nodim if true, physical -> nondimensional, else nondimensional -> physical
 */
void MaterialSolid::
rescale(bool to_nodim)
{
    const MaterialScaling s = read_scaling_from_config();
    Real scale_rho     = s.density;
    Real scale_modulus = s.modulus;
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
rescale(bool to_nodim)
{
    const MaterialScaling s = read_scaling_from_config();
    Real scale_rho     = s.density;
    Real scale_modulus = s.modulus;
    if(to_nodim){
        scale_rho = 1. / scale_rho;
        scale_modulus = 1. / scale_modulus;
    }

    apply_scale(xrho.data_handle(), xrho.size(), scale_rho);
    apply_scale(xkappa.data_handle(), xkappa.size(), scale_modulus);

    // alpha0 is an inverse length: nondimensional alpha0' = alpha0 * L. xbeta is
    // dimensionless and stays physical, see its declaration in material.hpp.
    if(xalpha0.size() > 0) {
        const Real scale_alpha = to_nodim ? SCALE_LENGTH : (Real)1. / SCALE_LENGTH;
        apply_scale(xalpha0.data_handle(), xalpha0.size(), scale_alpha);
    }
}

/**
 * @brief min/max summary of the gravity (vacuum) material: nothing is stored,
 *        its density is zero by construction.
 */
std::map<std::string, double> MaterialGravity::
get_info(bool disp) const
{
    std::map<std::string, double> info;
    info["min_rho"] = 0.0;
    info["max_rho"] = 0.0;
    if(disp && mpi::rank() == 0) {
        fmt::print("\nGravity (vacuum) Material: rho = 0 (nothing stored)\n");
    }
    return info;
}

/**
 * @brief the gravity material has nothing to rescale.
 */
void MaterialGravity::
rescale(bool /*to_nodim*/)
{
}

/**
 * @brief min/max summary of the heat material properties (Cv*rho, thermal
 *        conductivity, thermal expansion), reduced across MPI ranks.
 */
std::map<std::string, double> MaterialHeat::
get_info(bool disp) const
{
    using namespace constants;
    std::map<std::string, double> info;
    int myrank = mpi::rank();

    info["min_Cvrho"]   =  std::numeric_limits<double>::infinity();
    info["max_Cvrho"]   = -std::numeric_limits<double>::infinity();
    info["min_kappa_T"] =  std::numeric_limits<double>::infinity();
    info["max_kappa_T"] = -std::numeric_limits<double>::infinity();
    info["min_alpha_T"] =  std::numeric_limits<double>::infinity();
    info["max_alpha_T"] = -std::numeric_limits<double>::infinity();

    // loop over all elements
    for(int ispec = 0; ispec < nelmnts; ispec ++){
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            double cv = Cvxrho(ispec,igll3);
            info["min_Cvrho"] = std::min(info["min_Cvrho"], cv);
            info["max_Cvrho"] = std::max(info["max_Cvrho"], cv);
            for(int k = 0; k < 3; k ++){
                double kap = xkappa_T(ispec,k,igll3);
                info["min_kappa_T"] = std::min(info["min_kappa_T"], kap);
                info["max_kappa_T"] = std::max(info["max_kappa_T"], kap);
            }
            double al = xalpha_T(ispec,igll3);
            info["min_alpha_T"] = std::min(info["min_alpha_T"], al);
            info["max_alpha_T"] = std::max(info["max_alpha_T"], al);
        }
    }

    // gather info from all ranks
    info["min_Cvrho"]   = get_global_minmax(info["min_Cvrho"],   true);
    info["max_Cvrho"]   = get_global_minmax(info["max_Cvrho"],   false);
    info["min_kappa_T"] = get_global_minmax(info["min_kappa_T"], true);
    info["max_kappa_T"] = get_global_minmax(info["max_kappa_T"], false);
    info["min_alpha_T"] = get_global_minmax(info["min_alpha_T"], true);
    info["max_alpha_T"] = get_global_minmax(info["max_alpha_T"], false);

    // display
    if(disp && myrank == 0) {
        fmt::print("\nHeat Material:\n");
        fmt::print("reference temperature T0 = {:g}\n", T0);
        fmt::print("min and max Cv*rho = {:g} {:g}\n", info["min_Cvrho"], info["max_Cvrho"]);
        fmt::print("min and max thermal conductivity = {:g} {:g}\n",
                   info["min_kappa_T"], info["max_kappa_T"]);
        fmt::print("min and max thermal expansion = {:g} {:g}\n",
                   info["min_alpha_T"], info["max_alpha_T"]);
    }

    return info;
}

/**
 * @brief rescale heat material properties.
 *
 * The conductivity factor is derived, not configured: it is fixed by the
 * requirement that the heat equation keep its form under the same time scale
 * the wave solvers use. The expansion factor is derived too: alpha multiplies a
 * temperature to give a strain, so it scales as 1/Theta. See heat_scales().
 *
 * @param to_nodim if true, physical -> nondimensional, else nondimensional -> physical
 */
void MaterialHeat::
rescale(bool to_nodim)
{
    const HeatScaling h = heat_scales(read_scaling_from_config(), SCALE_LENGTH);
    Real scale_Cvrho = h.rhocv;
    Real scale_kappa = h.k;
    Real scale_alpha = h.alpha;
    if(to_nodim){
        scale_Cvrho = 1. / scale_Cvrho;
        scale_kappa = 1. / scale_kappa;
        scale_alpha = 1. / scale_alpha;
    }

    apply_scale(Cvxrho.data_handle(),   Cvxrho.size(),   scale_Cvrho);
    apply_scale(xkappa_T.data_handle(), xkappa_T.size(), scale_kappa);
    apply_scale(xkappa_T_off.data_handle(), xkappa_T_off.size(), scale_kappa); // empty unless allocated
    apply_scale(xalpha_T.data_handle(), xalpha_T.size(), scale_alpha);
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
