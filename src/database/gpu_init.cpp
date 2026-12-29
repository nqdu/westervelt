#include "database/material.hpp"
#include "database/database.hpp"
#include "constants.hpp"
#include "share/gpu/gpu.hpp"

namespace WaveSem3D {


/**
 * @brief transfer solid material data to GPU
 */
void MaterialSolid :: 
to_device() 
{

    // load constants
    using namespace constants;

    if(!gpu::GPU_MODE) {
        // set device mirror to host data
        d_xrho = xrho;
        d_xkappa = xkappa;
        d_xmu = xmu;
        d_xcij = xcij;
        d_rot_matrix = rot_matrix;
        d_xQkinv = xQkinv;
        d_xQminv = xQminv;
        d_scale_kappa = scale_kappa;
        d_scale_mu = scale_mu;
        d_Dfactor_k = Dfactor_k;
        d_Dfactor_m = Dfactor_m;
    }
    else {

        int N = gpu::NGLL3PAD;

        // allocate space and copy. The aniso/attenuation arrays are only
        // allocated on the host when the corresponding feature is enabled (see
        // MaterialSolid::initialize), so mirror that here to keep the device
        // extents matching the host ones.
        d_xrho = pool_.addDevice<Real>("xrho", nelmnts, N);
        d_xkappa = pool_.addDevice<Real>("xkappa", nelmnts, N);
        d_xmu = pool_.addDevice<Real>("xmu", nelmnts, N);
        detail::deep_copy2D(d_xrho,xrho);
        detail::deep_copy2D(d_xkappa,xkappa);
        detail::deep_copy2D(d_xmu,xmu);

        if(ANISOTROPY) {
            d_xcij = pool_.addDevice<Real>("xcij", nelmnts, 21, N);
            detail::deep_copy2D(d_xcij,xcij);

            // rot_matrix is host-only: rotate_cijkl applies it at database time, so
            // xcij already reaches the solver in global coordinates and no kernel
            // reads the mirror. Only mirror it where a device consumer may appear.
            // NOTE the host side is always (nelmnts,NDIM*NDIM,NGLLEM) whenever
            // ANISOTROPY (initialize.cpp), so the extents must match that, not 0.
            if(SPHERICAL) {
                d_rot_matrix = pool_.addDevice<Real>("rot_matrix", nelmnts, NDIM*NDIM, N);
                detail::deep_copy2D(d_rot_matrix,rot_matrix);
            }
        }

        if(ATTENUATION) {
            d_xQkinv = pool_.addDevice<Real>("xQkinv", nelmnts, N);
            d_xQminv = pool_.addDevice<Real>("xQminv", nelmnts, N);
            d_scale_kappa = pool_.addDevice<Real>("scale_kappa", nelmnts, N);
            d_scale_mu = pool_.addDevice<Real>("scale_mu", nelmnts, N);
            d_Dfactor_k = pool_.addDevice<Real>("Dfactor_k", nelmnts, nsls_att, N);
            d_Dfactor_m = pool_.addDevice<Real>("Dfactor_m", nelmnts, nsls_att, N);
            detail::deep_copy2D(d_xQkinv,xQkinv);
            detail::deep_copy2D(d_xQminv,xQminv);
            detail::deep_copy2D(d_scale_kappa,scale_kappa);
            detail::deep_copy2D(d_scale_mu,scale_mu);
            detail::deep_copy2D(d_Dfactor_k,Dfactor_k);
            detail::deep_copy2D(d_Dfactor_m,Dfactor_m);
        }
    }

}

/**
 * @brief transfer fluid material data to GPU
 */
void MaterialFluid ::
to_device() 
{

    using namespace constants;

    if(!gpu::GPU_MODE) {
        // set device mirror to host data
        d_xrho = xrho;
        d_xkappa = xkappa;
        d_xQkinv = xQkinv;
        d_scale_kappa = scale_kappa;
        d_Dfactor_k = Dfactor_k;
        d_xalpha0 = xalpha0;
        d_xbeta = xbeta;
    }
    else {

        // allocate space and copy
        int N = gpu::NGLL3PAD;
        d_xrho = pool_.addDevice<Real>("xrho", nelmnts, N);
        d_xkappa = pool_.addDevice<Real>("xkappa", nelmnts, N);

        if(ATTENUATION) {
            d_xQkinv = pool_.addDevice<Real>("xQkinv", nelmnts, N);
            d_scale_kappa = pool_.addDevice<Real>("scale_kappa", nelmnts, N);
            d_Dfactor_k = pool_.addDevice<Real>("Dfactor_k", nelmnts, nsls_att, N);
        }

        // only where a kernel can read them: alpha0 for the power-law kernels,
        // beta for the nonlinear solve. Empty otherwise, like d_xQkinv without
        // attenuation, so a linear constant-Q run allocates nothing new.
        if(xalpha0.size() > 0) {
            d_xalpha0 = pool_.addDevice<Real>("xalpha0", nelmnts, N);
            detail::deep_copy2D(d_xalpha0,xalpha0);
        }
        if(NONLINEAR) {
            d_xbeta = pool_.addDevice<Real>("xbeta", nelmnts, N);
            detail::deep_copy2D(d_xbeta,xbeta);
        }

        // deep copy to device
        detail::deep_copy2D(d_xrho,xrho);
        detail::deep_copy2D(d_xkappa,xkappa);
        detail::deep_copy2D(d_xQkinv,xQkinv);
        detail::deep_copy2D(d_scale_kappa,scale_kappa);
        detail::deep_copy2D(d_Dfactor_k,Dfactor_k);
    }
}

/**
 * @brief the gravity (vacuum) material stores nothing to transfer.
 */
void MaterialGravity ::
to_device()
{
}

/**
 * @brief copy heat material data to device
 */
void MaterialHeat ::
to_device()
{
    using namespace constants;

    if(!gpu::GPU_MODE) {
        // set device mirror to host data
        d_Cvxrho   = Cvxrho;
        d_xkappa_T = xkappa_T;
        d_xalpha_T = xalpha_T;
        d_xkappa_T_off = xkappa_T_off; // empty unless allocated
    }
    else {
        // allocate padded device space and copy
        int N = gpu::NGLL3PAD;
        d_Cvxrho   = pool_.addDevice<Real>("Cvxrho",   nelmnts, N);
        d_xkappa_T = pool_.addDevice<Real>("xkappa_T", nelmnts, NDIM, N);
        d_xalpha_T = pool_.addDevice<Real>("xalpha_T", nelmnts, N);

        detail::deep_copy2D(d_Cvxrho,   Cvxrho);
        detail::deep_copy2D(d_xkappa_T, xkappa_T);
        detail::deep_copy2D(d_xalpha_T, xalpha_T);

        // the optional off-diagonal conductivity, only when a caller allocated it
        if(has_offdiag()) {
            d_xkappa_T_off = pool_.addDevice<Real>("xkappa_T_off", nelmnts, NDIM, N);
            detail::fill(d_xkappa_T_off, 0.0);
            detail::deep_copy2D(d_xkappa_T_off, xkappa_T_off);
        }
    }
}

/**
 * @brief transfer all material data in the database to GPU
 */
void MaterialDatabase ::to_device()
{
    using namespace constants;
    for(auto &mat : map_) {
        if(mat == nullptr) continue;
        mat->to_device();
    }

    // heat lives outside map_
    if(heat_ != nullptr) heat_->to_device();

    int dim1 = NDIM, dim2 = NDIM;
    int nelmnts_abs = pml_beta.extent(0);
#ifdef WSEM_USE_CURVSYS
    dim1 = NDIM * NDIM;
    dim2 = NDIM * NDIM * NDIM;
#endif
    if(gpu::GPU_MODE) {
        d_pml_mask = pool_.addDevice<uint8_t>("pml_mask", nelmnts_abs);
        detail::deep_copy(d_pml_mask, pml_mask);
        d_Rtrans = pool_.addDevice<Real>("Rtrans", nelmnts_abs, dim2, gpu::NGLL3PAD);
        d_Rsum = pool_.addDevice<Real>("Rsum", nelmnts_abs, dim1, gpu::NGLL3PAD);

        detail::deep_copy2D(d_Rtrans,Rtrans);
        detail::deep_copy2D(d_Rsum,Rsum);
    }
    else {
        d_pml_mask = pml_mask;
        d_Rtrans = Rtrans;
        d_Rsum = Rsum;
    }
}

} // namespace WaveSem3D