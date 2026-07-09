#include "database/aniso_model.hpp"
#include "database/attenuation_table.hpp"
#include "database/material.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/mpi/mpi.hpp"

#include <iostream>

namespace WaveSem3D {

static void set_sls_model(
    const Real *tau_ref,
    const Real *om_ref,
    int nsls,
    View<const Real,2> Qinv,
    Real * scale,
    Real *Dfactor)
{
    int nelmnts = Qinv.extent(0);
    std::vector<Real> tau_eps_sls(nsls);
    using constants::NGLLEM;

    for(int ielem = 0; ielem < nelmnts; ielem ++){
    for(int i = 0; i < NGLLEM; i ++) {
        Real Q0 = 1. / Qinv(ielem,i);
        get_sls_model(tau_ref,tau_eps_sls.data(),nsls,Q0);

        // compute scale factor for modulus
        Real sum_sls = 1.;
        for(int s = 0; s < nsls; s ++) {
            sum_sls += tau_eps_sls[s];
        }
        scale[ielem * NGLLEM + i] = sum_sls;

        // compute scale factor for memory variable
        for(int s = 0; s < nsls; s ++){
            size_t idx = (ielem * nsls + s) * NGLLEM + i;
            Dfactor[idx] = -tau_eps_sls[s] * om_ref[s];
        }
    }}
}


/**
 * @brief compute attenuation model parameters based on reference SLS model
 * @param tau_ref reference tau_sls, shape (NSLS)
 * @param om_ref reference omega_sls, shape (NSLS)
 */
void MaterialSolid ::
compute_att_model(const Real *tau_ref,const Real *om_ref)
{

    set_sls_model(
        tau_ref,
        om_ref,
        NSLS,
        xQkinv,
        scale_kappa.data_handle(),
        Dfactor_k.data_handle()
    );

    set_sls_model(
        tau_ref,
        om_ref,
        NSLS,
        xQminv,
        scale_mu.data_handle(),
        Dfactor_m.data_handle()
    );

}

/**
 * @brief compute attenuation model parameters based on reference SLS model
 * @param tau_ref reference tau_sls, shape (NSLS)
 * @param om_ref reference omega_sls, shape (NSLS)
 */
void MaterialFluid ::
compute_att_model(const Real *tau_ref,const Real *om_ref)
{
    set_sls_model(
        tau_ref,
        om_ref,
        NSLS,
        xQkinv,
        scale_kappa.data_handle(),
        Dfactor_k.data_handle()
    );
}

} // namespace WaveSem3D
