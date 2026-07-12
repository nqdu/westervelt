#include "constants.hpp"
#include "database/database.hpp"

namespace WaveSem3D {

/**
 * @brief get 4-th order memory variable update coefs, 
 * @cite Martin van Driel, Tarje Nissen-Meyer, Optimized viscoelastic wave propagation for weakly dissipative media
 * @param beta the coefs for equation dM /dt = -beta M + s
 * @param dt time interval
 * @param coefs coefs, shape(3)
*/
static void 
opt_coef4th(double beta,double dt,double *coefs)
{
    double a = beta * dt;
    double fac = std::exp(-a);
    coefs[0] = fac;

    if(beta < 1.0e-6) {
        coefs[1] = 0.5 - a / 3. + a*a * 0.125 - a*a*a/30. + 
                    std::pow(a,4) / 144.;
        coefs[2] = 0.5 - a / 6. + a*a / 24. - a*a*a / 120. + 
                    std::pow(a,4) / 720.;
    }
    else {
        coefs[1] = (1. - std::exp(-a)) / (a*a) - std::exp(-a) / a;
        coefs[2] = 1. / a - (1. - std::exp(-a)) / (a*a);
    }
    coefs[1] *= dt; coefs[2] *= dt;

}

/**
 * compute visco analytical time stepping coefs MVD
 * @param mesh Mesh class
 * @param dt time sampling
 * @param visco_coefs shape(NSLS,3) convolution coefs
*/
void
compute_visco_conv_coefs(int NSLS,const Real *w_sls,Real dt,Real *visco_coefs)
{
    double coefs[3];

    for(int i = 0; i < NSLS; i ++) {
        opt_coef4th(w_sls[i],dt,coefs);
        for(int j = 0; j < 3; j ++) {
            visco_coefs[i*3+j] = coefs[j];
        }
    }
}

/**
 * @brief compute PML analytical time stepping coefs for all beta_{i}
 * @param iel_abs : idx of an abs element
 * @param mesh Mesh class
 * @param pml_cfs PML coefs, shape(3,NDIM,NGLLEM)
*/
void 
get_pml_conv_coefs(int iel_abs,const MaterialDatabase &db,Real dt,Real *pml_cfs)
{
    using constants::NGLLEM;
    using constants::NDIM;

    const auto conv_idx = [](int icoef, int idim, int igll) {
        return (icoef * NDIM + idim) * NGLLEM + igll;
    };

    double coefs[NDIM][3];
    for(int igll = 0; igll < NGLLEM; igll ++) {
        for(int idim = 0; idim < NDIM; idim ++) {
            opt_coef4th(db.pml_beta(iel_abs,idim,igll),dt,coefs[idim]);
        }

        // note pml_coef(0,1) = c0 from beta_y
        for(int idim = 0; idim < NDIM; idim ++){
        for(int j = 0; j < 3; j ++) {
            pml_cfs[conv_idx(j, idim, igll)] = coefs[idim][j];
        }}
    }
}

/**
 * @brief compute coef(i,0) = 1 / kappa_i  coef(i,1) = (alpha_i - beta_i) / kappa_i
 * 
 * @param iel_abs : idx of an abs element
 * @param mesh mesh Mesh class
 * @param pml_cfs PML spatial coefs, shape(NDIM,2,NGLLEM)
 */
void
compute_pml_spatial_coefs(int iel_abs,const MaterialDatabase &db,Real *pml_cfs)
{
    using constants::NGLLEM;
    using constants::NDIM;

    const auto spatial_idx = [](int idim, int icoef, int igll) {
        return (idim * 2 + icoef) * NGLLEM + igll;
    };

    // compute coefs
    for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
        std::array<double,NDIM> cf1 = {
            1. / db.pml_kappa(iel_abs,0,igll3),
            1. / db.pml_kappa(iel_abs,1,igll3),
            1. / db.pml_kappa(iel_abs,2,igll3)
        };
        std::array<double,NDIM> cf2 = {
            (db.pml_alpha(iel_abs,0,igll3) - db.pml_beta(iel_abs,0,igll3)) / db.pml_kappa(iel_abs,0,igll3),
            (db.pml_alpha(iel_abs,1,igll3) - db.pml_beta(iel_abs,1,igll3)) / db.pml_kappa(iel_abs,1,igll3),
            (db.pml_alpha(iel_abs,2,igll3) - db.pml_beta(iel_abs,2,igll3)) / db.pml_kappa(iel_abs,2,igll3)
        };

        // coef(i,0) = 1 / kappa_i  coef(i,1) = (alpha_i - beta_i) / kappa_i
        for(int idim = 0; idim < NDIM; idim ++){
            pml_cfs[spatial_idx(idim, 0, igll3)] = cf1[idim];
            pml_cfs[spatial_idx(idim, 1, igll3)] = cf2[idim];
        }
    }

}

} // namespace WaveSem3D
