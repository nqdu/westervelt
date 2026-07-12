#ifndef _WAVESEM_MEM_VARS_H
#define _WAVESEM_MEM_VARS_H

#include "database/database.hpp"

namespace WaveSem3D
{

void
compute_visco_conv_coefs(int NSLS,const Real *w_sls,Real dt,Real *visco_coefs);

void
get_pml_conv_coefs(int iel_abs,const MaterialDatabase &db,Real dt,Real *pml_cfs);

void
compute_pml_spatial_coefs(int iel_abs,const MaterialDatabase &db,Real *pml_cfs);

} // namespace WaveSem3D


#endif