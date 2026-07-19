#ifndef _WAVESEM_KERNELS_ELASTIC_HPP
#define _WAVESEM_KERNELS_ELASTIC_HPP

#include "tensor.hpp"
#include "kernels/constituitive.hpp"


namespace WaveSem3D
{
namespace kernels
{

void compute_strain_el(View<const Real,2> displ,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<const int,1> elem_look_up_wd,
                       View<const int,2> conn_wd,
                       View<const Real,3> displ_wd,
                       View<Real,3>       strain,
                       View<Real,4>       pml_grad,
                       int ispec_start, int nspec_used,
                       int offset, int offset_pml,bool PML,bool gpu_mode = false);

template<typename ConstitutiveModel>
void compute_internal_force_el(
    const ConstitutiveModel& model,
    View<const Real,3> strain,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset,bool gpu_mode = false);


template<typename ConstitutiveModel>
void compute_pml_force_el(
    const ConstitutiveModel& model,
    View<Real,4> pml_grad,
    View<Real,4> pml_grad_prev,
    View<Real,4> pml_mem_N,
    View<Real,4> pml_mem_M,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<Real,4> pml_M_rhs_prev,
    View<const int,1> pml_phy_elem_lookup,
    View<const int,2> pml_phy_conn,
    View<const int, 2> pml_phy_gll_nodes,
    View<const Real, 2> pml_phy_jacoSFw,
    View<const Real, 3> pml_phy_norm,
    View<const Real,2> jacodet,
    View<const Real,4> pml_BT,
    View<const int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
