#ifndef _WAVESEM_KERNELS_ELASTIC_HPP
#define _WAVESEM_KERNELS_ELASTIC_HPP

#include "tensor.hpp"
#include "kernels/constituitive.hpp"


namespace WaveSem3D
{
namespace kernels
{

void compute_strain_el(const View<Real,2> displ,
                       const View<Real,4> jacomat,
                       const View<int,2>  conn,
                       View<Real,3>       strain,
                       View<Real,4>       pml_grad,
                       int ispec_start, int nspec_used,
                       int offset,int offset_pml,bool PML);

template<typename ConstitutiveModel = IsoLinearElastic>
void compute_internal_force_el(
    const ConstitutiveModel& model,
    const View<Real,3> strain,
    const View<Real,2> jacodet,
    const View<Real,4> jacomat,
    const View<int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used, int offset);

template<typename ConstitutiveModel = IsoLinearElastic>
void compute_pml_force_el(
    const ConstitutiveModel& model,
    View<Real,4> pml_grad,
    View<Real,4> pml_grad_prev,
    View<Real,4> pml_mem_N,
    View<Real,4> pml_mem_M,
    const View<Real,4> pml_time_coef,
    const View<Real,3> Rsum,
    const View<Real,3> Rtrans,
    View<Real,4> pml_M_rhs,
    View<Real,4> pml_M_rhs_prev,
    const View<int,2> pml_phy_el2faces,
    const View<int, 2> pml_phy_gll_nodes,
    const View<Real, 2> pml_phy_jacoSFw,
    const View<Real, 3> pml_phy_norm,
    const View<Real,2> jacodet,
    const View<Real,4> pml_BT,
    const View<int,2>  conn,
    View<Real,2>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml);

} // namespace kernels
} // namespace WaveSem3D

#endif
