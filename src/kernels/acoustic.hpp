#ifndef _WAVESEM_KERNELS_ACOUSTIC_HPP
#define _WAVESEM_KERNELS_ACOUSTIC_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

void compute_displ_ac(View<const Real,1> chi,
                      View<const Real,2> xrho,
                      View<const Real,4> jacomat,
                      View<const int,2>  conn,
                      View<const int,1> elem_look_up_wd,
                      View<const int,2> conn_wd,
                      View<const Real,2> chi_wd,
                      View<Real,3>       displ,
                      View<Real,3> pml_chi_grad,
                      int ispec_start,
                      int nspec_used,
                      int offset,
                      int offset_pml,bool PML,bool gpu_mode = false);


void compute_internal_force_ac(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,1>       force,
    int ispec_start, int nspec_used, int offset,bool gpu_mode = false);

void compute_pml_force_ac(
    View<const Real,2> xrho,
    View<const Real,4> pml_time_coef,
    View<const Real,3> Rsum,
    View<const Real,3> Rtrans,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<const int,2>  conn,
    View<Real,3> pml_chi_grad,
    View<Real,3> pml_chi_grad_prev,
    View<Real,3> pml_mem_N,
    View<Real,3> pml_mem_M,
    View<Real,3> pml_M_rhs,
    View<Real,3> pml_M_rhs_prev,
    View<Real,1>       force,
    int ispec_start, int nspec_used,
    int offset, int offset_pml,bool gpu_mode = false);

void update_attenuation_memory_ac(
    View<const Real,3> displ,
    View<const Real,2> mem_coef,
    View<Real,2> att_div_prev,
    View<Real,4> att_mem_eps,
    int nsls,
    int ispec_start,
    int nspec_used,bool gpu_mode = false);

void assemble_internal_force_iso_ac(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,2> xkappa,
    View<const int,2> conn,
    View<Real,1> ddchi,
    int ispec_start,
    int nspec_used,
    int elem_offset,bool gpu_mode = false);

void assemble_internal_force_visco_ac(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,2> xkappa,
    View<const Real,3> Dfactor_k,
    View<const Real,4> att_mem_eps,
    View<const int,2> conn,
    View<Real,1> ddchi,
    int nsls,
    int ispec_start,
    int nspec_used,
    int elem_offset,bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
