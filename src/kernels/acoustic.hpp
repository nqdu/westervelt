#ifndef _WAVESEM_KERNELS_ACOUSTIC_HPP
#define _WAVESEM_KERNELS_ACOUSTIC_HPP

#include "tensor.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{
namespace kernels
{

void compute_displ_ac(View<const Real,1> chi,
                       View<const Real,4> jacomat,
                       View<const int,2>  conn,
                       View<Real,3>       displ,
                       int ispec_start,
                       int nspec_used,
                       int offset);

void update_attenuation_memory_ac(
    View<const Real,3> displ,
    View<const Real,2> mem_coef,
    View<Real,2> att_div_prev,
    View<Real,4> att_mem_eps,
    int nsls,
    int ispec_start,
    int nspec_used);

void assemble_internal_force_iso_ac(
    View<const Real,3> displ,
    View<const Real,2> jacodet,
    View<const Real,2> xkappa,
    View<const int,2> conn,
    View<Real,1> ddchi,
    int ispec_start,
    int nspec_used,
    int elem_offset);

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
    int elem_offset);

} // namespace kernels
} // namespace WaveSem3D

#endif
