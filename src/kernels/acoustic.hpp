#ifndef _WAVESEM_KERNELS_ACOUSTIC_HPP
#define _WAVESEM_KERNELS_ACOUSTIC_HPP

#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

void compute_displ_ac(const View<Real,1> chi,
                       const View<Real,4> jacomat,
                       const View<int,2>  conn,
                       View<Real,3>       displ,
                       int ispec_start,
                       int nspec_used,
                       int offset);

void update_attenuation_memory_ac(
    const View<Real,3> displ,
    const View<Real,2> mem_coef,
    View<Real,2> att_div_prev,
    View<Real,4> att_mem_eps,
    int nsls,
    int ispec_start,
    int nspec_used);

void assemble_internal_force_iso_ac(
    const View<Real,3> displ,
    const View<Real,2> jacodet,
    const View<Real,2> xkappa,
    const View<int,2> conn,
    View<Real,1> ddchi,
    int ispec_start,
    int nspec_used,
    int elem_offset);

void assemble_internal_force_visco_ac(
    const View<Real,3> displ,
    const View<Real,2> jacodet,
    const View<Real,2> xkappa,
    const View<Real,3> Dfactor_k,
    const View<Real,4> att_mem_eps,
    const View<int,2> conn,
    View<Real,1> ddchi,
    int nsls,
    int ispec_start,
    int nspec_used,
    int elem_offset);

} // namespace kernels
} // namespace WaveSem3D

#endif
