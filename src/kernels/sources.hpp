#ifndef _WAVESEM_KERNELS_SOURCES_HPP
#define _WAVESEM_KERNELS_SOURCES_HPP

#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

void add_forward_source(View<Real,2> field,
                        View<int,2> conn,
                        View<int,1> evts_elemnts,
                        View<Real,3> evts_terms,
                        View<Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt);

void add_adjoint_source(View<Real,2> field,
                        View<int,2> conn,
                        View<int,1> recv_elemnts,
                        View<Real,2> recv_terms,
                        View<Real,3> stf_adj,
                        Real t, Real t0, Real dt, int nt);

} // namespace kernels
} // namespace WaveSem3D

#endif
