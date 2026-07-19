#ifndef _WAVESEM_KERNELS_SOURCES_HPP
#define _WAVESEM_KERNELS_SOURCES_HPP

#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

void add_forward_source(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const Real,3> evts_terms,
                        View<const Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt,bool gpu_mode = false);

void add_adjoint_source(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> recv_elemnts,
                        View<const Real,2> recv_terms,
                        View<const Real,3> stf_adj,
                        Real t, Real t0, Real dt, int nt,bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
