#ifndef _WSEM_KERNELS_SOURCES_HPP
#define _WSEM_KERNELS_SOURCES_HPP

#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * @brief add the forward source terms at time t, linearly interpolated onto the
 *        stf grid of nt samples, of which stf_func holds the window starting at
 *        it_offset. See sources.cpp for the full parameter list.
 */
void add_forward_source(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const Real,3> evts_terms,
                        View<const Real,3> stf_func,
                        Real t, Real t0, Real dt, int nt, int it_offset,
                        bool gpu_mode = false);

/**
 * @brief viscoacoustic forward source: applies the compliance filter J per GLL
 *        point on the fly. See sources.cpp for the full parameter list.
 */
void add_forward_source_visco_ac(View<Real,1> field,
                        View<const int,2> conn,
                        View<const int,1> evts_elemnts,
                        View<const uint8_t,1> evts_is_force,
                        View<const Real,2> evts_terms,
                        View<const Real,3> stf_func,
                        View<const Real,2> scale_kappa,
                        View<const Real,3> Dfactor_k,
                        Real t, Real t0, Real dt, int nt, int it_offset,
                        bool gpu_mode = false);

/**
 * @brief add the adjoint source terms at time t (receivers act as sources).
 *        See sources.cpp for the full parameter list.
 */
void add_adjoint_source(View<Real,2> field,
                        View<const int,2> conn,
                        View<const int,1> recv_elemnts,
                        View<const Real,2> recv_terms,
                        View<const Real,3> stf_adj,
                        Real t, Real t0, Real dt, int nt, int it_offset,
                        bool gpu_mode = false);

} // namespace kernels
} // namespace WaveSem3D

#endif
