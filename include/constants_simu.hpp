#ifndef _WAVESEM_CONST_SIMU_HPP_
#define _WAVESEM_CONST_SIMU_HPP_

namespace WaveSem3D 
{

// for multi-physics simulation

// Coupling elements can be in different MPI ranks, which means the coupling elements are parallel.
constexpr bool PARALLEL_COUPLING_ELEMENTS = false; 

} // end of namespace WaveSem3D

#endif // _WAVESEM_CONST_SIMU_HPP_