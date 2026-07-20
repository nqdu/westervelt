#ifndef _WAVESEM_PHYSICS_TYPE_HPP
#define _WAVESEM_PHYSICS_TYPE_HPP

namespace WaveSem3D
{

enum class MaterialType : int
{
    FLUID = 0,
    SOLID,
    POROUS,
    HEAT,
    SIZE = 4
};
    
} // namespace WaveSem3D


#endif 