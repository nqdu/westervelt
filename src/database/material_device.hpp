#ifndef _WAVESEM_MATERIAL_GPU_H
#define _WAVESEM_MATERIAL_GPU_H

#include "numerical.hpp"
#include "DataManager.hpp"

namespace WaveSem3D
{


// gpu data for solid material
struct MaterialSolidDevice {
    bool ALLOCATED_ {false};
    bool ANISOTROPY {false};
    bool ATTENUATION {false};

    // elastic material 
    View<Real,2> xrho,xkappa,xmu; // shape(nelmnts,NGLLEM)
    // anisotropic media
    View<Real,3> xcij; // stiffness tensor, shape(nelmnts,21,NGLLEM)

    // attenuation parameters
    View<Real,2> xQkinv,xQminv; // Qkappa^{-1} and Qmu^{-1}, shape(nelmnts,NGLLEM)
    View<Real,2> scale_kappa,scale_mu; // scale factor for modulus, shape(nelmnts,NGLLEM)
    View<Real,3> Dfactor_k,Dfactor_m; // scale factor for memory variables, shape(nelmnts,NSLS,NGLLEM)

    // data manager for gpu memory management
    std::unique_ptr<DataManager> dm_ptr;



};

// gpu data for fluid material
struct MaterialFluidDevice {
    bool ALLOCATED_ {false};
    bool ATTENUATION {false};

    // acoustic parametesr
    View<Real,2> xrho,xkappa; // shape(nelmnts,NGLLEM)

    // attenuation parameters
    View<Real,2> xQkinv; // attenuation factor shape(nelmnts,NGLLEM)
    View<Real,2> scale_kappa; // scale factor for modulus, shape(nelmnts,NGLLEM)
    View<Real,3> Dfactor_k; // scale factor for memory variables, shape(nelmnts,NSLS,NGLLEM)

    // data manager for gpu memory management
    std::unique_ptr<DataManager> dm_ptr;

};

    
} // namespace WaveSem3D



#endif 