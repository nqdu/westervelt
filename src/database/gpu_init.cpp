#include "database/material.hpp"
#include "constants.hpp"
#include "gpu/gpu.hpp"

#ifdef  USE_GPU
#include "gpu/utils.cuh"
#endif

namespace WaveSem3D {


/**
 * @brief transfer solid material data to GPU
 */
void MaterialSolid :: 
to_device() 
{
#ifdef  USE_GPU
    if(!gpu::GPU_MODE)  return; 

    auto &M = dev_ptr;
    M = std::make_unique<MaterialSolidDevice>();

    // reset flag
    M -> ALLOCATED_ = true;
    using namespace constants;
    using gpu::NGLL3PAD;

    // make sure we always call gpu malloc
    M->ANISOTROPY = ANISOTROPY;
    M->ATTENUATION = ATTENUATION;

    // allocate space and copy
    M->dm_ptr = std::make_unique<DataManager>(detail::MemorySpace::Device);
    M->xrho = M->dm_ptr->add<Real>("xrho", nelmnts, NGLL3PAD);
    M->xkappa = M->dm_ptr->add<Real>("xkappa", nelmnts, NGLL3PAD);
    M->xmu = M->dm_ptr->add<Real>("xmu", nelmnts, NGLL3PAD);
    M->xcij = M->dm_ptr->add<Real>("xcij", nelmnts, 21, NGLL3PAD);
    M->xQkinv = M->dm_ptr->add<Real>("xQkinv", nelmnts, NGLL3PAD);
    M->xQminv = M->dm_ptr->add<Real>("xQminv", nelmnts, NGLL3PAD);
    M->scale_kappa = M->dm_ptr->add<Real>("scale_kappa", nelmnts, NGLL3PAD);
    M->scale_mu = M->dm_ptr->add<Real>("scale_mu", nelmnts, NGLL3PAD);
    M->Dfactor_k = M->dm_ptr->add<Real>("Dfactor_k", nelmnts, NSLS, NGLL3PAD);
    M->Dfactor_m = M->dm_ptr->add<Real>("Dfactor_m", nelmnts, NSLS, NGLL3PAD);

    // get stream
    auto stream = (gpu::gpuStream_t) gpu::stream_compute;
    
    #define COPY2D(a) {\
        size_t size = a.size() / NGLLEM; \
        gpu::copy2DAsync(M->a.data_handle(),a.data_handle(),NGLLEM,size,0,stream);\
    }
    COPY2D(xrho);
    COPY2D(xkappa);
    COPY2D(xmu);
    COPY2D(xcij);
    COPY2D(xQkinv);
    COPY2D(xQminv);
    COPY2D(scale_kappa);
    COPY2D(scale_mu);
    COPY2D(Dfactor_k);
    COPY2D(Dfactor_m);

    gpu::synchronize(stream);

    #undef COPY2D

#endif 
}

/**
 * @brief transfer fluid material data to GPU
 */
void MaterialFluid ::
to_device() 
{
#ifdef  USE_GPU
    if(!gpu::GPU_MODE)  return; 

    auto &M = dev_ptr;
    M = std::make_unique<MaterialFluidDevice>();

    // reset flag
    M -> ALLOCATED_ = true;
    M -> ATTENUATION = ATTENUATION;

    using namespace constants;
    using gpu::NGLL3PAD;

    // allocate space
    #define COPY2D(a) {\
        size_t size = a.size() / NGLLEM; \
        gpu::allocate(size*TPD,M->a); \
        gpu::host2dev2D(M->a,a.data(),NGLLEM,size);\
    }
    M->dm_ptr = std::make_unique<DataManager>(detail::MemorySpace::Device);

    // allocate space and copy
    M->xrho = M->dm_ptr->add<Real>("xrho", nelmnts, NGLL3PAD);
    M->xkappa = M->dm_ptr->add<Real>("xkappa", nelmnts, NGLL3PAD);
    M->xQkinv = M->dm_ptr->add<Real>("xQkinv", nelmnts, NGLL3PAD);
    M->scale_kappa = M->dm_ptr->add<Real>("scale_kappa", nelmnts, NGLL3PAD);
    M->Dfactor_k = M->dm_ptr->add<Real>("Dfactor_k", nelmnts, NSLS, NGLL3PAD);

    // get stream
    auto stream = (gpu::gpuStream_t) gpu::stream_compute;
    
    #define COPY2D(a) {\
        size_t size = a.size() / NGLLEM; \
        gpu::copy2DAsync(M->a.data_handle(),a.data_handle(),NGLLEM,size,0,stream);\
    }
    COPY2D(xrho);
    COPY2D(xkappa);
    COPY2D(xQkinv);
    COPY2D(scale_kappa);
    COPY2D(Dfactor_k);

    gpu::synchronize(stream);

    #undef COPY2D
#endif
}

} // namespace WaveSem3D