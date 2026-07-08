#ifndef _WAVESEM_GPU_H
#define _WAVESEM_GPU_H

namespace WaveSem3D
{

namespace gpu {

extern bool GPU_MODE;
constexpr int NGLL3PAD = 128; // padded number of GLL points per element (for GPU memory alignment)

extern long COMPUTE_STREAM, COPY_STREAM;

struct GPUResource {
    void init();
    
};

} // namespace gpu

} // namespace WaveSem3D

#endif