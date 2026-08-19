#ifndef _WAVESEM_GPU_H
#define _WAVESEM_GPU_H

#include <cstdint>

namespace WaveSem3D
{

namespace gpu {

extern bool GPU_MODE;
constexpr int NGLL3PAD = 128; // padded number of GLL points per element (for GPU memory alignment)

// streams used
extern int64_t stream_compute;
extern int64_t stream_copy;

namespace detail {

struct gpuResourceManager {
    gpuResourceManager() = default;
    ~gpuResourceManager();

    void init();
};

extern gpuResourceManager manager_;

} // namespace detail


int device_count(); // number of usable CUDA devices, 0 if none (or if built without GPU support)

void initialize (bool has_gpu); // global initialization of GPU resources, including streams and device selection

void sync_copy_stream(); // synchronize the copy stream
void sync_compute_stream(); // synchronize the compute stream

} // namespace gpu

} // namespace WaveSem3D

#endif