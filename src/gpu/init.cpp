#include "gpu/gpu.hpp"

namespace WaveSem3D
{

namespace gpu {

bool GPU_MODE = false;
long COMPUTE_STREAM, COPY_STREAM;

void init (bool has_gpu)
{
    GPU_MODE = has_gpu;

    // compute_stream = default_stream;
    // create new stream for copy_stream
    COMPUTE_STREAM = 0;
    // cudaStreamCreate((cudaStream_t*)&COPY_STREAM);
}

} // namespace gpu

} // namespace WaveSem3D