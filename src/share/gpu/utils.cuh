#ifndef _WAVESEM_GPU_UTILS_H
#define _WAVESEM_GPU_UTILS_H


#include <iostream>
#include <cuda_runtime.h>


namespace WaveSem3D
{

namespace gpu 
{

using gpuError_t = cudaError_t;
inline constexpr auto gpuSuccess_t = cudaSuccess;
using gpuStream_t = cudaStream_t;
inline constexpr auto gpuGetErrorString = cudaGetErrorString;


// #elif __hipcc__
// using gpuError_t = hipError_t;
// #endif

namespace detail {
/**
 * compute nextpow2 for 
 */
// Aligns any size up to the nearest multiple of 'alignment' (e.g., 128 bytes)
inline size_t alignUp(size_t size, size_t alignment = 128) {
    return (size + alignment - 1) & ~(alignment - 1);
}
} // namespace detail


// user defined macro function
#define gpuErrchk(ans) { ::WaveSem3D::gpu::__gpufailed((ans), __FILE__, __LINE__); }
inline void
__gpufailed(gpuError_t code,const char *file, int line)
{
    if (code != gpuSuccess_t) {
        printf("GPU Failed: %s, file %s line %d\n", 
                gpuGetErrorString(code),file,line);
        exit(1);
    }
}



template <typename T>
gpuError_t allocate(T *&ptr, size_t size)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::allocate only supports arithmetic types");
    return cudaMalloc((void**)&ptr, size * sizeof(T));
}

template <typename T>
gpuError_t allocate2D(T *&ptr, size_t height, size_t width)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::allocate2D only supports arithmetic types");

    size_t bytes = sizeof(T);
    width *= bytes;
    height *= bytes;
    size_t spitch = width;
    size_t dpitch = detail::alignUp(spitch); // Align to 128 bytes

    // 1. Allocate pitched 2D memory
    return cudaMallocPitch((void**)&ptr, &dpitch, width, height);

}

template <typename T>
gpuError_t allocateHost(T *&ptr, size_t size)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::allocateHost only supports arithmetic types");
    return cudaMallocHost((void**)&ptr, size * sizeof(T));
}

template <typename T>
gpuError_t copy(T *dst, const T *src, size_t size,int dev2host)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::copy only supports arithmetic types");
    cudaMemcpyKind kind = dev2host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    return cudaMemcpy((void*)dst, (const void*)src, size * sizeof(T), kind);
}

template <typename T>
gpuError_t copy2D(T *dst, const T *src, size_t width, size_t height, int dev2host)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::copy2D only supports arithmetic types");
    width *= sizeof(T);                          // bytes copied per row
    size_t pitch = detail::alignUp(width);       // padded (device) row pitch, 128-byte aligned

    cudaMemcpyKind kind = dev2host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    // the device side is padded to `pitch`; the host side is packed to `width`
    size_t dpitch = dev2host ? width : pitch;
    size_t spitch = dev2host ? pitch : width;
    return cudaMemcpy2D((void*)dst, dpitch, (const void*)src, spitch, width, height, kind);
}

// asynchrounous version of gpu::copy
template <typename T>
gpuError_t copyAsync(T *dst, const T *src, size_t size,int dev2host, gpuStream_t stream)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::copyAsync only supports arithmetic types");
    cudaMemcpyKind kind = dev2host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    return cudaMemcpyAsync((void*)dst, (const void*)src, size * sizeof(T), kind, stream);
}

template <typename T>
gpuError_t copy2DAsync(T *dst, const T *src, size_t width, size_t height, int dev2host, gpuStream_t stream)
{
    static_assert(std::is_arithmetic_v<T>, "gpu::copy2DAsync only supports arithmetic types");
    width *= sizeof(T);                          // bytes copied per row
    size_t pitch = detail::alignUp(width);       // padded (device) row pitch, 128-byte aligned
    cudaMemcpyKind kind = dev2host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    // the device side is padded to `pitch`; the host side is packed to `width`
    size_t dpitch = dev2host ? width : pitch;
    size_t spitch = dev2host ? pitch : width;
    return cudaMemcpy2DAsync((void*)dst, dpitch, (const void*)src, spitch, width, height, kind, stream);
}

// block the host until all previously enqueued work on `stream` has completed
inline gpuError_t synchronize(gpuStream_t stream)
{
    return cudaStreamSynchronize(stream);
}


template <typename T, typename... Args>
void deallocate(T* x_gpu, Args* ...args)
{
    static_assert(std::is_arithmetic<T>::value,"input type is not arithmetic!");
    cudaPointerAttributes attr;
    gpuErrchk(cudaPointerGetAttributes(&attr,x_gpu));
    if(attr.type == cudaMemoryTypeDevice) {
        gpuErrchk(cudaFree(x_gpu));
    }
    else if(attr.type == cudaMemoryTypeHost) {
        gpuErrchk(cudaFreeHost(x_gpu));
    }
    else {
        delete[] x_gpu;
    }

    if constexpr(sizeof...(args) > 0){
        deallocate(args...);
    }
}


} // namespace gpu
} // namespace WaveSem3D

#endif