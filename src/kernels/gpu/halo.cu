#include "tensor.hpp"
#include "share/gpu/gpu.hpp"
#include "share/gpu/utils.cuh"
#include "numerical.hpp"

namespace WaveSem3D
{

namespace {
/** @brief gather the MPI-neighbor nodes of data into the contiguous send buffer buf_sd */
__global__ void halo_pack_buffer_kernel(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int comm_size = nbr_indices.extent(0);
    int ndim = buf_sd.extent(1);
    if (idx < comm_size * ndim) {
        const int i = idx / ndim;
        const int ii = idx - i * ndim;
        const int inode = nbr_indices[i];
        buf_sd(i,ii)= data(inode,ii);
    }
}

/** @brief scatter-add the received buffer buf_rv back onto data at the neighbor nodes */
__global__ void halo_unpack_buffer_kernel(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int comm_size = nbr_indices.extent(0);
    int ndim = buf_rv.extent(1);
    if (idx < comm_size * ndim) {
        const int i = idx / ndim;
        const int ii = idx - i * ndim;
        const int inode = nbr_indices[i];
        atomicAdd(&data(inode, ii), buf_rv(i, ii));
    }
}

} // namespace

namespace kernels{

/** @brief launch halo_pack_buffer_kernel */
void halo_pack_buffer_gpu(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data
)
{
    int comm_size = nbr_indices.extent(0);
    int ndim = buf_sd.extent(1);

    int threads_per_block = 256;
    int num_blocks = (comm_size * ndim + threads_per_block - 1) / threads_per_block;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;

    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (num_blocks <= 0) return;

    halo_pack_buffer_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        nbr_indices, buf_sd, data
    );
}

/** @brief launch halo_unpack_buffer_kernel */
void halo_unpack_buffer_gpu(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data
)
{
    int comm_size = nbr_indices.extent(0);
    int ndim = buf_rv.extent(1);

    int threads_per_block = 256;
    int num_blocks = (comm_size * ndim + threads_per_block - 1) / threads_per_block;
    gpu::gpuStream_t stream = (gpu::gpuStream_t)gpu::stream_compute;

    // a rank can legitimately hold no work of this kind (no fluid elements, no
    // shared dofs, no receivers). Launching with gridDim.x == 0 is invalid and
    // leaves a sticky GPU error that surfaces in the NEXT unrelated runtime call.
    if (num_blocks <= 0) return;

    halo_unpack_buffer_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        nbr_indices, buf_rv, data
    );
}

} // namespace kernels
} // namespace WaveSem3D