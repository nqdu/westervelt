#include "kernels/halo.hpp"

namespace WaveSem3D {

namespace kernels {

// Device counterparts of the routines below; the real kernels live in gpu/halo.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.
void halo_pack_buffer_gpu(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data
);

void halo_unpack_buffer_gpu(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data);

/**
 * @brief gather the dofs shared with MPI neighbours into a contiguous send buffer.
 *
 * Called before the non-blocking send; the field is read, never modified.
 *
 * @param nbr_indices local dof id of each shared node, shape(comm_size); the ordering
 *                    must match the neighbour's, which is what makes the exchange
 *                    a straight element-wise add on the far side
 * @param buf_sd      OUT send buffer, shape(comm_size,ncomp); fully overwritten
 * @param data        field to gather from, shape(ndof,ncomp). ncomp is NDIM for the
 *                    elastic accel and 1 for the acoustic ddchi (wrapped as rank 2)
 * @param gpu_mode    pack on the device; all Views must then be device memory
 */
void halo_pack_buffer(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data,bool gpu_mode
)
{
    if(gpu_mode) {
        halo_pack_buffer_gpu(nbr_indices, buf_sd, data);
        return;
    }

    int comm_size = nbr_indices.extent(0);
    int ndim = buf_sd.extent(1);
    for(int i = 0; i < comm_size; ++i) {
        const int inode = nbr_indices(i);
        for (int ii = 0; ii < ndim; ++ii) {
            buf_sd(i, ii) = data(inode, ii);
        }
    }
}

/**
 * @brief scatter a received halo buffer back onto the shared dofs.
 *
 * ACCUMULATES (+=), not assigns: SEM assembly sums each rank's partial force on the
 * shared nodes, so every neighbour's contribution has to add to the local one.
 *
 * @param nbr_indices local dof id of each shared node, shape(comm_size); same ordering
 *                    the sender packed with
 * @param buf_rv      receive buffer, shape(comm_size,ncomp)
 * @param data        field accumulated into, shape(ndof,ncomp)
 * @param gpu_mode    unpack on the device; all Views must then be device memory
 */
void halo_unpack_buffer(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data,bool gpu_mode
)
{

    if(gpu_mode) {
        halo_unpack_buffer_gpu(nbr_indices, buf_rv, data);
        return;
    }

    int comm_size = nbr_indices.extent(0);
    int ndim = buf_rv.extent(1);

    for(int i = 0; i < comm_size; ++i) {
        const int inode = nbr_indices(i);
        for (int ii = 0; ii < ndim; ++ii) {
            data(inode, ii) += buf_rv(i, ii);
        }
    }
}

#ifndef WSEM_USE_GPU
// stub implementations for GPU versions of the halo pack/unpack functions when GPU support is not enabled
void halo_pack_buffer_gpu(
    View<int, 1> nbr_indices,
    View<Real, 2> buf_sd,
    View<const Real, 2> data
){}

void halo_unpack_buffer_gpu(
    View<const int, 1> nbr_indices,
    View<const Real, 2> buf_rv,
    View<Real, 2> data
){}

#endif // WSEM_USE_GPU

}// namespace kernels
} // namespace WaveSem3D
