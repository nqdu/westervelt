#ifndef _WSEM_ADJOINT_PHYSICS_KERNEL_HPP_
#define _WSEM_ADJOINT_PHYSICS_KERNEL_HPP_

#include "numerical.hpp"

namespace WaveSem3D
{

class Mesh;
class HDF5File;

/**
 * @brief the sensitivity kernels of one physics, accumulated over an adjoint run
 *
 * An adjoint run (AdjointOpt) steps a reconstruction solver ('C', the forward field
 * walked back in time) and an adjoint solver ('A') together. At every step it calls
 * observe_step(); at every step where the forward field is available it then calls
 * prepare_step() on every kernel, then accumulate(w) on every kernel, w being that
 * sample's weight in the time integral.
 * A coupled solver collects the kernels of each of its parts (AdjointTraits), so the
 * driver never needs to know which physics it runs.
 *
 * The arrays live on the device under gpu::GPU_MODE (padded GLL extent there), and
 * are only copied to the host by finalize(). Each class writes its own group of the
 * one kernel file, IO::KERNEL_FILE, with write(); that call is collective.
 */
struct PhysicsKernel {
    virtual ~PhysicsKernel() = default;

    // allocate the kernel arrays and zero them, once before the time loop
    virtual void allocate() = 0;

    // called at EVERY step, after both solvers stepped and before prepare_step(),
    // for a kernel that needs the adjoint field's history (time derivatives the
    // solver does not hold); the adjoint field exists at every step whatever
    // adjoint.save_state is
    virtual void observe_step() {}

    // derive the fields the kernels read and the solvers do not keep (strain of the
    // reconstructed field, element-wise accelerations, gradients); called for every
    // kernel before any accumulate() of the same step
    virtual void prepare_step() = 0;

    // add this step's contribution, w being its weight in the time integral
    virtual void accumulate(Real w) = 0;

    // copy to the host, drop the GPU padding, zero the absorbing-layer entries and
    // multiply by `scale`, the conversion of the solver's units to physical ones
    virtual void finalize(const Mesh &mesh, Real scale) = 0;

    // write this physics' group into the kernel file opened by the caller (collective)
    virtual void write(HDF5File &fs) const = 0;
};

} // namespace WaveSem3D

#endif
