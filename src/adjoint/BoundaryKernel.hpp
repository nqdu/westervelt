#ifndef _WSEM_ADJOINT_BOUNDARY_KERNEL_HPP_
#define _WSEM_ADJOINT_BOUNDARY_KERNEL_HPP_

#include "adjoint/ElasticKernel.hpp"
#include "adjoint/AcousticKernel.hpp"

#include <string>

namespace WaveSem3D
{

struct CouplingFaces;

/**
 * @brief common part of the interface kernels: one value per surface GLL point of a
 *        coupling surface of the mesh, the sensitivity to moving the interface
 *
 * Written to the kernel file as boundary/<surface name>/{nfaces,face_ielem1,
 * gll_nodes1,bdry}, the face list being the mesh's own (Mesh::coupling_surfaces).
 * Faces with an element in the absorbing layer are zeroed.
 */
class BoundaryKernelBase : public PhysicsKernel {
public:
    BoundaryKernelBase(const std::string &name, const CouplingFaces &faces,
                       int offset1, int offset2);

    void allocate() override;
    void prepare_step() override {}   // the volume kernels prepare the fields
    void finalize(const Mesh &mesh, Real scale) override;
    void write(HDF5File &fs) const override;

protected:
    std::string name_;
    const CouplingFaces &faces_;
    int offset1_, offset2_;   // material offsets of side 1 and side 2
    View<Real,2> bdry_kl_, h_bdry_kl_;
    MemoryPool pool_;
};

/**
 * @brief solid-solid interface kernel, kernels::compute_boundary_kernels_el on the
 *        "solid_solid" coupling surface
 */
class SolidSolidBoundaryKernel : public BoundaryKernelBase {
public:
    SolidSolidBoundaryKernel(ElasticKernel &el, const CouplingFaces &faces, const Mesh &mesh);
    void accumulate(Real w) override;
private:
    ElasticKernel &el_;
};

/**
 * @brief fluid-solid interface kernel, kernels::compute_boundary_kernels_coupling on
 *        the "fluid_solid" coupling surface (side 1 fluid, side 2 solid)
 */
class FluidSolidBoundaryKernel : public BoundaryKernelBase {
public:
    FluidSolidBoundaryKernel(AcousticKernel &ac, ElasticKernel &el,
                             const CouplingFaces &faces, const Mesh &mesh);
    void accumulate(Real w) override;
private:
    AcousticKernel &ac_;
    ElasticKernel &el_;
};

} // namespace WaveSem3D

#endif
