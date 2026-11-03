#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

// Device counterparts of the routines below; the real kernels live in gpu/utils.cu.
// Without WSEM_USE_GPU these are no-op host stubs, so the gpu_mode dispatch can call them
// unconditionally. Each one mirrors its host wrapper argument for argument -- see the
// wrapper's doc comment for shapes, physical meaning and option dependence.
Real get_field_abs_max_gpu(View<const Real,1> f)
#ifndef WSEM_USE_GPU
{return 0.0;}
#else
;
#endif

/**
 * @brief max |f| over a flat field, used by the per-run stability check.
 *
 * A reduction, so the GPU path is not bit-reproducible run to run; expect
 * differences at float32 roundoff between otherwise identical runs.
 *
 * @param f        any field flattened to rank 1 (displ, chi, ...), in SOLVER units --
 *                 the caller rescales to physical units afterwards
 * @param gpu_mode reduce on the device; f must then be device memory
 * @return the maximum absolute value, 0 for an empty field
 */
Real get_field_abs_max(View<const Real,1> f,bool gpu_mode)
{
    Real max_val = 0.0;
    if(gpu_mode) {
        max_val = get_field_abs_max_gpu(f);
    }
    else {
        for(size_t i=0;i<f.extent(0);++i) {
            max_val = std::max(max_val,std::abs(f(i)));
        }
    }
    return max_val;
}

void apply_massinv_gpu(View<Real,1> force, View<const Real,1> rmassinv)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/**
 * @brief in-place element-wise product force *= rmassinv.
 *
 * Named for its main use -- turning the assembled force into an acceleration with the
 * inverse of the (diagonal, lumped) mass matrix -- but it is a plain element-wise
 * multiply, so it is also how the sponge taper is applied (apply_sponge_taper()).
 *
 * @param force     field to scale in place, shape(n); any field flattened to rank 1
 * @param rmassinv  per-dof multiplier, shape(n); the inverse lumped mass, or a taper
 * @param gpu_mode  run on the device; both Views must then be device memory
 * @throws std::runtime_error if the two extents differ
 */
void apply_massinv(View<Real,1> force, View<const Real,1> rmassinv,bool gpu_mode)
{
    if(force.extent(0) != rmassinv.extent(0)) {
        throw std::runtime_error("apply_massinv: force and rmassinv must have the same size");
    }
    
    if(gpu_mode) {
        apply_massinv_gpu(force, rmassinv);
        return;
    }

    for(size_t i=0;i<force.extent(0);++i) {
        force(i) *= rmassinv(i);
    }
}

void fill_abs_buffer_gpu(
    View<Real,2> f0,
    View<Real,2> f1,
    View<Real,2> f2,
    View<Real,3> field_abs_inner,
    int ipt_start,int elem_offset,
    View<const int,2> node_ids,
    View<const int,2> conn,
    bool write)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/**
 * @brief Fill the buffer for absorbing boundary conditions
 * @brief This function fills the buffer for absorbing boundary conditions. It copies the displacement, velocity, and acceleration fields to/from the field_abs_inner buffer based on the abs_inner_nodes indices.
 * @param f0 The field (2D view), shape(ndof,ncomp)
 * @param f1 = df0/dt, the velocity field (2D view)
 * @param f2 = d^2f0/dt^2, the acceleration field (2D view)
 * @param field_abs_inner The buffer  shape(npts_inner,3,ncomp)
 * @param ipt_start The starting index of the inner points
 * @param elem_offset The offset of this physics 
 * @param node_ids The node ids for the inner points, shape(npts_inner,2), where node_ids(ipt,0) is the element index and node_ids(ipt,1) is the local gll index
 * @param conn The connectivity array, shape(nspec,NGLLEM), where conn(ispec,igll3) is the global node index for the given element and local gll index
 * @param write If true, copy from displ/veloc/accel to field
 */
void fill_abs_buffer(
    View<Real,2> f0,
    View<Real,2> f1,
    View<Real,2> f2,
    View<Real,3> field_abs_inner,
    int ipt_start,int elem_offset,
    View<const int,2> node_ids,
    View<const int,2> conn,
    bool write,bool gpu_mode
)
{
    if(gpu_mode) {
        fill_abs_buffer_gpu(
            f0,f1,f2,
            field_abs_inner,
            ipt_start,elem_offset,
            node_ids,conn,
            write
        );
        return;
    }

    int ncomp = f0.extent(1);
    int npts_inner = field_abs_inner.extent(0);

    for(int ipt0 = 0; ipt0 < npts_inner; ipt0 ++) {
        int ipt = ipt_start + ipt0;
        int ielem = node_ids(ipt,0);
        int igll3 = node_ids(ipt,1);
        int ispec = ielem - elem_offset;
        int inode = conn(ispec,igll3);
        for(int icomp = 0; icomp < ncomp; icomp ++) {
            if(write) {
                field_abs_inner(ipt0,icomp,0) = f0(inode,icomp);
                field_abs_inner(ipt0,icomp,1) = f1(inode,icomp);
                field_abs_inner(ipt0,icomp,2) = f2(inode,icomp);
            }
            else {
                f0(inode,icomp) = field_abs_inner(ipt0,icomp,0);
                f1(inode,icomp) = field_abs_inner(ipt0,icomp,1);
                f2(inode,icomp) = field_abs_inner(ipt0,icomp,2);
            }
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D