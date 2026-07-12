#include "gpu/gpu.hpp"
#include "constants.hpp"
#include "tensor.hpp"

namespace WaveSem3D
{
namespace kernels
{

Real get_field_abs_max_gpu(View<const Real,1> f)
#ifndef USE_GPU
{return 0.0;}
#else
;
#endif

Real get_field_abs_max(View<const Real,1> f)
{
    Real max_val = 0.0;
    if(gpu::GPU_MODE) {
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
#ifndef USE_GPU
{}
#else
;
#endif

void apply_massinv(View<Real,1> force, View<const Real,1> rmassinv)
{
    if(force.extent(0) != rmassinv.extent(0)) {
        throw std::runtime_error("apply_massinv: force and rmassinv must have the same size");
    }
    
    if(gpu::GPU_MODE) {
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
    View<int,1> abs_inner_nodes,
    bool write)
#ifndef USE_GPU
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
 * @param abs_inner_nodes The indices of the inner nodes (1D view), shape(npts_inner)
 * @param write If true, copy from displ/veloc/accel to field
 */
void fill_abs_buffer(
    View<Real,2> f0,
    View<Real,2> f1,
    View<Real,2> f2,
    View<Real,3> field_abs_inner,
    View<int,1> abs_inner_nodes,
    bool write
)
{
    if(gpu::GPU_MODE) {
        fill_abs_buffer_gpu(f0,f1,f2,field_abs_inner,abs_inner_nodes,write);
        return;
    }

    int ncomp = f0.extent(1);
    int npts_inner = abs_inner_nodes.extent(0);

    for(int ipt = 0; ipt < npts_inner; ipt ++) {
        int inode = abs_inner_nodes(ipt);
        for(int icomp = 0; icomp < ncomp; icomp ++) {
            if(write) {
                field_abs_inner(ipt,0,icomp) = f0(inode,icomp);
                field_abs_inner(ipt,1,icomp) = f1(inode,icomp);
                field_abs_inner(ipt,2,icomp) = f2(inode,icomp);
            }
            else {
                f0(inode,icomp) = field_abs_inner(ipt,0,icomp);
                f1(inode,icomp) = field_abs_inner(ipt,1,icomp);
                f2(inode,icomp) = field_abs_inner(ipt,2,icomp);
            }
        }
    }
}

} // namespace kernels
} // namespace WaveSem3D