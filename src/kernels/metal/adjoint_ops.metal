// Metal counterpart of kernels/gpu/adjoint_ops.cu (gpu-portability plan 4.10).
// Not ported: every launcher aborts. Reason: adjoint only (--adjoint, refused at init on Metal).

#if defined(__METAL_VERSION__)

// no MSL kernels

#else // the launchers

#include "kernels/metal/common.h"
#include "constants.hpp"
#include "tensor.hpp"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{
namespace kernels
{

void unshift_att_memory_el_gpu(
    View<const Real,4> att_b,
    View<const Real,3> strain,
    View<const Real,2> mem_coef,
    View<Real,4> att)
{ mpi::abort("unshift_att_memory_el_gpu: not available on the Metal backend"); }

void compute_displ_grad_el_gpu(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2> conn,
    int offset,
    View<Real,4> ds)
{ mpi::abort("compute_displ_grad_el_gpu: not available on the Metal backend"); }

void compute_displ_grad_elem_gpu(
    View<const Real,3> u,
    View<const Real,4> jacomat,
    int offset,
    View<Real,4> ds)
{ mpi::abort("compute_displ_grad_elem_gpu: not available on the Metal backend"); }

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
