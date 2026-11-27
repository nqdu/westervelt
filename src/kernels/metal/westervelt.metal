// Metal counterpart of kernels/gpu/westervelt.cu (gpu-portability plan 4.10).
// Not ported: every launcher aborts. Reason: Westervelt solver, not ported (plan 4.10, W1 not taken).

#if defined(__METAL_VERSION__)

// no MSL kernels

#else // the launchers

#include "kernels/metal/common.h"
#include "tensor.hpp"
#include "numerical.hpp"
#include "constants.hpp"

namespace WaveSem3D
{
namespace kernels
{

int westervelt_solve_accel_gpu(View<Real,1> ddchi,
                               View<const Real,1> rmassinv,
                               View<const Real,1> dnl,
                               View<const Real,1> chi,
                               View<const Real,1> dchi,
                               Real dt, bool is_rk,
                               View<int,1> nfail)
{ mpi::abort("westervelt_solve_accel_gpu: not available on the Metal backend"); return 0; }

void compute_nl_kl_ac_gpu(Real w, View<const Real,1> b_chi, View<const Real,1> a_ddchi,
                          View<const int,2> conn, View<Real,2> kl)
{ mpi::abort("compute_nl_kl_ac_gpu: not available on the Metal backend"); }

} // namespace kernels
} // namespace WaveSem3D

#endif // __METAL_VERSION__
