#include "solver/acoustic/AcousticSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"

#include "kernels/utils.hpp"

namespace WaveSem3D {

/**
 * @brief check stability for solver
 *
 * @return Real max norm amplitude of the pressure
 */
Real AcousticSolver::
check_stability() const
{
    // find max norm of ddchi (second derivative of pressure potential)
    Real maxnorm = kernels::get_field_abs_max(
        View(ddchi.data_handle(), ddchi.size()),
        gpu::GPU_MODE
    );

    Real maxnorm_global;
    mpi::allreduce(&maxnorm, &maxnorm_global, 1, MPI_MAX);

    const Real scale_pressure = param_->SCALE_FORCE * mesh_->SCALE_LENGTH;
    return maxnorm_global * scale_pressure;
}

} // namespace WaveSem3D
