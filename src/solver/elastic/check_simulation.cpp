#include "solver/elastic/ElasticSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"

#include "kernels/utils.hpp"
#include <cmath>

namespace WaveSem3D {

/**
 * @brief check stability for solver
 * 
 * @return Real max norm amplitude of the displ/pressure
 */
Real ElasticSolver:: 
check_stability() const
{
    using namespace constants;

    // find max norm of displ
    Real maxnorm = kernels::get_field_abs_max(View(displ.data_handle(),displ.size()), gpu::GPU_MODE);

    // mpi_max
    Real maxnorm_global;
    mpi::allreduce(&maxnorm,&maxnorm_global,1,MPI_MAX);
    maxnorm = maxnorm_global;

    // times the scaling factor
    Real SCALE_DISPL = param_->SCALE_FORCE * std::pow(mesh_->SCALE_LENGTH,2) / (SCALE_MODULUS);
    maxnorm *= SCALE_DISPL;

    return maxnorm;
    
}

} // namespace WaveSem3D