#include "src/adjoint/AdjointOpt.hpp"
#include "src/kernels/frechet_el.hpp"
#include "src/solver/elastic/ElasticSolver.hpp"

namespace WaveSem3D
{

template<class Solver>
void AdjointOpt<Solver>::compute_base_kernels()
{
    // Implementation for computing base kernels
    if constexpr (std::is_same_v<Solver, ElasticSolver>)
    {
        // Specific implementation for ElasticSolver
    }
}

template<class Solver>
void AdjointOpt<Solver>::compute_additional_kernels()
{
    // Implementation for computing additional kernels
}

}