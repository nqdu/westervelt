#ifndef _WSEM_ADJOINT_OPT_HPP_
#define _WSEM_ADJOINT_OPT_HPP_

#include "tensor.hpp"
#include "mesh/Mesh.hpp"
#include "database/database.hpp"
#include <memory>

namespace WaveSem3D
{

template<class Solver>
struct AdjointOpt
{
    std::unique_ptr<Solver> sol_a; // adjoint solver
    std::unique_ptr<Solver> sol_b; // adjoint solver for backward simulation


    AdjointOpt() = default;
    void build(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in
    );
};

} // namespace WaveSem3D

#endif // _WSEM_ADJOINT_OPT_HPP_