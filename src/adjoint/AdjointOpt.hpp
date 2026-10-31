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
    std::unique_ptr<Solver> sol_f; // adjoint solver for forward simulation


    AdjointOpt() = default;
    void build(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in
    );

    void compute_base_kernels(); 

    void compute_additional_kernels();

private:
    const Mesh *mesh_;
    const MaterialDatabase *matdb_;
    const SolverConfig &param_;

    // kernel database is a copy of matdb_
    MaterialDatabase kernel_db_;

    void create_new_db_();
};

} // namespace WaveSem3D

#endif // _WSEM_ADJOINT_OPT_HPP_