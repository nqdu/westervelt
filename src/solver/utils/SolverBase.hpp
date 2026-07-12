#ifndef _WAVESEM_SOLVER_BASE_H
#define _WAVESEM_SOLVER_BASE_H

#pragma once

#include <string>
#include "mesh/Mesh.hpp"
#include "material/database.hpp"

namespace WaveSem3D {

class SolverBase {
public:
    SolverBase() = default;
    virtual ~SolverBase() = default;

    virtual void initialize() = 0;

    virtual void assemble_global_field(
        const std::string &name,
        Real *global_field) const = 0;

private:
    const Mesh *mesh_;
    const MaterialDatabase *matdb_;
    int elem_offset_;
    int cnt_reg_mpi_, cnt_pml_mpi_, cnt_reg_inner_, cnt_pml_inner_; // counts for mpi and inner elements

    // scale factors, backup
    Real SCALE_RHO,SCALE_MODULUS;
};

} // namespace WaveSem3D

#endif