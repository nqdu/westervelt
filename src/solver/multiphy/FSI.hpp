#ifndef _WAVESEM_FSI_SOLVER_H
#define _WAVESEM_FSI_SOLVER_H

#include "constants.hpp"
#include "numerical.hpp"
#include "tensor.hpp"

#include "solver/acoustic/AcousticSolver.hpp"
#include "solver/elastic/ElasticSolver.hpp"

#include <memory>

namespace WaveSem3D
{

class FSISolver
{

private:

    // memory variables for fluid and solid coupling
    View<Real,4> pml_coupl_xi; // shape((nfaces_pml, NDIM, NDIM, NGLLSF)
    View<Real,3> pml_coupl_zeta; // shape(nfaces_pml, NDIM,NGLLSF)

    // memory variables for fluid
    View<Real,2> pml_ddchi;
    View<Real,2> pml_ddchi_prev;

    // memory variables for solid
    View<Real,3> pml_displ;
    View<Real,3> pml_displ_prev;

    // fluid and solid solvers
    std::unique_ptr<AcousticSolver> fluid_solver_;
    std::unique_ptr<ElasticSolver> solid_solver_;

    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;

    DataManager dm_; // data manager for FSI solver, used to manage memory for coupling variables

public:

    FSISolver() = default;

    FSISolver(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in);
    void build(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in
    );

    void setup_sources_receivers(const SeisOBS &system) {
        fluid_solver_->setup_sources_receivers(system);
        solid_solver_->setup_sources_receivers(system);
    }
    
    void initialize() {
        fluid_solver_->initialize();
        solid_solver_->initialize();
    } // initialize solver

    void check_simu_parameters(); // check simulation parameters

    void forward_simulation(); // forward simulation

    void iterate_time(int it,bool interp_seismograms = false); // iterate for one time step

};

} // namespace WaveSem3D

#endif