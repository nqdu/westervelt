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

/**
 * @brief Acoustic-Solid Interaction (ASI) solver class
 */
class ASISolver
{
public:

    // fluid and solid solvers
    std::unique_ptr<AcousticSolver> acsol;
    std::unique_ptr<ElasticSolver> elsol;


private:

    // memory variables for fluid and solid coupling
    View<Real,4> pml_coupl_xi; // shape((nfaces_pml, NDIM, NDIM, NGLLSF)
    View<Real,3> pml_coupl_zeta; // shape(nfaces_pml, NDIM,NGLLSF)

    // memory variables for fluid
    View<Real,2> pml_ddchi;

    // memory variables for solid
    View<Real,3> pml_displ;

    // pointers to mesh and material database
    int nfaces_pml; // number of faces in the PML region
    View<int,1> face2pml; // shape(nfaces) mapping from coupling face to pml face index, -1 if not in pml
    View<int,1> d_g2abs_map; // shape(nelmnts) device copy of mesh g2abs_map, -1 if not in absorbing layer
    View<Real,4> coefs_coupl_ac; // ac2el (acoustic-side) recurrence coefs, from face_ielem1/gll_nodes1; shape(nfaces_pml, 3, NDIM, NGLLSF)
    View<Real,4> coefs_coupl_el; // el2ac (elastic-side) recurrence coefs, from face_ielem2/gll_nodes2; shape(nfaces_pml, 3, NDIM, NGLLSF)

    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;

    MemoryPool pool_; // memory pool for FSI solver coupling variables

public:

    ASISolver() = default;

    ASISolver(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in);
    void build(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in
    );

    void setup_sources_receivers(const SeisOBS &system) {
        acsol->setup_sources_receivers(system);
        elsol->setup_sources_receivers(system);
    }

    void initialize();

    void finalize();
    void check_simu_parameters(); // check simulation parameters

    //IO
    void write_snapshot(int it);
    void sync_snapshot();
    void write_seismograms(int it) const;
    void read_adj_source();

    // compute seismograms on stations
    void compute_seismograms(int it);

    void forward_simulation(); // forward simulation
    void iterate_time(int it,bool interp_seismograms = false); // iterate for one time step

private: 
    void setup_coupling_pml(); // setup PML variables for ASI

};

} // namespace WaveSem3D

#endif