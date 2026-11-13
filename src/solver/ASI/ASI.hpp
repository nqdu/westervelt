#ifndef _WSEM_FSI_SOLVER_H
#define _WSEM_FSI_SOLVER_H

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

    // simulation type, 'F' forward, 'C' reconstruct the forward field, 'A' adjoint; set before initialize()
    char SIMU_TYPE = 'F';

    // configs, owned by the caller and shared by every solver of the run
    const SolverConfig *param_ = nullptr;

    // dimensionless time step and source time origin, taken from the sub-solvers
    Real dt_ = 0, t0_ = 0;

    // fluid and solid solvers
    std::unique_ptr<AcousticSolver> acsol;
    std::unique_ptr<ElasticSolver> elsol;


private:

    // memory variables for fluid and solid coupling
    View<Real,4> pml_coupl_xi; // shape((nfaces_pml, NDIM, NDIM, NGLLSF)
    View<Real,3> pml_coupl_zeta; // shape(nfaces_pml, NDIM,NGLLSF)

    // previous-step input of the Newmark convolution recurrences, unused (and
    // unallocated) under RK. pml_prev_ac is the fluid field ac2el reads (chi.. in a
    // forward run, the adjoint potential in 'A'), pml_prev_el the solid field el2ac
    // reads (displacement forward, acceleration in 'A'); see advance_step()
    View<Real,2> pml_prev_ac; // shape(nfaces_pml, NGLLSF)
    View<Real,3> pml_prev_el; // shape(nfaces_pml, NDIM, NGLLSF)

    // Under LDDRK the coupling memory variables are ODE unknowns rather than
    // analytic convolutions, so they get their own 2N-storage integrator with
    // y = [pml_coupl_xi, pml_coupl_zeta]. They cannot live in the fluid/solid
    // state vectors: those are sized by each solver's own prepare_arrays(),
    // which runs before the coupling surfaces are known. Null under Newmark.
    std::unique_ptr<RKTimeScheme> rk_ptr;
    View<Real,4> pml_coupl_xi_rhs;   // same shape as pml_coupl_xi, slice of y_rhs
    View<Real,3> pml_coupl_zeta_rhs; // same shape as pml_coupl_zeta, slice of y_rhs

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
        t0_ = elsol->t0_;
    }

    void initialize();

    void finalize();
    void check_simu_parameters(); // check simulation parameters

    //IO
    void write_snapshot(int it);
    void sync_snapshot();
    void write_seismograms(int it) const;

    // compute seismograms on stations
    void compute_seismograms(int it);

    void run(); // the whole time loop, as SIMU_TYPE asks for

    // restart file of a split run: one file holding the fluid's, the solid's
    // and this solver's own checkpoint blocks, see AcousticSolver::write_restart()
    void write_restart() const;
    void read_restart();
    void iterate_time(int it,bool interp_seismograms = false); // iterate for one time step

private:
    void setup_coupling_pml(); // setup PML variables for ASI
    void rk_update(int istage,Real dt); // advance the coupling memory variables one LDDRK stage
    void advance_step(int it); // coupled step it, with nothing recorded or saved
    void couple_el2ac_(View<const Real,2> u, bool adjoint); // solid -> fluid interface term
    void couple_ac2el_(View<const Real,1> p, bool adjoint); // fluid -> solid interface term
    void reconstruct_step_(int it);     // SIMU_TYPE 'C' without any stepping back

    // CKPOINTING: the interface memory variables are this solver's own state, so
    // they get their own record alongside those of the two sub-solvers
    std::vector<std::pair<Real*,size_t>> checkpoint_blocks_() const;
    void open_checkpoint_();
    void write_checkpoint_();
    void read_checkpoint_();
    std::unique_ptr<WavefieldIO> wfio_ptr;

};

} // namespace WaveSem3D

#endif