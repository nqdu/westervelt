#ifndef _WSEM_HEAT_SOLVER_H
#define _WSEM_HEAT_SOLVER_H

#include "solver/spmat/spmat.hpp"
#include "mesh/Mesh.hpp"
#include "database/database.hpp"
#include "solver/utils/config.hpp"
#include "solver/utils/PhysicsHalo.hpp"
#include "solver/utils/BCManager.hpp"
#include "mesh/SeisOBS.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace WaveSem3D
{

/**
 * @brief accumulate -K_theta * temperature into `force` for one MPI batch
 *
 * iphase 0 takes the elements on the MPI boundary, 1 the interior, so a caller
 * can overlap the halo exchange with the interior assembly. `enable_phys`
 * selects which mechanical regions the heat operator acts on (config.yaml
 * heat.materials).
 *
 * Free rather than a member because three different operators need exactly this
 * assembly -- the explicit step, SpMatOpHeat, and the TASI thermal block -- and
 * a second copy of it could only drift from this one. Note the sign: the kernel
 * carries the minus, so callers wanting +K flip it themselves.
 */
void accumulate_heat_stiffness(
    const Mesh &mesh,
    const MaterialDatabase &db,
    const uint8_t *enable_phys,
    View<const Real,1> temperature,
    View<Real,1> force,
    int iphase,
    bool gpu_mode);

// define a overload spmat operator for heat equation, which is a special case of acoustic equation with only one component
class SpMatOpHeat : public SpMatOpBase
{
public:
    SpMatOpHeat(const Mesh &mesh, const MaterialDatabase &db);
    void initialize();

    const Mesh *mesh_;
    const MaterialDatabase *db_;

    View<const Real,1> temperature_;
    View<const Real,3> conductivity_; // shape(nelmnts,NDIM,NGLLEM)
    View<const Real,1> rmass_; // mass matrix for heat equation, shape(ndof)
    mutable View<Real,1> mass_workspace_; // workspace for M*x, shape(ndof)
    const uint8_t *enable_phys_; // masks for each physics type, shape(MaterialType::SIZE)
    Real dt_; // time step size
    View<int,2> conn_;
    BCManager *bc_ptr_ = nullptr;

    mutable PhysicsHalo *halo_ptr; // halo for heat equation, used for MPI communication

    void initialize(Real dt, View<const Real,1> rmass,
                    const uint8_t *enable_phys, PhysicsHalo *halo,
                    View<int,2> conn, BCManager *bc_ptr);
    void set_vars(View<const Real,1> temperature,
                  View<const Real,3> conductivity) {
        temperature_ = temperature;
        conductivity_ = conductivity;
    }

    virtual void Adotx(View<const Real,1> x, View<Real,1> y) const override; // y = A * x

    // assemble a nodal field across ranks, matching AcousticSolver/ElasticSolver.
    // Takes the field because Adotx() assembles its output y, not a member.
    // Both are no-ops without a halo.
    void exchange_send(View<Real,1> field) const;
    void exchange_recv(View<Real,1> field) const;
};

class HeatSolver
{

public:
    HeatSolver() = default;

    // variables for heat equation
    int nelmnts,ndof; // no. of elements and dof in this slice, copy from mesh.nelmnts and mesh.ndof
    Real dt_; // time step size for heat equation, param_->dt
    int nstep; // number of time steps for heat equation, set by user

    // masks for each physics type, shape(MaterialType::SIZE)
    std::array<uint8_t, static_cast<size_t>(MaterialType::SIZE)> enable_phys; // has_material[mat_type] = 1 if this material type is used in this mesh

    View<int,2> conn; // connectivity for heat equation, copy from mesh.conn, shape(nelmnts,NGLLEM)
    View<Real,1> theta; // perturbation of temperature field (theta = T - T0) shape(ndof)

    int nevts = 0; // number of local heat sources
    Real t0_ = 0; // source time-function reference time
    View<int,1> evts_elemnts; // whole-mesh element id for each source, shape(nevts)
    View<Real,3> evts_terms; // source spatial weights, shape(nevts,1,NGLLEM)
    View<Real,3> stf_func; // source time functions, shape(nevts,1,nstep)

    std::vector<std::string> recv_names; // receiver names, shape(nrecvs)
    int nrecvs = 0; // number of local heat receivers
    View<int,1> recv_elemnts; // whole-mesh receiver element ids, shape(nrecvs)
    View<Real,2> recv_terms; // receiver interpolation weights, shape(nrecvs,NGLLEM)
    View<Real,3> seismo_theta; // receiver theta time series, shape(nstep,nrecvs,1)

    // SIMU_TYPE 'A': the temperature adjoint sources, reversed in time, at the
    // receivers, shape(nrecvs,1,nstep); sample g is the file's sample nstep-1-g.
    // Read by initialize() from OUTPUT_FILES/seismograms_adj_heat.h5.
    View<Real,3> stf_adj;


public:
    HeatSolver(const Mesh &mesh, const MaterialDatabase &db);

    // solver configuration, owned by the caller. dt_/nstep above are copies of
    // param_->dt/param_->nt, kept because the kernels take them directly.
    // simulation type, 'F' forward, 'A' adjoint (only as part of TASISolver, which
    // also restores the forward temperature for 'C'); set before initialize()
    char SIMU_TYPE = 'F';

    // Build the BCManager from config.yaml in initialize() (when the file exists).
    // Set to false before initialize() for natural (zero-flux) boundaries only and
    // no config.yaml at all -- the PDE smoother (solver/heat/smooth.cpp) does.
    bool use_boundary_conditions = true;

    const SolverConfig *param_ = nullptr;

    // configs
    void build(const Mesh *mesh_in, const MaterialDatabase *matdb_in,
               const SolverConfig &param_in);

    // one time step with whichever scheme param.TIME_SCHEME selects
    void iterate_time_dispatch(int it,bool interp_seismograms = false);

    // iterate for one time step, forward Euler scheme
    void iterate_time(int it,bool interp_seismograms = false);

    // iterate for one time step with Crank-Nicolson scheme
    void iterate_time_cn(int it,bool interp_seismograms = false);

    View<const Real,1> mass() const { return rmass_; }

    void initialize();

    void setup_sources_receivers(const SeisOBS &system);
    void compute_seismograms(int it);

    // Accumulate the external heat loads at time t into `field`: the Neumann
    // flux and the point sources. No conduction, no state advanced, so an
    // implicit scheme can ask for F on its own. See
    // ElasticSolver::add_external_loads.
    void add_external_loads(Real t, View<Real,1> field);

    // The halo and the boundary conditions, for an operator built outside this
    // class that must assemble and constrain the same way this one does -- the
    // TASI thermal block. Both may be null.
    PhysicsHalo *halo() const { return halo_ptr_.get(); }
    BCManager *bc() const { return bc_ptr_.get(); }

    // time loop, seismograms, snapshots and progress reporting
    void run();

    // CG iterations taken by the last Crank-Nicolson step. The operator
    // C + dt/2 K is solved unpreconditioned, so this is the dominant cost of an
    // implicit run and worth watching when a run feels slow.
    int cg_iters_last = 0;

    // report the diffusion number and, for the explicit scheme, refuse to run
    // past its stability limit
    void check_simu_parameters() const;

    // largest |theta| anywhere, reduced across ranks
    Real check_stability() const;

    // outputs
    void write_seismograms() const;
    void write_snapshot(int it);
    void assemble_global_field(const std::string &name, Real *glob_field) const;
    void finalize();

private:
    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;

    // mass matrix for heat equation, shape(ndof)
    View<Real,1> rmass_, rmassinv_;

    // data manager for host/device transfer
    MemoryPool pool_;

    // sparse matrix for heat equation
    std::unique_ptr<SpMatOpHeat> spmat_ptr_;

    // halo for heat equation, used for MPI communication
    std::unique_ptr<PhysicsHalo> halo_ptr_;

    // boundary conditions for heat equation
    std::unique_ptr<BCManager> bc_ptr_;

    // forces for K * T 
    View<Real,1> force_; // forces for K * T, shape(ndof)
    View<Real,1> rhs_; // Crank-Nicolson right-hand side, shape(ndof)


    // functions
    // Assemble -K_theta*theta into force_ for one element batch, mirroring
    // ElasticSolver::compute_forces: send_stage picks the MPI-boundary batch so the
    // halo exchange can overlap the inner one, and carries the heat loads (Neumann
    // flux and sources) so they land before the exchange assembles them. Accumulates,
    // so force_ must be zeroed before the first call.
    void compute_forces(Real t, bool send_stage);
    void initialize_mass_matrix_();
    void add_source_terms_(View<Real,1> field, Real t);
    void read_adjoint_sources_();

    // assemble a nodal field across ranks, matching AcousticSolver/ElasticSolver.
    // Takes the field because both the explicit and the Crank-Nicolson step
    // assemble force_ while SpMatOpHeat assembles its own output. No-ops
    // without a halo.
    void exchange_send(View<Real,1> field);
    void exchange_recv(View<Real,1> field);
};

} // namespace WaveSem3D

#endif // _WSEM_HEAT_SOLVER_H