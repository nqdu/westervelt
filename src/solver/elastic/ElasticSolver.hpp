#ifndef _WSEM_ELASTIC_SOLVER_H
#define _WSEM_ELASTIC_SOLVER_H

#include "mesh/Mesh.hpp"
#include "database/database.hpp"
#include "solver/utils/config.hpp"
#include "solver/utils/PhysicsHalo.hpp"
#include "solver/timescheme/TimeScheme.hpp"
#include "share/io/WavefieldIO.hpp"
#include "mesh/SeisOBS.hpp"
#include "solver/utils/BCManager.hpp"

#include <memory>

namespace WaveSem3D
{

class ElasticSolver
{
public:
    ElasticSolver(const Mesh &mesh, const MaterialDatabase &db);

    // simulation type, 'F' forward, 'C' reconstruct the forward field, 'A' adjoint; set before initialize()
    char SIMU_TYPE = 'F';

    // configs, owned by the caller and shared by every solver of the run
    const SolverConfig *param_ = nullptr;

    // dimensionless time step and source time origin, set in build()/initialize()
    Real dt_ = 0, t0_ = 0;

    // constants
    int nspec; // number of elements
    int nspec_abs; // number of elements in the absorbing layer
    int ndof; // number of dof

    // arrays 
    View<int,1> h_dof_lookup; // mapping from global to local dof, shape(mesh.ndof)
    View<int,2> h_conn; // connectivity, shape(nspec,NGLLEM)
    View<int,1> dof_lookup; // mapping from global to local dof, shape(mesh.ndof)
    View<int,2> conn; // connectivity, shape(nspec,NGLLEM)

    // wavefield
    View<Real,2> displ,veloc,accel; // shape(ndof,NDIM)
    View<Real,3> strain; // shape(nspec,6,NGLLEM)

    // events
    int nevts; // local number of events
    View<int,1> evts_elemnts; // shape nevts
    View<Real,3> stf_func; // storage for one window of the stf axis, shape(nevts,NDIM,NT_STF+2), see stf_window()
    View<Real,3> evts_terms; // shape(nevts,NDIM,NGLLEM)

    // recievers
    std::vector<std::string> recv_names; // receiver names, shape(nrecvs)
    // View<double,2> h_recv_locs; // receiver locations, shape(nrecvs,NDIM)
    View<int,1> recv_elemnts;  // receiver elements  shape(nrecvs)
    int nrecvs;
    View<Real,2> recv_terms; // shape(nrecvs,NGLLEM)
    View<Real,3> stf_adj; // storage for one window of the adjoint sources, shape(nrecvs,NDIM,NT_STF+2), see stf_window()

    // seismograms
    View<Real,3> seismo_d,seismo_a,seismo_v; // shape(nt_seismo,nrecvs_loc,NDIM)
    View<Real,3> seismo_st; // strain,  shape(nt_seismo,nrecvs_loc,6)

    // communication halos
    std::unique_ptr<PhysicsHalo> halo_ptr;

    // Newmkark Arrays
    std::unique_ptr<NewmarkTimeScheme> nk_ptr;

    // Runge-Kutta arrays
    std::unique_ptr<RKTimeScheme> rk_ptr;

    // boundary conditions
    std::unique_ptr<BCManager> bc_ptr;

    // attenuation memory variables, public for the adjoint kernels (src/adjoint),
    // advanced inside ViscoElastic::compute_stress
    // (kernels/constituitive.hpp) rather than by a pass of their own. Under Newmark
    // att_eps stores the SHIFTED variable b = att + (c1/c0)*strain, which makes it the
    // complete attenuation state; under RK it is a slice of the rk state vector.
    View<Real,4> att_eps; // shape(nspec,NSLS,6,NGLLEM) // xx yy zz zx zy xy
    // rk d(att)/dt slot of y_rhs, shape(nspec,NSLS,6,NGLLEM); empty under Newmark,
    // where the shifted variable b needs no previous-strain buffer
    View<Real,4> att_eps_rhs;
    View<Real,2> mem_coef; // shape(NSLS,3) = (c0,c1,c2) Newmark; (NSLS,1) = w_sls RK

private: 
    const Mesh *mesh_;
    const MaterialSolid *mat_solid_;
    const MaterialDatabase *mat_db_;
    int elem_offset_; // element offset in this slice
    int cnt_reg_mpi_, cnt_pml_mpi_, cnt_reg_inner_, cnt_pml_inner_; // counts for mpi and inner elements

    // scale factors, backup
    Real SCALE_RHO,SCALE_MODULUS;

    // mass matrix inverse, shape(ndof,NDIM)
    View<Real,2> rmassinv; // shape(ndof,NDIM)

    // Lumped mass at the injection interface, rho * jacodet * wgll3d, keyed on the
    // FACE like discontinuity_bc.u/a/traction. This is the diagonal of M^- in the
    // DT_Gamma - M^- Dw..Gamma load of CPML.pdf (8.14); built by compute_mass_matrix()
    // so it cannot drift from the mass the solution is divided by.
    View<Real,2> mass_wd; // shape(nfaces,NGLLSF)

    // taper matrix
    View<Real,2> mask_taper; // shape(ndof,NDIM)

    // displ of every step of the segment being replayed, shape(nt_dump,ndof*NDIM)
    View<Real,2> buf_ckpt;

    // PML arrays
    View<Real,4> pml_grad; // shape(nspec_abs,NDIM,NDIM,NGLLEM) gradient of shape function in PML
    View<Real,3> Rtrans; // shape(nspec_abs,NDIM/NDIM^3,NGLLEM) transformation matrix for strain/stress in PML
    View<Real,3> Rsum; // shape(nspec_abs,NDIM/NDIM^2,NGLLEM) sum of Rtrans for each component
    View<Real,4> pml_N; // N memory variables for PML, shape(nspec_abs,NDIM,NDIM/NDIM^2,NGLLEM)
    View<Real,4> pml_M; // M memory variable for stress in PML, shape(nspec_abs,NDIM,NDIM,NGLLEM)
    View<Real,4> pml_M_rhs; // persistent (previous-step) RHS for M memory variable in PML, shape(nspec_abs,NDIM,NDIM,NGLLEM)
    View<Real,4> pml_N_rhs; // rk residual slot for the N memory variable, empty under Newmark


    // convolutional memory variables, shared by Newmark and RK time schemes
    View<Real,4> pml_time_coef; // shape(nspec_abs, 3/1, NDIM, N)


    // checkpointing for forward wavefield
    std::unique_ptr<WavefieldIO> wfio_ptr;

    // gpu mode
    bool gpu_mode_ = false;

    // data manager for host/device transfer
    MemoryPool pool_;



public:
    // host buffers for io
    View<Real,2> h_displ,h_veloc,h_accel;

    // host buffer for strains
    View<Real,3> h_strain;

    // host buffer for seismograms
    View<Real,3> h_seismo_d,h_seismo_a,h_seismo_v,h_seismo_st;

    // constructor
    ElasticSolver() = default;

    ElasticSolver(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in
    );

    void build(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in
    );

    // initialize forward/adjoint
    void initialize();
    void check_simu_parameters() const;

    // source and receivers
    void setup_sources_receivers(const SeisOBS &system);

    // forward functions
    void run();

    // force function
    void compute_forces(Real t,bool send_stage);

    // Accumulate everything on the RIGHT of M u.. + K u = F -- point sources (or
    // adjoint sources), the Neumann traction and the discontinuity flux -- into
    // `field` at time t. No stiffness, and no state advanced, so an implicit
    // solver can ask for the load on its own; compute_forces() calls it at the
    // send stage so the halo assembles the loads along with -K u.
    void add_external_loads(Real t, View<Real,2> field);

    // load the source window (adjoint sources for 'A') of steps it .. it+NT_STF-1,
    // it % NT_STF == 0
    void stf_window(int it);
    void invert_mass_matrix();

    // iteration
    void newmark_update(int iphase,Real dt);
    void rk_update(int istage,int iphase,Real dt);

    // damp the wavefield inside the sponge layer, no-op without one
    void apply_sponge_taper();

    // iterate for one time step
    void iterate_time(int it,bool interp_seismograms = false); 

    // advance the wavefield one step of size dt (negative to replay backward), with
    // nothing recorded or saved. A coupled solver drives its own step instead.
    void advance_step(int it);

    // synchronize
    void exchange_send();
    void exchange_recv();

    //IO
    void write_snapshot(int it);
    void sync_snapshot();
    void write_seismograms(int it) const;

    // field operations
    void assemble_global_field(const std::string &name, Real *glob_field) const;

    // for save forward option
    void read_state(int it);
    void write_state(int it);

    // CKPOINTING: the state f_{-1} of a segment, and the rows of its replay in buf_ckpt
    void write_checkpoint();
    void read_checkpoint();
    void store_ckpt_row(int irow);
    void load_ckpt_row(int irow);
    void write_final_slice() const;
    void read_final_slice();

    // The contiguous blocks that make up this solver's restart state, in a fixed
    // order shared by the buffer sizing, both CKPOINTING paths and the split-run
    // restart, so they can never drift apart. Public for the coupled solvers, whose
    // restart file holds their sub-solvers' state too. See checkpoint.cpp.
    std::vector<std::pair<Real*,size_t>> checkpoint_blocks() const;

    // restart files of a split run (simulation.it_begin, save_restart):
    // write_restart() dumps checkpoint_blocks() at global step it_begin + nt - 1,
    // read_restart() loads the one at it_begin - 1; both build the file themselves.
    void write_restart() const;
    void read_restart();

    // stability function
    Real check_stability() const;

    // compute seismograms on stations
    void compute_seismograms(int it);

     // strain computation
    void compute_strain();

    void finalize();

private:
    // Source time functions, one window (chunk of param_->NT_STF steps, NT_STF + 2
    // samples) at a time, computed by seis_ as the run reaches it; adjoint sources the
    // same, read from their files. Sample g of the forward axis is at t0_ + g*dt_, global
    // over a split run. h_stf_func_/h_stf_adj_ are the host side of stf_func/stf_adj:
    // a staging copy on the GPU, the same arrays on the CPU. stf_g0_ is the
    // first sample of the window loaded, forward or adjoint (the kernels' it_offset).
    const SeisOBS *seis_ = nullptr;
    View<Real,3> h_stf_func_, h_stf_adj_;
    int stf_g0_ = 0;

    void adj_window_(int g0);

    // prepare functions
    void compute_mass_matrix();
    void prepare_comm_arrays();
    void prepare_arrays();
    void prepare_seismograms();
    void prepare_pml_arrays();
    void prepare_att_arrays();
    void prepare_boundary_conditions();

    // sizes of the attenuation / PML blocks inside the rk state vector
    // y = [u,v,att_eps,pml_M,pml_N]; each is 0 when that feature is off
    size_t rk_natt_() const;
    size_t rk_npml_() const;

    // prepare files for dumping/fetching forward wavefield
    void prepare_checkpointing();

    // SIMU_TYPE 'C' without any stepping back: restore or re-simulate step `it`
    void reconstruct_step_(int it);

    // transfer abs_inner data to/from global data
    void trans_abs_inner_field(const bool read_abs);

    // host-device transfer for gpu solver
    void sync_host();

};

} // namespace WaveSem3D

#endif
