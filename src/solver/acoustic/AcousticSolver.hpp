#ifndef _WSEM_ACOUSTIC_SOLVER_H
#define _WSEM_ACOUSTIC_SOLVER_H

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

class AcousticSolver
{
public:
    AcousticSolver(const Mesh &mesh, const MaterialDatabase &db);

    // simulation type, 'F' forward, 'C' reconstruct the forward field, 'A' adjoint; set before initialize()
    char SIMU_TYPE = 'F';

    // configs, owned by the caller and shared by every solver of the run
    const SolverConfig *param_ = nullptr;

    // dimensionless time step and source time origin, set in build()/initialize()
    Real dt_ = 0, t0_ = 0;

    // constants
    int nspec = 0; // number of elements
    int nspec_abs = 0; // number of elements in the absorbing layer
    int ndof = 0; // number of dof

    // arrays
    View<int,1> h_dof_lookup; // mapping from global to local dof, shape(mesh.ndof)
    View<int,2> h_conn; // connectivity, shape(nspec,NGLLEM)
    View<int,1> dof_lookup; // mapping from global to local dof, shape(mesh.ndof)
    View<int,2> conn; // connectivity, shape(nspec,NGLLEM)

    // wavefield
    View<Real,1> chi,dchi,ddchi; // shape(ndof)
    View<Real,3> displ; // shape(nspec,NDIM,NGLLEM)
    View<Real,1> rmassinv; // shape(ndof)

    // taper matrix, empty without a sponge layer
    View<Real,1> mask_taper; // shape(ndof)

    // events
    int nevts = 0; // local number of physical events
    // Time series per event: 1 without attenuation, NSLS+1 with, where row 0 is the
    // raw stf S and row 1+p is G_p = exp(-w_p t)H*S. The compliance filter J varies
    // over the source element, so its per-GLL-point form is rebuilt in the kernel
    // from these NSLS+1 series and the material arrays rather than being tabulated
    // per point. See setup_sources_receivers() and add_forward_source_visco_ac().
    int nstf_src = 1;
    View<int,1> evts_elemnts; // shape(nevts)
    // shape(nevts), 1 for a force source, 0 for a pressure source. Only the
    // pressure source is filtered by the compliance, so this selects the branch in
    // add_forward_source_visco_ac(). A predicate, not an index -- hence one byte.
    View<uint8_t,1> evts_is_force;
    View<Real,3> stf_func; // storage for one window of the stf axis, shape(nevts,nstf_src,NT_STF+2), see stf_window()
    View<Real,2> evts_terms; // shape(nevts,NGLLEM)
    // displacement source F, already divided by w_q*jacodet so that adding it to
    // displ reproduces the point force exactly, shape(nevts,NDIM,N)
    View<Real,3> evts_displ_terms;

    // recievers
    std::vector<std::string> recv_names; // receiver names, shape(nrecvs)
    View<int,1> recv_elemnts;  // receiver elements  shape(nrecvs)
    int nrecvs = 0;
    View<Real,2> recv_terms; // shape(nrecvs,NGLLEM)
    View<Real,3> stf_adj; // storage for one window of the adjoint sources, shape(nrecvs,NDIM,NT_STF+2), see stf_window()

    // Where the 'A' run reads its adjoint sources, and how it scales them to the
    // solver's units (adj_window_()). The defaults are this solver's own:
    // seismograms_adj_ac.h5 / NET.STA.BXP.adj.bin, a source in physical units of
    // pressure * time^... integrated twice (scale_pressure * scale_t^3). A wrapper
    // whose unknown is something else (WesterveltSolver: the pressure itself, source
    // the residual) sets them before initialize(); a non-empty adj_tag names the
    // files seismograms_adj_<adj_tag>.h5 / NET.STA.BXP.<adj_tag>.adj.bin.
    // adj_component is the component read: BXP, or BXR, which misfit.py fills with
    // the residual itself next to BXP (TASISolver).
    std::string adj_tag;
    std::string adj_component = "BXP";
    int adj_scale_t_power = 3;

    // Attenuation memory variables g^p of CPML.pdf (7.11), ELEMENT-WISE. (7.12) alone
    // would make them nodal -- it drives them with ddchi at unit coefficient, so g^p
    // would be a C^0 field on the same dofs as chi -- but (8.17) drives the negative
    // side of a wavefield discontinuity with chi..^- = chi..^+ + Dchi..Gamma, so g^p
    // jumps across Gamma and cannot be stored per dof. Shape (nspec,NSLS,N), N padded
    // on the device: this matches Dfactor_k(ispec,p,q) index for index, so
    // compute_att_force_ac reads both with one triple, and one block per element with
    // one thread per GLL point keeps every write private (no atomics).
    View<Real,3> att_ddchi;   // shape(nspec,NSLS,N)
    View<Real,3> att_ddchi_rhs; // rk only: d(g^p)/dt slot of y_rhs, same shape
    View<Real,2> mem_coef; // shape(NSLS,3)
    View<Real,2> h_mem_coef; // host mirror of mem_coef, read by compute_mass_matrix

    // Wavefield injection, CPML.pdf (8.17). Both are keyed on the FACE, exactly like
    // discontinuity_bc.u/a/traction, so the face loop reads them directly and conn_wd
    // decodes them the same way the strain kernels do.
    //
    // mass_wd is the lumped mass weight at the interface points -- the diagonal of M^-
    // in the -M^- Dchi..Gamma term of (8.17): kappa^-1 * jacodet * wgll3d for the fluid
    // (rho * jacodet * wgll3d for the solid). With attenuation under Newmark the
    // eliminated system (7.18) replaces M_U by M_U + Gamma M_R, so this carries the
    // same weight compute_mass_matrix() assembles -- otherwise the injected
    // acceleration and the mass it is later divided by would disagree.
    View<Real,2> mass_wd;       // shape(nfaces,NGLLSF)
    View<Real,3> ddchi_wd_prev; // shape(nfaces,NGLLSF,1), Dchi..Gamma at step n

    // Previous step's acceleration, the chi..n that the g^p recurrence of CPML.pdf
    // (7.15) needs. ddchi is the force accumulator during compute_forces and is
    // overwritten by the mass inverse, so chi..n has to be parked here first.
    // EMPTY unless the fluid attenuates -- nothing else reads it.
    View<Real,1> ddchi_prev; // shape(ndof)

    // PML arrays
    View<Real,3> Rtrans; // shape(nspec_abs,NDIM/NDIM^3,NGLLEM) transformation matrix for strain/stress in PML
    View<Real,3> Rsum; // shape(nspec_abs,NDIM/NDIM^2,NGLLEM) sum of Rtrans for each component
    View<Real,3> pml_grad; // shape(nspec_abs,NDIM,NGLLEM) gradient of shape function in PML
    View<Real,3> pml_N; // N memory variables for PML, shape(nspec_abs,NDIM/NDIM^2,NGLLEM)
    View<Real,3> pml_M; // M memory variable for stress in PML, shape(nspec_abs,NDIM,NGLLEM)
    View<Real,3> pml_M_rhs; // persistent (previous-step) RHS for M memory variable in PML, shape(nspec_abs,NDIM,NGLLEM)
    View<Real,3> pml_N_rhs; // rk residual slot for the N memory variable, empty under Newmark
    View<Real,4> pml_time_coef; // shape(nspec_abs, 3/1, NDIM, N)

    // Newmark arrays
    std::unique_ptr<NewmarkTimeScheme> nk_ptr;

    // RK arrays
    std::unique_ptr<RKTimeScheme> rk_ptr;

    // seismograms
    View<Real,2> seismo_p; // shape(nt_seismo,nrecvs_loc)
    View<Real,3> seismo_d; // displacement,  shape(nt_seismo,nrecvs_loc,3)

    // communication halos
    std::unique_ptr<PhysicsHalo> halo_ptr;


    // boundary conditions
    std::unique_ptr<BCManager> bc_ptr;

private:
    const Mesh *mesh_ = nullptr;
    const MaterialFluid *mat_fluid_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;
    int elem_offset_ = 0; // element offset in this slice
    int cnt_reg_mpi_ = 0, cnt_pml_mpi_ = 0, cnt_reg_inner_ = 0, cnt_pml_inner_ = 0; // counts for mpi and inner elements

    // scale factors, backup
    Real SCALE_RHO = 0.0, SCALE_MODULUS = 0.0;

    // pointers for checkpointing
    std::unique_ptr<WavefieldIO> wfio_ptr;

    // [chi, chi..] of every step of the segment being replayed, shape(nt_dump,2*ndof)
    View<Real,2> buf_ckpt;


    // data manager for host/device transfer
    MemoryPool pool_;

public:
    // host buffers for io
    View<Real,1> h_chi,h_dchi,h_ddchi;

    // host buffer for strains
    View<Real,3> h_displ;

    // host buffer for seismograms
    View<Real,3> h_seismo_d;
    View<Real,2> h_seismo_p;

    // constructor
    AcousticSolver() = default;

    AcousticSolver(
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

    // Accumulate everything on the RIGHT of M chi.. + K chi = F -- point sources
    // (or adjoint sources), the Neumann load and the injected discontinuity --
    // into `field` at time t. No stiffness, no state advanced; compute_forces()
    // calls it at the send stage. See ElasticSolver::add_external_loads.
    void add_external_loads(Real t, View<Real,1> field);

    // load the source window (adjoint sources for 'A') of steps it .. it+NT_STF-1,
    // it % NT_STF == 0
    void stf_window(int it);

    // ddchi <- rmassinv * ddchi, then complete_acceleration()
    void invert_mass_matrix();

    // the part of invert_mass_matrix() after the mass inverse: Dirichlet/fixed
    // conditions on ddchi and the memory-variable update driven by it. For a
    // solver that forms chi.. itself (WesterveltSolver)
    void complete_acceleration();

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


    // displ/
    void compute_displ();

    // element-wise grad(field)/rho at the regular elements, into `out` (shape
    // (nspec,NDIM,N)), for any potential-like field of shape(ndof); no injected
    // discontinuity, no PML. For the adjoint kernels: changes no state
    void compute_grad_elem(View<const Real,1> field, View<Real,3> out) const;

    // stability function
    Real check_stability() const;

    // compute seismograms on stations
    void compute_seismograms(int it);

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
    // the G_p recurrence of the pressure sources at the first sample of each chunk c,
    // (nchunks,nevts,nstf_src): S of the sample before, then G_1..G_NSLS
    std::vector<double> gp_state_;

    void adj_window_(int g0);

    // prepare functions
    void compute_mass_matrix();
    void prepare_comm_arrays();
    void prepare_arrays();
    void prepare_seismograms();
    void prepare_pml_coefs();
    void prepare_att_arrays();
    void prepare_boundary_conditions();

    // lumped mass + previous-step jump at the injection interface, CPML.pdf (8.17);
    // called from compute_mass_matrix() so the two weights cannot disagree
    void prepare_discontinuity_mass_();

    // sizes of the attenuation / PML blocks inside the rk state vector
    // y = [chi,dchi,att_ddchi,pml_M,pml_N]; each is 0 when that feature is off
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
