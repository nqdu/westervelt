#ifndef _WAVESEM_ACOUSTIC_SOLVER_H
#define _WAVESEM_ACOUSTIC_SOLVER_H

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

struct NewmarkFluid: public NewmarkTimeScheme {
    using NewmarkTimeScheme::NewmarkTimeScheme;

    // memory variables in PML
    View<Real,3> pml_grad_prev; // strain in PML, shape(nspec_abs,3,NGLLEM), Voigt notation
    View<Real,4> pml_time_coef; // time coefficients for PML update, shape(nspec_abs,3,NDIM,NGLLEM)
    View<Real,3> pml_M_rhs; // right hand side for M memory variable in PML, shape(nspec_abs,NDIM,NGLLEM)
    View<Real,3> pml_M_rhs_prev; // right hand side for M memory variable in PML, shape(nspec_abs,NDIM,NGLLEM)

    // attenuation memory variables
    View<Real,2> mem_coef; // shape(NSLS,3)
    View<Real,2> att_div_prev; // shape(nspec,NGLLEM)

    void init_pml(int nspec_abs);
    void init_att(int nspec);
};

struct RKFluid: public RKTimeScheme {
    using RKTimeScheme::RKTimeScheme; // inherit constructors
    size_t n_pml, n_att;
    View<Real,4> pml_mem_dN; // dN variable shape(nspec_abs,NDIM/NDIM^2,NGLLEM) or shape(nspec_abs,NDIM,NDIM,NGLLEM)
    View<Real,4> pml_mem_dM; // dM variable  shape(nspec_abs,NDIM,NGLLEM)
    View<Real,4> pml_mem_N_rk, pml_mem_M_rk; // shape as above
    View<Real,4> pml_time_coef; // rk beta coefs shape(nspec_abs,1,NDIM,NGLLEM)

    // rk variables for displ and veloc
    View<Real,1> chi_rk,dchi_rk;

    // memory variables for attenuation
    View<Real,4> att_mem_eps; // shape(nspec,NSLS,6,NGLLEM) // xx yy zz zx zy xy
    View<Real,4> att_mem_deps; // shape(nspec,NSLS,6,NGLLEM) // xx yy zz zx zy xy

    RKFluid() = default;
    void init_pml(int nspec_abs);
    void init_att(int nspec);
};

class AcousticSolver
{
public:
    AcousticSolver(const Mesh &mesh, const MaterialDatabase &db);

    // configs
    SolverConfig param;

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

    // events
    int nevts = 0; // local number of events
    View<int,1> evts_elemnts; // shape nevts
    View<int,1> evts_displ_elemnts; // shape(nevts), if single force used, u = u_0 + F
    View<Real,2> stf_func; // shape(nevts,nt)
    View<Real,2> evts_terms; // shape(nevts,NGLLEM)
    View<Real,3> evts_displ_terms; // adjoint source time function, shape(nevts,NDIM,nt)

    // recievers
    std::vector<std::string> recv_names; // receiver names, shape(nrecvs)
    View<int,1> recv_elemnts;  // receiver elements  shape(nrecvs)
    int nrecvs = 0;
    View<Real,2> recv_terms; // shape(nrecvs,NGLLEM)
    View<Real,3> stf_adj; // adjoint source time function, shape(nrecvs,NDIM,nt)

    // attenuation memory variables
    View<Real,4> att_mem_eps; // shape(nspec,NSLS,1,NGLLEM) divergence memory

    // PML arrays
    View<Real,3> Rtrans; // shape(nspec_abs,NDIM/NDIM^3,NGLLEM) transformation matrix for strain/stress in PML
    View<Real,3> Rsum; // shape(nspec_abs,NDIM/NDIM^2,NGLLEM) sum of Rtrans for each component
    View<Real,3> pml_grad; // shape(nspec_abs,NDIM,NGLLEM) gradient of shape function in PML
    View<Real,3> pml_mem_N; // N memory variables for PML, shape(nspec_abs,NDIM/NDIM^2,NGLLEM)
    View<Real,3> pml_mem_M; // M memory variable for stress in PML, shape(nspec_abs,NDIM,NGLLEM)
    View<Real,4> pml_BT; // B.T matrix for PML, shape(nspec_abs,NDIM,NDIM,NGLLEM) B[a,b] = jacomat[b,a] * jacodet * wgll3d

    // Newmark arrays
    std::unique_ptr<NewmarkFluid> nk_ptr;

    // RK arrays
    std::unique_ptr<RKFluid> rk_ptr;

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


    // data manager for host/device transfer
    DataManager dm_;
    DataManager dm_host_;  // for pinned memory allocation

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
    void forward_simulation();

    // force function
    void compute_forces(Real t,bool send_stage);
    void invert_mass_matrix();

    // iteration
    void newmark_update(int iphase);

    // iterate for one time step
    void iterate_time(int it,bool interp_seismograms = false);

    // synchronize
    void exchange_send();
    void exchange_recv();

    //IO
    void write_snapshot(int it);
    void sync_snapshot();
    void write_seismograms(int it) const;
    void read_adj_source();

    // field operations
    void assemble_global_field(const std::string &name, Real *glob_field) const;

    // for save forward option
    void read_subsample_field(int it);
    void write_subsample_field(int it);
    void write_final_slice() const;
    void read_final_slice();


    // displ/
    void compute_displ();

    // stability function
    Real check_stability() const;

    // compute seismograms on stations
    void compute_seismograms(int it);

    void finalize();

private:
    // prepare functions
    void compute_mass_matrix();
    void prepare_comm_arrays();
    void prepare_arrays();
    void prepare_seismograms();
    void prepare_pml_coefs();
    void prepare_boundary_conditions();

    // prepare files for dumping/fetching forward wavefield
    void prepare_checkpoint_files();

    // transfer abs_inner data to global data
    void trans_abs_inner_field(int it,const bool backward = false);

    // add source
    void add_source_terms(Real t);

    // host-device transfer for gpu solver
    void sync_host();

};

} // namespace WaveSem3D

#endif
