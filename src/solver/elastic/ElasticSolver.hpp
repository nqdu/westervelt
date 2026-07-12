#ifndef _WAVESEM_ELASTIC_SOLVER_H
#define _WAVESEM_ELASTIC_SOLVER_H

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

struct NewmarkSolid: public NewmarkTimeScheme {
    using NewmarkTimeScheme::NewmarkTimeScheme; // inherit constructors

    // memory variables in PML
    View<Real,4> pml_grad_prev; // gradient in PML, shape(nspec_abs,NDIM,NDIM,NGLLEM)
    View<Real,4> pml_M_rhs; // right hand side for M memory variable in PML, shape(nspec_abs,NDIM,NDIM,NGLLEM)
    View<Real,4> pml_M_rhs_prev; // right hand side for M memory variable in PML, shape(nspec_abs,NDIM,NDIM,NGLLEM)
    View<Real,4> pml_time_coef; // time coefficients for PML update, shape(nspec_abs,3,NDIM,NGLLEM)
    
    // attenuation memory variables
    View<Real,2> mem_coef; // shape(NSLS,3)
    View<Real,3> strain_prev; // shape(nspec,6,NGLLEM)  voigt notation

    void init_pml(int nspec_abs);
    void init_att(int nspec);
};

struct RKSolid: public RKTimeScheme {
    using RKTimeScheme::RKTimeScheme; // inherit constructors
    size_t n_pml, n_att;
    View<Real,4> pml_mem_dN; // dN variable shape(nspec_abs,NDIM,NDIM^2,NGLLEM) or shape(nspec_abs,NDIM,NDIM,NGLLEM)
    View<Real,4> pml_mem_dM; // dM variable  shape(nspec_abs,NDIM,NDIM,NGLLEM)
    View<Real,4> pml_mem_N_rk, pml_mem_M_rk; // shape as above
    View<Real,4> pml_time_coef; // rk beta coefs shape(nspec_abs,1,NDIM,NGLLEM)

    // rk variables for displ and veloc
    View<Real,2> displ_rk,veloc_rk;

    // memory variables for attenuation
    View<Real,4> att_mem_eps; // shape(nspec,NSLS,6,NGLLEM) // xx yy zz zx zy xy
    View<Real,4> att_mem_deps; // shape(nspec,NSLS,6,NGLLEM) // xx yy zz zx zy xy

    RKSolid() = default;
    void init_pml(int nspec_abs);
    void init_att(int nspec);
};

class ElasticSolver
{
public:
    ElasticSolver(const Mesh &mesh, const MaterialDatabase &db);

    // configs
    SolverConfig param;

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
    View<Real,3> stf_func; // shape(nevts,NDIM,nt)
    View<Real,3> evts_terms; // shape(nevts,NDIM,NGLLEM)

    // recievers
    std::vector<std::string> recv_names; // receiver names, shape(nrecvs)
    // View<double,2> h_recv_locs; // receiver locations, shape(nrecvs,NDIM)
    View<int,1> recv_elemnts;  // receiver elements  shape(nrecvs)
    int nrecvs;
    View<Real,2> recv_terms; // shape(nrecvs,NGLLEM)
    View<Real,3> stf_adj; // adjoint source time function, shape(nrecvs,NDIM,nt)

    // attenuation memory variables
    View<Real,4> att_mem_eps; // shape(nspec,NSLS,6,NGLLEM) // xx yy zz zx zy xy

    // seismograms
    View<Real,3> seismo_d,seismo_a,seismo_v; // shape(nt_seismo,nrecvs_loc,NDIM)
    View<Real,3> seismo_st; // strain,  shape(nt_seismo,nrecvs_loc,6)

    // communication halos
    std::unique_ptr<PhysicsHalo> halo_ptr;

private: 
    const Mesh *mesh_;
    const MaterialSolid *mat_solid_;
    const MaterialDatabase *mat_db_;
    int elem_offset_; // element offset in this slice
    int cnt_reg_mpi_, cnt_pml_mpi_, cnt_reg_inner_, cnt_pml_inner_; // counts for mpi and inner elements

    // host buffers for io
    View<Real,2> h_displ_,h_veloc_,h_accel_;

    // host buffer for strains
    View<Real,3> h_strain_;

    // host buffer for seismograms
    View<Real,3> h_seismo_d_,h_seismo_a_,h_seismo_v_,h_seismo_st_;

    // scale factors, backup
    Real SCALE_RHO,SCALE_MODULUS;

    // mass matrix inverse, shape(ndof,NDIM)
    View<Real,2> rmassinv; // shape(ndof,NDIM)

    // taper matrix
    View<Real,2> mask_taper; // shape(ndof,NDIM)

    // PML arrays
    View<Real,4> pml_grad; // shape(nspec_abs,NDIM,NDIM,NGLLEM) gradient of shape function in PML
    View<Real,3> Rtrans; // shape(nspec_abs,NDIM/NDIM^3,NGLLEM) transformation matrix for strain/stress in PML
    View<Real,3> Rsum; // shape(nspec_abs,NDIM/NDIM^2,NGLLEM) sum of Rtrans for each component
    View<Real,4> pml_mem_N; // N memory variables for PML, shape(nspec_abs,NDIM,NDIM/NDIM^2,NGLLEM)
    View<Real,4> pml_mem_M; // M memory variable for stress in PML, shape(nspec_abs,NDIM,NDIM,NGLLEM)
    View<Real,4> pml_BT; // B.T matrix for PML, shape(nspec_abs,NDIM,NDIM,NGLLEM) B[a,b] = jacomat[b,a] * jacodet * wgll3d
    
    // Newmkark Arrays
    std::unique_ptr<NewmarkSolid> nk_ptr;

    // Runge-Kutta arrays
    std::unique_ptr<RKSolid> rk_ptr;

    // pointers for checkpointing
    int npts_abs_inner_;
    View<int,1> abs_inner_nodes; // shape(npts_abs_inner)
    View<Real,3> field_abs_inner; // shape(npts_abs_inner,3,3): one step's displ,veloc,accel
    std::unique_ptr<WavefieldIO> wfio_ptr;

    // boundary conditions
    std::unique_ptr<BCManager> bc_ptr;

    // gpu mode
    bool gpu_mode_ = false;

    // data manager for host/device transfer
    DataManager dm_;
    DataManager dm_host_;  // for pinned memory allocation



public:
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
    void forward_simulation();

    // force function
    void compute_forces(Real t,bool send_stage);
    void invert_mass_matrix();

    // iteration 
    void newmark(int iphase);
    void runge_kutta(int istage,int iphase);

    // iterate for one time step
    void iterate_time(int it,bool interp_seismograms = false); 
    void iterate_time_rk(int it,bool interp_seismograms = false); 

    // synchronize
    void exchange_send();
    void exchange_recv();

    //IO 
    void write_snapshot(int it);
    void write_seismograms(int it) const;
    void read_adj_source();

    // field operations
    void assemble_global_field(const std::string &name, Real *glob_field) const;
    
    // for save forward option
    void read_subsample_field(int it);
    void write_subsample_field(int it);
    void write_final_slice() const;
    void read_final_slice();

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
    void prepare_pml_arrays();
    void prepare_pml_coefs();
    void prepare_att_arrays();
    void prepare_boundary_conditions();

    // prepare files for dumping/fetching forward wavefield
    void prepare_checkpoint_files();

    // transfer abs_inner data to global data
    void trans_abs_inner_field(int it,const bool backward = false);

    // add source
    void add_source_terms(Real t);

    // taper
    void apply_taper();

     // strain computation
    void compute_strain();
    template<bool PML>
    void compute_strain_impl(int startid,int count,int offset, int offset_pml);

    // wrap functions for compute_forces
    void compute_assemble_noatt(bool send_stage);
    void compute_assemble_att(bool send_stage);

    // template functions for compute_forces for newmark time scheme
    template<bool PML,bool ANISO,bool RK>
    void compute_forces_impl(int startid,int count,int offset, int offset_pml);
    
    template<bool ANISO,bool RK>
    void compute_forces_att_impl(
        int startid,int count,int offset);

    // newmark
    void compute_forces_att_impl(int ispec);
    void compute_forces_impl(int ispec);

    // host-device transfer for gpu solver
    void sync_host();

};

} // namespace WaveSem3D

#endif
