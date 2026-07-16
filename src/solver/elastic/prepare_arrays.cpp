#include "solver/elastic/ElasticSolver.hpp"
#include "solver/utils/memory_variables.hpp"
#include "share/quadrature/libgll.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"

#include <fmt/format.h>

namespace WaveSem3D {

void NewmarkSolid::init_pml(int nspec_abs)
{
    constexpr int NDIM = constants::NDIM;
    constexpr int NGLLEM = constants::NGLLEM;
    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    pml_grad_prev = dm_.add<Real>("NewmarkSolid/pml_grad_prev", nspec_abs, NDIM, NDIM, N);
    pml_time_coef = dm_.add<Real>("NewmarkSolid/pml_time_coef", nspec_abs, 3, NDIM, N);
    pml_M_rhs = dm_.add<Real>("NewmarkSolid/pml_M_rhs", nspec_abs, NDIM, NDIM, N);
    pml_M_rhs_prev = dm_.add<Real>("NewmarkSolid/pml_M_rhs_prev", nspec_abs, NDIM, NDIM, N);

    // set zero
    detail::memset(pml_grad_prev,0);
    detail::memset(pml_time_coef,0);
    detail::memset(pml_M_rhs,0);
    detail::memset(pml_M_rhs_prev,0);
}

void NewmarkSolid::init_att(int nspec)
{
    int N = constants::NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    mem_coef = dm_.add<Real>("NewmarkSolid/mem_coef", nspec, 3);
    strain_prev = dm_.add<Real>("NewmarkSolid/strain_prev", nspec, 6, N);

    // set zero
    detail::memset(mem_coef,0);
    detail::memset(strain_prev,0);
}

void RKSolid::init_pml(int nspec_abs)
{   
    using namespace constants;
    // get pointer for pml
    size_t n0 = n - n_att - n_pml;
    Real *dy_ptr = dy.data_handle() + n0;
    Real *yrk_ptr = y_rk.data_handle() + n0;

    // get dimen2 
    size_t dim2 = NDIM;
#ifdef USE_CURVSYS
    dim2 = NDIM * NDIM;
#endif

    int N = constants::NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    // views for dM/dN
    pml_mem_dN = View(dy_ptr, nspec_abs, NDIM, dim2, N);
    pml_mem_dM = View(dy_ptr + pml_mem_dN.size(), nspec_abs, NDIM, NDIM, N);
    pml_mem_N_rk = View(yrk_ptr, nspec_abs, NDIM, dim2, N);
    pml_mem_M_rk = View(yrk_ptr + pml_mem_N_rk.size(), nspec_abs, NDIM, NDIM, N);
}

/**
 * @brief compute global mass matrix
 * 
 */
void ElasticSolver:: 
compute_mass_matrix()
{
    using constants::NGLLEM;
    using libgll :: wgll_elem;
    std::vector<Real> temp(mesh_->ndof, (Real)0.0);
    const int NDIM = constants::NDIM;

    for(int ielem = 0; ielem < mesh_->nelmnts; ielem ++) {
        int ispec = ielem - elem_offset_;
        if(ispec < 0 || ispec >= nspec) continue;
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
            int i = mesh_->conn(ielem,igll3);
            Real mass_loc = mesh_->jacodet(ielem,igll3) * wgll_elem[igll3];
            mass_loc *= mat_solid_->xrho(ispec,igll3);
            temp[i] += mass_loc;
        }
    }
    
    // sync data from process
    mesh_->synchronize(temp.data(),1);

    // get inverse
    for(int i = 0; i < mesh_->ndof; i ++) {
        if(temp[i] > (Real)0.0) {
            temp[i] = (Real)1.0 / temp[i];
        }
        else {
            temp[i] = (Real)0.0;
        }
    }

    // elastic mass matrix
    rmassinv = dm_.add<Real>("ElasticSolver/rmassinv", ndof, NDIM);
    std::vector<Real> h_rmassinv_vec(ndof*NDIM, (Real)0.0);
    View<Real,2> h_rmassinv(h_rmassinv_vec.data(), ndof, NDIM);
    for(int i = 0; i < mesh_->ndof; i ++) {
        int inode = h_dof_lookup(i);
        if(inode < 0) continue;
        for(int idim = 0; idim < NDIM; idim ++) {
            h_rmassinv(inode,idim) = temp[inode];
        }
    }
    detail::deep_copy(rmassinv, h_rmassinv);
}

/**
 * @brief prepare arrays for (visco)elastic simulation
 * @param mesh Mesh class
 */
void ElasticSolver ::
prepare_arrays()
{
    using namespace constants;
    const int NST_COMP = (NDIM + 1) * NDIM / 2;
    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }


    // prepare communication arrays
    this -> prepare_comm_arrays();

    // set unique_ptr for newmark/rk data
    if(param.TIME_SCHEME == 1) {
        nk_ptr = std::make_unique<NewmarkSolid>(ndof*NDIM);

        // map displ/veloc/accel to newmark variables for easier update
        displ = View(nk_ptr->u.data_handle(),ndof, NDIM);
        veloc = View(nk_ptr->v.data_handle(),ndof, NDIM);
        accel = View(nk_ptr->a.data_handle(),ndof, NDIM);
    }
    else {
        size_t n = ndof * NDIM * 2; // displ and veloc 
        size_t n_att = nspec*MaterialBase::NSLS*6*N * (mat_solid_->ATTENUATION ? 1 : 0); // attenuation memory variables
        size_t n_pml = nspec_abs*NDIM*NDIM*N * 2; // PML memory variables
#ifdef USE_CURVSYS
        n_pml = nspec_abs*NDIM*NDIM*(1+NDIM)*N; // PML memory variables in curvilinear coordinates
#endif
        rk_ptr = std::make_unique<RKSolid>(n + n_att + n_pml);
        rk_ptr -> n_pml = n_pml;
        rk_ptr -> n_att = n_att;

        // get rk coefs
        rk_ptr -> get_coefs();

        // map displ/veloc to rk variables for easier update
        Real *y = rk_ptr->y.data_handle();
        displ = View(y,ndof, NDIM);
        veloc = View(y + ndof*NDIM, ndof, NDIM);
        accel = View(y + ndof*NDIM*2, ndof, NDIM); // not in rk variables, but used for intermediate storage

        // set rk views
        rk_ptr->displ_rk = View(rk_ptr->dy.data_handle(), ndof, NDIM);
        rk_ptr->veloc_rk = View(rk_ptr->dy.data_handle() + ndof*NDIM, ndof, NDIM);
    }

    // allocate displ/accel veloc
    if(gpu::GPU_MODE) {
        h_accel_ = dm_host_.add<Real>("ElasticSolver/h_accel", ndof, NDIM);
        h_veloc_ = dm_host_.add<Real>("ElasticSolver/h_veloc", ndof, NDIM);
        h_displ_ = dm_host_.add<Real>("ElasticSolver/h_displ", ndof, NDIM);
    }
    else{
        h_accel_ = View(accel.data_handle(), ndof, NDIM);
        h_veloc_ = View(veloc.data_handle(), ndof, NDIM);
        h_displ_ = View(displ.data_handle(), ndof, NDIM);
    }
    detail::deep_copy(h_accel_, accel);
    detail::deep_copy(h_veloc_, veloc);
    detail::deep_copy(h_displ_, displ);

    // strain
    strain = dm_.add<Real>("ElasticSolver/strain", nspec, NST_COMP, N);
    detail::memset(strain,0);
    if(gpu::GPU_MODE) {
        h_strain_ = dm_host_.add<Real>("ElasticSolver/h_strain", nspec, NST_COMP, NGLLEM);
    }
    else {
        h_strain_ = View(strain.data_handle(), nspec, NST_COMP, N);
    }
    detail::deep_copy2D(h_strain_, strain);

    // memory variables 
    if(mat_solid_->ATTENUATION) {
        this -> prepare_att_arrays();
    }

    // memory variables in PML
    bool ENABLE_PML = mesh_->ENABLE_PML;
    if(ENABLE_PML) {
        this -> prepare_pml_arrays();
    }

    // set taper to mass matrix if required
    bool ENABLE_SPONGE = mesh_->ENABLE_SPONGE;
    if(ENABLE_SPONGE) {
        std::vector<Real> h_mask_vec(ndof*NDIM, (Real)1.0);
        View<Real,2> h_mask(h_mask_vec.data(), ndof, NDIM);
        std::fill(h_mask_vec.begin(), h_mask_vec.end(), (Real)1.0);
        for(int ispec_abs = 0; ispec_abs < nspec_abs; ispec_abs ++) {
            int ispec = 0;
            if(ispec_abs < cnt_pml_mpi_) {
                ispec = ispec_abs + cnt_reg_mpi_;
            }
            else {
                ispec = ispec_abs + cnt_reg_mpi_ + cnt_reg_inner_;
            }
            int ielem = ispec + elem_offset_;
            int ielem_pml = mesh_->g2abs_map[ielem];
            for(int igll3 = 0; igll3 < N; igll3 ++) {
                int inode = h_conn(ispec,igll3);
                for(int i = 0; i < NDIM; i ++) {
                    h_mask(inode,i) = mat_db_->sponge_taper(ielem_pml,igll3);
                }
            }
        }
        mask_taper = dm_.add<Real>("ElasticSolver/mask_taper", ndof, NDIM);
        detail::deep_copy(mask_taper, h_mask);
    }

    // prepare boundary condition arrays
    this -> prepare_boundary_conditions();

    // prepare seismogram arrays
    this -> prepare_seismograms();

    // compute mass matrix if required
    this-> compute_mass_matrix();
}

static void set_Bmatrix(
    int offset,int cnt_pml_mpi,
    int cnt_reg_mpi,int cnt_reg_inner,
    View<const Real,2> jacodet,
    View<const Real,4> jacomat,
    View<Real,4> pml_BT
)
{
    using namespace constants;
    auto wgll3d = libgll::wgll_elem;
    int nspec_abs = pml_BT.extent(0);

    // allocate host arrays for pml_BT
    std::vector<Real> h_pml_BT_vec(nspec_abs * NDIM * NDIM * NGLLEM , (Real)0.0);
    View<Real,4> h_pml_BT(h_pml_BT_vec.data(), nspec_abs, NDIM, NDIM, NGLLEM);

    for(int ispec_abs = 0; ispec_abs < nspec_abs; ispec_abs ++) {
        int ispec;
        if(ispec_abs < cnt_pml_mpi) {
            ispec = ispec_abs + cnt_reg_mpi;
        }
        else {
            ispec = ispec_abs + cnt_reg_mpi + cnt_reg_inner;
        }
        int iel = ispec + offset;
        for(int r = 0; r < NDIM; r ++) {
            for(int b = 0; b < NDIM; b ++) {
                for(int q = 0; q < NGLLEM; q ++) {
                    h_pml_BT(ispec_abs,r,b,q) = wgll3d[q] * jacodet(iel, q) * jacomat(iel, b, r, q);
                }
            }
        }
    }

    detail::deep_copy2D(pml_BT,h_pml_BT);
}

/**
 * @brief prepare arrays for PML, including transformation matrix and memory variables
 */
void ElasticSolver ::
prepare_pml_arrays()
{
    using namespace constants;
    // int myrank = mpi::rank();

    if(param.SIMU_TYPE == 'B') return; // no need to prepare PML arrays for backward simulation

    // time scheme
    const bool is_rk = param.TIME_SCHEME != 1;

    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    //allocate space for Rtrans/Rsum in PML
    std::vector<Real> h_Rtrans_vec, h_Rsum_vec;
    View<Real,3> h_Rtrans, h_Rsum;
#ifdef USE_CURVSYS
    h_Rtrans_vec.resize(nspec_abs * NDIM * NDIM * NDIM * N, (Real)0.0);
    h_Rsum_vec.resize(nspec_abs * NDIM * NDIM * N, (Real)0.0);
    h_Rtrans = View(h_Rtrans_vec.data(), nspec_abs, NDIM*NDIM*NDIM, N);
    h_Rsum = View(h_Rsum_vec.data(), nspec_abs, NDIM*NDIM, N);
    Rtrans = dm_.add<Real>("ElasticSolver/Rtrans", nspec_abs, NDIM*NDIM*NDIM, N);
    Rsum = dm_.add<Real>("ElasticSolver/Rsum", nspec_abs, NDIM*NDIM, N);
#else
    h_Rtrans_vec.resize(nspec_abs * NDIM * NGLLEM, (Real)0.0);
    h_Rsum_vec.resize(nspec_abs * NDIM * NGLLEM, (Real)0.0);
    h_Rtrans = View(h_Rtrans_vec.data(), nspec_abs, NDIM, NGLLEM);
    h_Rsum = View(h_Rsum_vec.data(), nspec_abs, NDIM, NGLLEM);
    Rtrans = dm_.add<Real>("ElasticSolver/Rtrans", nspec_abs, NDIM, N);
    Rsum = dm_.add<Real>("ElasticSolver/Rsum", nspec_abs, NDIM, N);
#endif
    pml_grad = dm_.add<Real>("ElasticSolver/pml_grad", nspec_abs, NDIM, NDIM, N);
    pml_BT = dm_.add<Real>("ElasticSolver/pml_BT", nspec_abs, NDIM, NDIM, N);
    detail::memset(Rtrans, 0);
    detail::memset(Rsum, 0);
    detail::memset(pml_grad, (Real)0.0);

    set_Bmatrix(elem_offset_,cnt_pml_mpi_,cnt_reg_mpi_,cnt_reg_inner_,
              mesh_->jacodet, mesh_->jacomat,pml_BT);

    // allocate space for rk/newmark variables in PML
    int dim2 = NDIM;
#ifdef USE_CURVSYS
    dim2 = NDIM * NDIM;
#endif
    if(!is_rk) {
        nk_ptr->init_pml(nspec_abs);
        pml_mem_M = dm_.add<Real>("ElasticSolver/pml_mem_M", nspec_abs, NDIM, NDIM, N);
        pml_mem_N = dm_.add<Real>("ElasticSolver/pml_mem_N", nspec_abs, NDIM, dim2, N);
        detail::memset(pml_mem_N, 0);
        detail::memset(pml_mem_M, 0);
    }
    else {
        // get pointer for pml
        rk_ptr -> init_pml(nspec_abs);

        rk_ptr->pml_time_coef = dm_.add<Real>("ElasticSolver/pml_time_coef", nspec_abs, 1, NDIM, N);
        detail::memset(rk_ptr->pml_time_coef, 0);
    }

    // temporary arrays
    std::vector<Real> pml_bak_vec, pml_spatial_vec;
    pml_spatial_vec.resize(nspec_abs * NDIM * 2 * NGLLEM, (Real)0.0);
    View<Real,4> pml_spatial(pml_spatial_vec.data(), nspec_abs, NDIM, 2, NGLLEM);
    View<Real,4> pml_bak;
    if(!is_rk) {
        pml_bak_vec.resize(nspec_abs * 3 * NDIM * NGLLEM, (Real)0.0);
        
        pml_bak = View(pml_bak_vec.data(), nspec_abs, 3, NDIM, NGLLEM);
    }
    else {
        pml_bak = View(pml_bak_vec.data(), nspec_abs, 1, NDIM, NGLLEM);
    }
    for(int ispec_abs = 0; ispec_abs < nspec_abs; ispec_abs ++) {
        int ispec = 0;
        // elements are [reg_mpi, pml_mpi, reg_inner, pml_inner]
        if(ispec_abs < cnt_pml_mpi_) {
            ispec = ispec_abs + cnt_reg_mpi_;
        }
        else {
            ispec = ispec_abs + cnt_reg_mpi_ + cnt_reg_inner_;
        }
        int iel = ispec + elem_offset_;

        if(!mesh_->is_abs[iel]) continue;
        int iel_abs = mesh_->g2abs_map[iel];

        if(!is_rk) {
            get_pml_conv_coefs(
                iel_abs,*mat_db_,param.dt,
                &pml_bak(ispec_abs,0,0,0)
            );
        }
        else {
            for(int idim = 0; idim < NDIM; idim ++) {
                for(int igll = 0; igll < NGLLEM; igll ++) {
                    pml_bak(ispec_abs,0,idim,igll) = mat_db_->pml_beta(iel_abs,idim,igll);;
                }
            }
        }

#ifndef USE_CURVSYS
        compute_pml_spatial_coefs(
            iel_abs,*mat_db_,
            &pml_spatial(ispec_abs,0,0,0)
        );
            for(int idim = 0; idim < NDIM; idim ++) {
            for(int igll = 0; igll < NGLLEM; igll ++) {
                h_Rsum(ispec_abs,idim,igll) = pml_spatial(ispec_abs,idim,0,igll);
                h_Rtrans(ispec_abs,idim,igll) = pml_spatial(ispec_abs,idim,1,igll);
            }}
#else
        // pml spatial coefs
        for(int igll = 0; igll < NGLLEM; igll ++) {
            for(int i = 0; i < NDIM; i ++) {
            for(int j = 0; j < NDIM; j ++) {
                h_Rsum(ispec_abs,i*NDIM+j,igll) = mat_db_->Rsum(iel_abs,i,j,igll);
                for(int k = 0; k < NDIM; k ++) {
                    h_Rtrans(ispec_abs,(k*NDIM+i)*NDIM+j,igll) = mat_db_->Rtrans(iel_abs,k,i*NDIM+j,igll);
                }
            }}
        }
#endif
    }

    // copy to device
    detail::deep_copy2D(Rtrans, h_Rtrans);
    detail::deep_copy2D(Rsum, h_Rsum);
    if(!is_rk) {
        detail::deep_copy2D(nk_ptr->pml_time_coef, pml_bak);
    }
    else {
        detail::deep_copy2D(rk_ptr->pml_time_coef, pml_bak);
    }
}


void ElasticSolver::
prepare_att_arrays()
{
    using namespace constants;
    constexpr int NSLS = MaterialBase::NSLS;
    const int NST_COMP = (NDIM + 1) * NDIM / 2;
    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    att_mem_eps = dm_.add<Real>("ElasticSolver/att_mem_eps", nspec, NSLS, NST_COMP, N);
    detail::memset(att_mem_eps, 0);
#ifdef WSEM_HAS_DONE
    if(param.TIME_SCHEME == 1) {
        if(mat_solid_->ATTENUATION) {
            // resize attenuation memory variables
            alloc_mat3D(nspec,6,N,nk_data.strain_prev);
        }
        compute_visco_conv_coefs(
            mat_solid_->NSLS,mat_db_->w_sls.data(),
            param.dt,nk_data.mem_coef.data()
        );
    }
    else {
        
        
    }
#endif
}

/**
 * @brief prepare communication arrays
 */
void ElasticSolver :: 
prepare_comm_arrays() 
{
    const int NDIM = constants::NDIM;

    halo_ptr = std::make_unique<PhysicsHalo>();

    halo_ptr->build(
        NDIM,mesh_->num_nbrs,
        h_dof_lookup.data_handle(),
        mesh_->nbr_ranks.data(),
        mesh_->nbr_ptr.data(),
        mesh_->nbr_indices.data()
    );
}

void ElasticSolver ::
prepare_seismograms()
{
    using namespace constants;
    int nt_seis = param.NT_SEISMO;

    // macros to reduce code repetition
    #define ALLOCATE_SEISMO(flag, var, dim3) \
        if(flag) { \
            var = dm_.add<Real>("ElasticSolver/" #var, nt_seis, nrecvs, dim3); \
            detail::memset(var, 0); \
            if(gpu::GPU_MODE) { \
                h_##var##_ = dm_host_.add<Real>("ElasticSolver/h_" #var, nt_seis, nrecvs, dim3); \
            } \
            else { \
                h_##var##_ = View(var.data_handle(), nt_seis, nrecvs, dim3); \
            } \
            detail::deep_copy(h_##var##_, var); \
        }
    
    // allocate seismogram arrays
    ALLOCATE_SEISMO(param.SAVE_SEISMO_DISPL, seismo_d, NDIM);
    ALLOCATE_SEISMO(param.SAVE_SEISMO_ACCEL, seismo_a, NDIM);
    ALLOCATE_SEISMO(param.SAVE_SEISMO_VELOC, seismo_v, NDIM);
    ALLOCATE_SEISMO(param.SAVE_SEISMO_STRAIN, seismo_st, 6);

    // ADJOINT source time function
    if(param.SIMU_TYPE == 'A') {
        stf_adj = dm_.add<Real>("ElasticSolver/stf_adj", nrecvs, NDIM, nt_seis);
        detail::memset(stf_adj, 0);
    }

    #undef ALLOCATE_SEISMO

}


void ElasticSolver:: 
prepare_pml_coefs()
{
#ifdef WSEM_HAS_DONE
    using namespace constants;

    // time scheme
    const bool is_rk = param.TIME_SCHEME != 1;

    // temporary arrays
    rmat3 pml_bak(3,NDIM,N);
    rmat3 pml_spatial(NDIM,2,N);

    for(int ispec_abs = 0; ispec_abs < nspec_abs; ispec_abs ++) {
        int ispec = abs2el_map[ispec_abs];
        int iel = ispec + elem_offset_;
        int iel_abs = mesh_->g2abs_map[iel];

        // compute time coefficients
        if(!is_rk) {
            get_pml_conv_coefs(
                iel_abs,*mat_db_,param.dt,
                pml_bak.data()
            );

            // fill buffers
            memcpy(
                &nk_data.pml_time_coef(ispec_abs,0,0,0),
                pml_bak.data(),
                sizeof(Real)*pml_bak.size()
            );
        }
        else {
            auto pml_time_coef = rk_data.pml_time_coef;
            for(int igll = 0; igll < N; igll ++) {
                pml_time_coef(ispec_abs,0,0,igll) = mat_db_->pml_beta_x(iel_abs,igll);
                pml_time_coef(ispec_abs,0,1,igll) = mat_db_->pml_beta_y(iel_abs,igll);
                pml_time_coef(ispec_abs,0,2,igll) = mat_db_->pml_beta_z(iel_abs,igll);
            }
        }

        // fill pml_spatial
#ifndef USE_CURVSYS
        compute_pml_spatial_coefs(
            iel_abs,*mat_db_,
            pml_spatial.data()
        );
#endif

#ifndef USE_CURVSYS
            for(int idim = 0; idim < NDIM; idim ++) {
            for(int igll = 0; igll < N; igll ++) {
                pml_Rsum(ispec_abs,idim,igll) = pml_spatial(idim,0,igll);
                pml_Rtrans(ispec_abs,idim,igll) = pml_spatial(idim,1,igll);
            }}
#else
        // pml spatial coefs
        for(int igll = 0; igll < N; igll ++) {
            for(int i = 0; i < NDIM; i ++) {
            for(int j = 0; j < NDIM; j ++) {
                pml_Rsum(ispec_abs,i*NDIM+j,igll) = mat_db_->Rsum(iel_abs,i,j,igll);
                for(int k = 0; k < NDIM; k ++) {
                    pml_Rtrans(ispec_abs,(k*NDIM+i)*NDIM+j,igll) = mat_db_->Rtrans(iel_abs,k,i*NDIM+j,igll);
                }
            }}
        }
#endif
    }

#endif
}

void ElasticSolver::
prepare_boundary_conditions()
{
    // set unique_ptr for boundary conditions
    bc_ptr = std::make_unique<BCManager>();

    int myrank = mpi::rank();
    if(myrank == 0) {
        fmt::print("\nInitializing boundary conditions for elastic domain:\n");
        fmt::print("-------------------------------------------\n");
    }

    bc_ptr->initialize(
        *mesh_,static_cast<int>(PhysicsType::SOLID),
        param.SIMU_TYPE,param.SAVE_FWD,3
    );
    bc_ptr->prepare_arrays(h_conn);
}


} // namespace WaveSem3D