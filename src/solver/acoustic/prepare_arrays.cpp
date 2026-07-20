#include "solver/acoustic/AcousticSolver.hpp"

#include "constants.hpp"
#include "share/quadrature/libgll.hpp"
#include "solver/utils/memory_variables.hpp"
#include "mesh/MaterialType.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"

#include <fmt/format.h>

#include <array>
#include <stdexcept>
#include <vector>

namespace WaveSem3D {

void NewmarkFluid::init_pml(int nspec_abs)
{
    using constants::NDIM;
    using constants::NGLLEM;
    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    pml_grad_prev = pool_.addDevice<Real>("NewmarkFluid/pml_grad_prev", nspec_abs, NDIM, N);
    pml_M_rhs = pool_.addDevice<Real>("NewmarkFluid/pml_M_rhs", nspec_abs, NDIM, N);
    pml_M_rhs_prev = pool_.addDevice<Real>("NewmarkFluid/pml_M_rhs_prev", nspec_abs, NDIM, N);
    pml_time_coef = pool_.addDevice<Real>("NewmarkFluid/pml_time_coef", nspec_abs, 3, NDIM, N);

    detail::fill(pml_grad_prev, 0);
    detail::fill(pml_M_rhs, 0);
    detail::fill(pml_M_rhs_prev, 0);
    detail::fill(pml_time_coef, 0);
}

void NewmarkFluid::init_att(int nspec)
{
    constexpr int NSLS = MaterialBase::NSLS;
    int N = constants::NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    mem_coef = pool_.addDevice<Real>("NewmarkFluid/mem_coef", NSLS, 3);
    att_div_prev = pool_.addDevice<Real>("NewmarkFluid/att_div_prev", nspec, N);

    detail::fill(mem_coef, 0);
    detail::fill(att_div_prev, 0);
}

void RKFluid::init_pml(int nspec_abs)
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
    detail::fill(pml_time_coef, 0);
}

/**
 * @brief compute global mass matrix
 */
void AcousticSolver::compute_mass_matrix()
{
    if(mesh_ == nullptr || mat_fluid_ == nullptr) {
        throw std::runtime_error("AcousticSolver::compute_mass_matrix requires build() first");
    }

    using constants::NGLLEM;
    using libgll::wgll_elem;

    std::vector<Real> temp(mesh_->ndof, (Real)0.0);

    for(int ielem = 0; ielem < mesh_->nelmnts; ielem++) {
        const int ispec = ielem - elem_offset_;
        if(ispec < 0 || ispec >= nspec) {
            continue;
        }

        for(int igll3 = 0; igll3 < NGLLEM; igll3++) {
            const int inode = mesh_->conn(ielem, igll3);
            double mass_loc = mesh_->jacodet(ielem, igll3) * wgll_elem[igll3];
            mass_loc /= mat_fluid_->xkappa(ispec, igll3);
            temp[inode] += mass_loc;
        }
    }

    // sync data across processes
    mesh_->synchronize(temp.data(), 1);

    // invert
    for(int inode = 0; inode < mesh_->ndof; inode++) {
        if(temp[inode] > (Real)0.0) {
            temp[inode] = (Real)1.0 / temp[inode];
        } else {
            temp[inode] = (Real)0.0;
        }
    }

    rmassinv = pool_.addDevice<Real>("AcousticSolver/rmassinv", ndof);
    std::vector<Real> h_rmassinv_vec(ndof, (Real)0.0);
    View<Real,1> h_rmassinv(h_rmassinv_vec.data(), ndof);
    for(int inode = 0; inode < mesh_->ndof; inode++) {
        const int iloc = h_dof_lookup(inode);
        if(iloc < 0) {
            continue;
        }
        h_rmassinv(iloc) = temp[inode];
    }

    detail::deep_copy(rmassinv, h_rmassinv);
}

/**
 * @brief prepare arrays for acoustic simulation
 */
void AcousticSolver::prepare_arrays()
{
    using namespace constants;

    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    if(param.TIME_SCHEME == 1) {
        // set unique_ptr for newmark data and map chi/dchi/ddchi onto its vectors
        nk_ptr = std::make_unique<NewmarkFluid>(ndof);
        chi = View(nk_ptr->u.data_handle(), ndof);
        dchi = View(nk_ptr->v.data_handle(), ndof);
        ddchi = View(nk_ptr->a.data_handle(), ndof);
    }
    else {
        size_t n = ndof * 2; // chi/dchi
        size_t n_att = nspec*MaterialBase::NSLS*3*N * (mat_fluid_->ATTENUATION ? 1 : 0); // attenuation memory variables
        size_t n_pml = nspec_abs*NDIM*NDIM*N * 2; // PML memory variables
#ifdef USE_CURVSYS
        n_pml = nspec_abs*NDIM*NDIM*(1+NDIM)*N; // PML memory variables in curvilinear coordinates
#endif
        rk_ptr = std::make_unique<RKFluid>(n + n_att + n_pml);
        rk_ptr->n_pml = n_pml;
        rk_ptr->n_att = n_att;

        // get  rk coefs
        rk_ptr->get_coefs();

        // mapping chi/dchi onto rk_ptr
        Real *y = rk_ptr->y.data_handle();
        chi = View(y, ndof);
        dchi = View(y + ndof, ndof);
        ddchi = View(rk_ptr->dy.data_handle(), ndof);

        // set rk_views
        Real *dy = rk_ptr->dy.data_handle();
        rk_ptr->chi_rk = View(dy, ndof);
        rk_ptr->dchi_rk = View(dy + ndof, ndof);
    }

    // host mirrors for chi/dchi/ddchi
    if(gpu::GPU_MODE) {
        h_chi = pool_.addHost<Real>("AcousticSolver/h_chi", ndof);
        h_dchi = pool_.addHost<Real>("AcousticSolver/h_dchi", ndof);
        h_ddchi = pool_.addHost<Real>("AcousticSolver/h_ddchi", ndof);
    }
    else {
        h_chi = View(chi.data_handle(), ndof);
        h_dchi = View(dchi.data_handle(), ndof);
        h_ddchi = View(ddchi.data_handle(), ndof);
    }
    detail::deep_copy(h_chi, chi);
    detail::deep_copy(h_dchi, dchi);
    detail::deep_copy(h_ddchi, ddchi);

    // element-wise displacement (gradient of potential)
    displ = pool_.addDevice<Real>("AcousticSolver/displ", nspec, NDIM, N);
    detail::fill(displ, 0);
    if(gpu::GPU_MODE) {
        h_displ = pool_.addHost<Real>("AcousticSolver/h_displ", nspec, NDIM, NGLLEM);
    }
    else {
        h_displ = View(displ.data_handle(), nspec, NDIM, N);
    }
    detail::deep_copy2D(h_displ, displ);

    this->prepare_comm_arrays();
    this->prepare_seismograms();
    this->compute_mass_matrix();

    // prepare boundary condition arrays
    this->prepare_boundary_conditions();

    // attenuation memory variables
    if(mat_fluid_->ATTENUATION) {
        constexpr int NSLS = MaterialBase::NSLS;
        nk_ptr->init_att(nspec);
        att_mem_eps = pool_.addDevice<Real>("AcousticSolver/att_mem_eps", nspec, NSLS, 1, N);
        detail::fill(att_mem_eps, 0);

        if(mat_db_ != nullptr && mat_db_->HAS_ATT) {
            std::vector<Real> h_mem_coef_vec(NSLS * 3, (Real)0.0);
            compute_visco_conv_coefs(NSLS, mat_db_->w_sls.data(), param.dt, h_mem_coef_vec.data());
            detail::deep_copy(nk_ptr->mem_coef, View(h_mem_coef_vec.data(), NSLS, 3));
        }
    }

    // memory variables for PML
    if(mesh_->ENABLE_PML) {
        this ->prepare_pml_coefs();
    }
}

void AcousticSolver::prepare_boundary_conditions()
{
    // set unique_ptr for boundary conditions
    bc_ptr = std::make_unique<BCManager>();

    int myrank = mpi::rank();
    if(myrank == 0) {
        fmt::print("\nInitializing boundary conditions for acoustic domain:\n");
        fmt::print("-------------------------------------------\n");
    }

    bc_ptr->initialize(
        *mesh_, static_cast<int>(MaterialType::FLUID),
        param.SIMU_TYPE, param.SAVE_FWD, 1
    );
    bc_ptr->prepare_arrays(h_conn);
}

void AcousticSolver::prepare_comm_arrays()
{
    if(mesh_ == nullptr) {
        throw std::runtime_error("AcousticSolver::prepare_comm_arrays requires build() first");
    }

    halo_ptr = std::make_unique<PhysicsHalo>();
    halo_ptr->build(
        1,
        mesh_->num_nbrs,
        h_dof_lookup.data_handle(),
        mesh_->nbr_ranks.data(),
        mesh_->nbr_ptr.data(),
        mesh_->nbr_indices.data()
    );
}

void AcousticSolver::prepare_seismograms()
{
    using namespace constants;
    const int nt_seis = param.NT_SEISMO;
    if(nt_seis <= 0) {
        return;
    }

    if(param.SAVE_SEISMO_PRESSURE) {
        seismo_p = pool_.addDevice<Real>("AcousticSolver/seismo_p", nt_seis, nrecvs);
        detail::fill(seismo_p, 0);
        if(gpu::GPU_MODE) {
            h_seismo_p = pool_.addHost<Real>("AcousticSolver/h_seismo_p", nt_seis, nrecvs);
        }
        else {
            h_seismo_p = View(seismo_p.data_handle(), nt_seis, nrecvs);
        }
        detail::deep_copy(h_seismo_p, seismo_p);
    }

    if(param.SAVE_SEISMO_DISPL) {
        seismo_d = pool_.addDevice<Real>("AcousticSolver/seismo_d", nt_seis, nrecvs, NDIM);
        detail::fill(seismo_d, 0);
        if(gpu::GPU_MODE) {
            h_seismo_d = pool_.addHost<Real>("AcousticSolver/h_seismo_d", nt_seis, nrecvs, NDIM);
        }
        else {
            h_seismo_d = View(seismo_d.data_handle(), nt_seis, nrecvs, NDIM);
        }
        detail::deep_copy(h_seismo_d, seismo_d);
    }

    if(param.SIMU_TYPE == 'A') {
        stf_adj = pool_.addDevice<Real>("AcousticSolver/stf_adj", nrecvs, NDIM, param.nt);
        detail::fill(stf_adj, 0);
    }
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

void AcousticSolver::prepare_pml_coefs()
{
    if(param.SIMU_TYPE == 'B') return;

    using constants::NDIM;
    using constants::NGLLEM;
    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    // allocate PML arrays
    std::vector<Real> h_Rtrans_vec, h_Rsum_vec;
    View<Real,3> h_Rtrans, h_Rsum;
    int dim1 = mat_db_->Rsum.extent(1);
    int dim2 = mat_db_->Rtrans.extent(1);
    h_Rtrans_vec.resize(nspec_abs * dim2 * N, (Real)0.0);
    h_Rsum_vec.resize(nspec_abs * dim1 * N, (Real)0.0);
    h_Rtrans = View(h_Rtrans_vec.data(), nspec_abs, dim2, N);
    h_Rsum = View(h_Rsum_vec.data(), nspec_abs, dim1, N);
    Rtrans = pool_.addDevice<Real>("ElasticSolver/Rtrans", nspec_abs, dim2, N);
    Rsum = pool_.addDevice<Real>("ElasticSolver/Rsum", nspec_abs, dim1, N);
    pml_grad = pool_.addDevice<Real>("ElasticSolver/pml_grad", nspec_abs, NDIM, N);
    pml_BT = pool_.addDevice<Real>("ElasticSolver/pml_BT", nspec_abs, NDIM, NDIM, N);
    detail::fill(Rtrans, 0);
    detail::fill(Rsum, 0);
    detail::fill(pml_grad, (Real)0.0);

    // set B.T matrix for PML
    set_Bmatrix(elem_offset_,cnt_pml_mpi_,cnt_reg_mpi_,cnt_reg_inner_,
              mesh_->jacodet, mesh_->jacomat,pml_BT);
    
    // allocate space for rk/newmark variables in PML
    if(param.TIME_SCHEME == 1) {
        nk_ptr->init_pml(nspec_abs);
        pml_mem_M = pool_.addDevice<Real>("AcousticSolver/pml_mem_M", nspec_abs, NDIM, N);
        pml_mem_N = pool_.addDevice<Real>("AcousticSolver/pml_mem_N", nspec_abs, dim1, N);
        detail::fill(pml_mem_M, 0);
        detail::fill(pml_mem_N, 0);
    }
    else {
        rk_ptr->init_pml(nspec_abs);

        rk_ptr->pml_time_coef = pool_.addDevice<Real>("ElasticSolver/pml_time_coef", nspec_abs, 1, NDIM, N);
        detail::fill(rk_ptr->pml_time_coef, 0);
    }

    // temporary host arrays
    std::vector<Real> pml_bak_vec, pml_spatial_vec;
    pml_spatial_vec.resize(nspec_abs * NDIM * 2 * NGLLEM, (Real)0.0);
    View<Real,4> pml_spatial(pml_spatial_vec.data(), nspec_abs, NDIM, 2, NGLLEM);
    View<Real,4> pml_bak;
    if(param.TIME_SCHEME == 1) {
        pml_bak_vec.resize(nspec_abs * 3 * NDIM * NGLLEM, (Real)0.0);
        pml_bak = View(pml_bak_vec.data(), nspec_abs, 3, NDIM, NGLLEM);
    }
    else {
        pml_bak_vec.resize(nspec_abs * NDIM * NGLLEM, (Real)0.0);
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

        if(param.TIME_SCHEME == 1) {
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

        // copy h_Rsum and h_Rtrans from mat_db_
        std::memcpy(
            &h_Rsum(ispec_abs,0,0),
            &mat_db_->Rsum(iel_abs,0,0),
            sizeof(Real) * dim1 * N
        );
        std::memcpy(
            &h_Rtrans(ispec_abs,0,0),
            &mat_db_->Rtrans(iel_abs,0,0),
            sizeof(Real) * dim2 * N
        );
    }

    // copy to device
    detail::deep_copy2D(Rtrans, h_Rtrans);
    detail::deep_copy2D(Rsum, h_Rsum);
    if(param.TIME_SCHEME == 1) {
        detail::deep_copy2D(nk_ptr->pml_time_coef, pml_bak);
    }
    else {
        detail::deep_copy2D(rk_ptr->pml_time_coef, pml_bak);
    }
}

} // namespace WaveSem3D
