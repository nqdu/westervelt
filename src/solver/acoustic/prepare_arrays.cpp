#include "solver/acoustic/AcousticSolver.hpp"

#include "constants.hpp"
#include "share/quadrature/libgll.hpp"
#include "solver/utils/memory_variables.hpp"
#include "mesh/PhysicsType.hpp"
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

    pml_grad_prev = dm_.add<Real>("NewmarkFluid/pml_grad_prev", nspec_abs, 3, N);
    pml_M_rhs = dm_.add<Real>("NewmarkFluid/pml_M_rhs", nspec_abs, NDIM, N);
    pml_M_rhs_prev = dm_.add<Real>("NewmarkFluid/pml_M_rhs_prev", nspec_abs, NDIM, N);
    pml_time_coef = dm_.add<Real>("NewmarkFluid/pml_time_coef", nspec_abs, 3, NDIM, N);

    detail::memset(pml_grad_prev, 0);
    detail::memset(pml_M_rhs, 0);
    detail::memset(pml_M_rhs_prev, 0);
    detail::memset(pml_time_coef, 0);
}

void NewmarkFluid::init_att(int nspec)
{
    constexpr int NSLS = MaterialBase::NSLS;
    int N = constants::NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    mem_coef = dm_.add<Real>("NewmarkFluid/mem_coef", NSLS, 3);
    att_div_prev = dm_.add<Real>("NewmarkFluid/att_div_prev", nspec, N);

    detail::memset(mem_coef, 0);
    detail::memset(att_div_prev, 0);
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
            Real mass_loc = mesh_->jacodet(ielem, igll3) * wgll_elem[igll3];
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

    rmassinv = dm_.add<Real>("AcousticSolver/rmassinv", ndof);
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

    if(param.TIME_SCHEME != 1) {
        throw std::runtime_error("AcousticSolver currently supports Newmark only (TIME_SCHEME==1)");
    }
    if(mesh_ == nullptr || mat_fluid_ == nullptr) {
        throw std::runtime_error("AcousticSolver::prepare_arrays requires build() first");
    }

    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    // set unique_ptr for newmark data and map chi/dchi/ddchi onto its vectors
    nk_ptr = std::make_unique<NewmarkFluid>(ndof);
    chi = View(nk_ptr->u.data_handle(), ndof);
    dchi = View(nk_ptr->v.data_handle(), ndof);
    ddchi = View(nk_ptr->a.data_handle(), ndof);

    // host mirrors for chi/dchi/ddchi
    if(gpu::GPU_MODE) {
        h_chi_ = dm_host_.add<Real>("AcousticSolver/h_chi", ndof);
        h_dchi_ = dm_host_.add<Real>("AcousticSolver/h_dchi", ndof);
        h_ddchi_ = dm_host_.add<Real>("AcousticSolver/h_ddchi", ndof);
    }
    else {
        h_chi_ = View(chi.data_handle(), ndof);
        h_dchi_ = View(dchi.data_handle(), ndof);
        h_ddchi_ = View(ddchi.data_handle(), ndof);
    }
    detail::deep_copy(h_chi_, chi);
    detail::deep_copy(h_dchi_, dchi);
    detail::deep_copy(h_ddchi_, ddchi);

    // element-wise displacement (gradient of potential)
    displ = dm_.add<Real>("AcousticSolver/displ", nspec, NDIM, N);
    detail::memset(displ, 0);
    if(gpu::GPU_MODE) {
        h_displ_ = dm_host_.add<Real>("AcousticSolver/h_displ", nspec, NDIM, NGLLEM);
    }
    else {
        h_displ_ = View(displ.data_handle(), nspec, NDIM, N);
    }
    detail::deep_copy2D(h_displ_, displ);

    this->prepare_comm_arrays();
    this->prepare_seismograms();
    this->compute_mass_matrix();

    // prepare boundary condition arrays
    this->prepare_boundary_conditions();

    // attenuation memory variables
    if(mat_fluid_->ATTENUATION) {
        constexpr int NSLS = MaterialBase::NSLS;
        nk_ptr->init_att(nspec);
        att_mem_eps = dm_.add<Real>("AcousticSolver/att_mem_eps", nspec, NSLS, 1, N);
        detail::memset(att_mem_eps, 0);

        if(mat_db_ != nullptr && mat_db_->HAS_ATT) {
            std::vector<Real> h_mem_coef_vec(NSLS * 3, (Real)0.0);
            compute_visco_conv_coefs(NSLS, mat_db_->w_sls.data(), param.dt, h_mem_coef_vec.data());
            detail::deep_copy(nk_ptr->mem_coef, View(h_mem_coef_vec.data(), NSLS, 3));
        }
    }

    // PML memory variables (acoustic PML force is not yet ported; the arrays are
    // still prepared so a future PML kernel can be wired in without touching setup)
    const bool backward_mode = (param.SIMU_TYPE == 'B');
    if(mesh_->ENABLE_PML && !backward_mode) {
#ifndef USE_CURVSYS
        Rsum = dm_.add<Real>("AcousticSolver/Rsum", nspec_abs, NDIM, N);
        Rtrans = dm_.add<Real>("AcousticSolver/Rtrans", nspec_abs, NDIM, N);
#else
        Rsum = dm_.add<Real>("AcousticSolver/Rsum", nspec_abs, NDIM * NDIM, N);
        Rtrans = dm_.add<Real>("AcousticSolver/Rtrans", nspec_abs, NDIM * NDIM * NDIM, N);
#endif
        detail::memset(Rsum, 0);
        detail::memset(Rtrans, 0);
        nk_ptr->init_pml(nspec_abs);
        this->prepare_pml_coefs();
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
        *mesh_, static_cast<int>(PhysicsType::FLUID),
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
        seismo_p = dm_.add<Real>("AcousticSolver/seismo_p", nt_seis, nrecvs);
        detail::memset(seismo_p, 0);
        if(gpu::GPU_MODE) {
            h_seismo_p_ = dm_host_.add<Real>("AcousticSolver/h_seismo_p", nt_seis, nrecvs);
        }
        else {
            h_seismo_p_ = View(seismo_p.data_handle(), nt_seis, nrecvs);
        }
        detail::deep_copy(h_seismo_p_, seismo_p);
    }

    if(param.SAVE_SEISMO_DISPL) {
        seismo_d = dm_.add<Real>("AcousticSolver/seismo_d", nt_seis, nrecvs, NDIM);
        detail::memset(seismo_d, 0);
        if(gpu::GPU_MODE) {
            h_seismo_d_ = dm_host_.add<Real>("AcousticSolver/h_seismo_d", nt_seis, nrecvs, NDIM);
        }
        else {
            h_seismo_d_ = View(seismo_d.data_handle(), nt_seis, nrecvs, NDIM);
        }
        detail::deep_copy(h_seismo_d_, seismo_d);
    }

    if(param.SIMU_TYPE == 'A') {
        stf_adj = dm_.add<Real>("AcousticSolver/stf_adj", nrecvs, NDIM, param.nt);
        detail::memset(stf_adj, 0);
    }
}

void AcousticSolver::prepare_pml_coefs()
{
    if(mesh_ == nullptr || mat_db_ == nullptr || nk_ptr == nullptr) {
        throw std::runtime_error("AcousticSolver::prepare_pml_coefs requires initialized mesh/material/time scheme");
    }
    if(param.SIMU_TYPE == 'B') {
        throw std::runtime_error("AcousticSolver::prepare_pml_coefs is disabled in backward mode");
    }
    if(!mesh_->ENABLE_PML) {
        throw std::runtime_error("AcousticSolver::prepare_pml_coefs called without ENABLE_PML");
    }
    if(nspec_abs <= 0) {
        return;
    }

    using constants::NDIM;
    using constants::NGLLEM;

    // host staging buffers (packed NGLLEM), copied to the padded device arrays
    std::vector<Real> h_time_vec(nspec_abs * 3 * NDIM * NGLLEM, (Real)0.0);
    std::vector<Real> h_rsum_vec(nspec_abs * NDIM * NGLLEM, (Real)0.0);
    std::vector<Real> h_rtrans_vec(nspec_abs * NDIM * NGLLEM, (Real)0.0);
    View<Real,4> h_time(h_time_vec.data(), nspec_abs, 3, NDIM, NGLLEM);
    View<Real,3> h_rsum(h_rsum_vec.data(), nspec_abs, NDIM, NGLLEM);
    View<Real,3> h_rtrans(h_rtrans_vec.data(), nspec_abs, NDIM, NGLLEM);

    std::array<Real, 3 * NDIM * NGLLEM> pml_time{};
    std::array<Real, NDIM * 2 * NGLLEM> pml_spatial{};

    int ispec_abs = 0;
    const auto fill_range = [&](int start, int count) {
        for(int ispec = start; ispec < start + count; ++ispec) {
            const int ielem = ispec + elem_offset_;
            const int iel_abs = mesh_->g2abs_map[ielem];
            if(iel_abs < 0) {
                throw std::runtime_error("AcousticSolver::prepare_pml_coefs found PML batch element not present in g2abs_map");
            }

            get_pml_conv_coefs(iel_abs, *mat_db_, param.dt, pml_time.data());
            for(int icoef = 0; icoef < 3; ++icoef) {
                for(int idim = 0; idim < NDIM; ++idim) {
                    for(int igll = 0; igll < NGLLEM; ++igll) {
                        const int idx = (icoef * NDIM + idim) * NGLLEM + igll;
                        h_time(ispec_abs, icoef, idim, igll) = pml_time[idx];
                    }
                }
            }

#ifndef USE_CURVSYS
            compute_pml_spatial_coefs(iel_abs, *mat_db_, pml_spatial.data());
            for(int idim = 0; idim < NDIM; ++idim) {
                for(int igll = 0; igll < NGLLEM; ++igll) {
                    const int idx_sum = (idim * 2 + 0) * NGLLEM + igll;
                    const int idx_trans = (idim * 2 + 1) * NGLLEM + igll;
                    h_rsum(ispec_abs, idim, igll) = pml_spatial[idx_sum];
                    h_rtrans(ispec_abs, idim, igll) = pml_spatial[idx_trans];
                }
            }
#endif

            ++ispec_abs;
        }
    };

    fill_range(cnt_reg_mpi_, cnt_pml_mpi_);
    fill_range(cnt_reg_mpi_ + cnt_pml_mpi_ + cnt_reg_inner_, cnt_pml_inner_);

    if(ispec_abs != nspec_abs) {
        throw std::runtime_error("AcousticSolver::prepare_pml_coefs populated unexpected number of PML elements");
    }

    detail::deep_copy2D(nk_ptr->pml_time_coef, h_time);
    detail::deep_copy2D(Rsum, h_rsum);
    detail::deep_copy2D(Rtrans, h_rtrans);
}

} // namespace WaveSem3D
