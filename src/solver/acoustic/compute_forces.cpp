#include "solver/acoustic/AcousticSolver.hpp"
#include "constants.hpp"
#include "kernels/acoustic.hpp"
#include "kernels/sources.hpp"
#include "kernels/utils.hpp"

#include <stdexcept>

namespace WaveSem3D {

void AcousticSolver::compute_displ()
{
    bool keep_pml = true;
    if(param.SIMU_TYPE == 'B') keep_pml = false;
    for(int istage = 0; istage < 2; ++istage) {
        int ispec_start = 0, ispec_start_pml = cnt_reg_mpi_;
        int nspec_used = cnt_reg_mpi_, nspec_used_pml = cnt_pml_mpi_;
        if(istage == 1) {
            ispec_start = cnt_reg_mpi_ + cnt_pml_mpi_;
            ispec_start_pml =  ispec_start + cnt_reg_inner_;
            nspec_used = cnt_reg_inner_;
            nspec_used_pml = cnt_pml_inner_;
        }

        kernels::compute_displ_ac(chi, mesh_->d_jacomat, conn,
                                   displ, ispec_start, nspec_used, elem_offset_);
        if(keep_pml) kernels::compute_displ_ac(chi, mesh_->d_jacomat, conn,
                                                 displ, ispec_start_pml, nspec_used_pml, elem_offset_);
    }
}

void AcousticSolver::compute_forces(Real t, bool send_stage)
{
    if(mesh_ == nullptr || mat_fluid_ == nullptr) {
        throw std::runtime_error("AcousticSolver::compute_forces requires build() first");
    }

    bool keep_pml = true;
    if(param.SIMU_TYPE == 'B') {
        keep_pml = false;
    }

    int ispec_start = 0, ispec_start_pml = cnt_reg_mpi_;
    int nspec_used = cnt_reg_mpi_, nspec_used_pml = cnt_pml_mpi_;
    if(!send_stage) {
        ispec_start = cnt_reg_mpi_ + cnt_pml_mpi_;
        nspec_used = cnt_reg_inner_;
        ispec_start_pml =  ispec_start + cnt_reg_inner_;
        nspec_used_pml = cnt_pml_inner_;
    }

    // compute displacement (gradient of chi) at regular and PML elements
    kernels::compute_displ_ac(chi, mesh_->d_jacomat, conn,
                               displ, ispec_start, nspec_used, elem_offset_);
    if(keep_pml) kernels::compute_displ_ac(chi, mesh_->d_jacomat, conn,
                                             displ, ispec_start_pml, nspec_used_pml, elem_offset_);

    if(mat_fluid_->ATTENUATION) {
        constexpr int NSLS = MaterialBase::NSLS;
        if(nk_ptr == nullptr || nk_ptr->mem_coef.extent(0) != NSLS || nk_ptr->att_div_prev.extent(0) != nspec
           || att_mem_eps.extent(0) != nspec || att_mem_eps.extent(1) != NSLS) {
            throw std::runtime_error(
                "AcousticSolver::compute_forces attenuation is enabled but attenuation arrays are not initialized"
            );
        }

        kernels::update_attenuation_memory_ac(displ, nk_ptr->mem_coef, nk_ptr->att_div_prev,
                                              att_mem_eps, NSLS, ispec_start, nspec_used);
        kernels::assemble_internal_force_visco_ac(displ, mesh_->d_jacodet, mat_fluid_->d_xkappa,
                                                  mat_fluid_->d_Dfactor_k, att_mem_eps, conn, ddchi,
                                                  NSLS, ispec_start, nspec_used, elem_offset_);
    } else {
        kernels::assemble_internal_force_iso_ac(displ, mesh_->d_jacodet, mat_fluid_->d_xkappa,
                                                 conn, ddchi,
                                                 ispec_start, nspec_used, elem_offset_);
    }

    if(send_stage) {
        this->add_source_terms(t);
    }
}

void AcousticSolver::add_source_terms(Real t)
{
    // ddchi is a scalar nodal field; view it as a single-component dof field
    View<Real,2> ddchi_2d(ddchi.data_handle(), ndof, 1);
    View<Real,3> evts_terms_3d(evts_terms.data_handle(), evts_terms.extent(0), 1, evts_terms.extent(1));
    View<Real,3> stf_func_3d(stf_func.data_handle(), stf_func.extent(0), 1, stf_func.extent(1));
    if(param.SIMU_TYPE != 'A') {
        kernels::add_forward_source(ddchi_2d, conn, evts_elemnts, evts_terms_3d,
                                    stf_func_3d, t, param.t0, param.dt, param.nt);
    } else {
        kernels::add_adjoint_source(ddchi_2d, conn, recv_elemnts, recv_terms,
                                    stf_adj, t, param.t0, param.dt, param.nt);
    }
}

void AcousticSolver::invert_mass_matrix()
{
    kernels::apply_massinv(
        View(ddchi.data_handle(), ddchi.size()),
        View(rmassinv.data_handle(), rmassinv.size())
    );
}

} // namespace WaveSem3D
