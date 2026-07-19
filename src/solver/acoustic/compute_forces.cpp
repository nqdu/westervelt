#include "solver/acoustic/AcousticSolver.hpp"
#include "share/gpu/gpu.hpp"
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
        int offset_pml = cnt_reg_mpi_;
        if(istage == 1) {
            ispec_start = cnt_reg_mpi_ + cnt_pml_mpi_;
            ispec_start_pml =  ispec_start + cnt_reg_inner_;
            offset_pml = cnt_reg_mpi_ + cnt_reg_inner_;
            nspec_used = cnt_reg_inner_;
            nspec_used_pml = cnt_pml_inner_;
        }

        const auto &wd_bc = bc_ptr->discontinuity_bc;
        kernels::compute_displ_ac(
            chi,mat_fluid_->d_xrho,
            mesh_->d_jacomat,conn,
            wd_bc.elem_lookup,wd_bc.conn,
            View(wd_bc.u.data_handle(), wd_bc.u.extent(0), wd_bc.u.extent(1)),
            displ, pml_grad, ispec_start, nspec_used, elem_offset_,
            0,false,gpu::GPU_MODE
        );
        if(keep_pml) kernels::compute_displ_ac(
            chi,mat_fluid_->d_xrho,
            mesh_->d_jacomat,conn,
            wd_bc.elem_lookup,wd_bc.conn,
            View(wd_bc.u.data_handle(), wd_bc.u.extent(0), wd_bc.u.extent(1)),
            displ, pml_grad, ispec_start_pml, nspec_used_pml, elem_offset_,
            offset_pml, true,gpu::GPU_MODE
        );
    }
}

void AcousticSolver::compute_forces(Real t, bool send_stage)
{
    bool keep_pml = true;
    if(param.SIMU_TYPE == 'B') keep_pml = false; // for backward simulation, we don't need to compute forces in PML, which can save some computation

    int ispec_start = 0, ispec_start_pml = cnt_reg_mpi_;
    int nspec_used = cnt_reg_mpi_, nspec_used_pml = cnt_pml_mpi_;
    int offset_pml = cnt_reg_mpi_;
    if(!send_stage) {
        ispec_start = cnt_reg_mpi_ + cnt_pml_mpi_;
        nspec_used = cnt_reg_inner_;
        ispec_start_pml =  ispec_start + cnt_reg_inner_;
        nspec_used_pml = cnt_pml_inner_;
        offset_pml = cnt_reg_mpi_ + cnt_reg_inner_;
    }

    // // debug
    // keep_pml = false;
    // ispec_start = 0; nspec_used = cnt_reg_mpi_ + cnt_pml_mpi_;
    // if(!send_stage) {
    //     ispec_start = cnt_reg_mpi_ + cnt_pml_mpi_;
    //     nspec_used = cnt_reg_inner_ + cnt_pml_inner_;
    // }

    const auto &wd_bc = bc_ptr->discontinuity_bc;

    // compute displacement (gradient of chi) at regular and PML elements
    kernels::compute_displ_ac(
        chi,mat_fluid_->d_xrho,
        mesh_->d_jacomat,conn,
        wd_bc.elem_lookup,wd_bc.conn,
        View(wd_bc.u.data_handle(), wd_bc.u.extent(0), wd_bc.u.extent(1)),
        displ, pml_grad, ispec_start, nspec_used, elem_offset_,
        0,false,gpu::GPU_MODE
    );
    if(keep_pml) kernels::compute_displ_ac(
        chi,mat_fluid_->d_xrho,
        mesh_->d_jacomat,conn,
        wd_bc.elem_lookup,wd_bc.conn,
        View(wd_bc.u.data_handle(), wd_bc.u.extent(0), wd_bc.u.extent(1)),
        displ, pml_grad, ispec_start_pml, nspec_used_pml, elem_offset_,
        offset_pml, true,gpu::GPU_MODE
    );

    // compute internal forces
    kernels::compute_internal_force_ac(
        displ,mesh_->d_jacodet,mesh_->d_jacomat,conn,
        ddchi,ispec_start,nspec_used,elem_offset_,
        gpu::GPU_MODE
    );
    if(keep_pml) kernels::compute_pml_force_ac(
        mat_fluid_->d_xrho, nk_ptr->pml_time_coef, 
        Rsum, Rtrans, mesh_->d_jacodet, pml_BT, conn, 
        pml_grad, nk_ptr->pml_grad_prev,
        pml_mem_N,pml_mem_M, 
        nk_ptr->pml_M_rhs, nk_ptr->pml_M_rhs_prev,
        ddchi, ispec_start_pml, nspec_used_pml, elem_offset_, offset_pml,
        gpu::GPU_MODE
    );

    // add source terms if this is the send stage
    if(send_stage) {
        this -> add_source_terms(t);

        // apply boundary conditions to forces
        auto ddchi_2d = View<Real,2>(ddchi.data_handle(), ndof, 1);

        //  neumann boundary conditions
        bc_ptr->apply_neumann(ddchi_2d, conn);

        // apply discontinuity boundary conditions
        bc_ptr->apply_discontinuity_force(mat_fluid_->d_xrho, ddchi_2d, conn);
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
                                    stf_func_3d, t, param.t0, param.dt, param.nt, gpu::GPU_MODE);
    } else {
        kernels::add_adjoint_source(ddchi_2d, conn, recv_elemnts, recv_terms,
                                    stf_adj, t, param.t0, param.dt, param.nt, gpu::GPU_MODE);
    }
}

void AcousticSolver::invert_mass_matrix()
{
    kernels::apply_massinv(
        View(ddchi.data_handle(), ddchi.size()),
        View(rmassinv.data_handle(), rmassinv.size()),
        gpu::GPU_MODE
    );

    // fixed and dirichlet boundary conditions for the second derivative
    auto ddchi_2d = View<Real,2>(ddchi.data_handle(), ndof, 1);
    bc_ptr->apply_dirichlet(ddchi_2d, conn, 2);
    bc_ptr->apply_fixed(ddchi_2d, conn);
}

} // namespace WaveSem3D
