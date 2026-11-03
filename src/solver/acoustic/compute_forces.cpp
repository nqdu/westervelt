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
    const bool is_rk = param.TIME_SCHEME == TimeSchemeOption::RK;

    bool keep_pml = true;
    if(SIMU_TYPE == 'C') keep_pml = false; // the reconstructed field is only used outside the PML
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
            displ, ispec_start, nspec_used, elem_offset_,
            gpu::GPU_MODE
        );
        if(keep_pml) kernels::compute_pml_displ_ac(
            chi,mat_fluid_->d_xrho,
            mesh_->d_jacomat,conn,
            wd_bc.elem_lookup,wd_bc.conn,
            View(wd_bc.u.data_handle(), wd_bc.u.extent(0), wd_bc.u.extent(1)),
            pml_time_coef, Rsum, Rtrans,
            displ, pml_grad, pml_N, pml_N_rhs,ispec_start_pml, nspec_used_pml, elem_offset_,
            offset_pml,is_rk,gpu::GPU_MODE
        );
    }
}

void AcousticSolver::compute_forces(Real t, bool send_stage)
{
    const bool is_rk = param.TIME_SCHEME == TimeSchemeOption::RK;

    bool keep_pml = true;
    // the PML only runs when its state matters: forward, adjoint and segment replays
    if(SIMU_TYPE == 'C' && param.SAVE_STATE != CheckpointOption::CKPOINTING) keep_pml = false;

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

    const auto &wd_bc = bc_ptr->discontinuity_bc;

    // compute displacement (gradient of chi) at regular and PML elements
    kernels::compute_displ_ac(
        chi,mat_fluid_->d_xrho,
        mesh_->d_jacomat,conn,
        wd_bc.elem_lookup,wd_bc.conn,
        View(wd_bc.u.data_handle(), wd_bc.u.extent(0), wd_bc.u.extent(1)),
        displ, ispec_start, nspec_used, elem_offset_,
        gpu::GPU_MODE
    );
    if(keep_pml) kernels::compute_pml_displ_ac(
        chi,mat_fluid_->d_xrho,
        mesh_->d_jacomat,conn,
        wd_bc.elem_lookup,wd_bc.conn,
        View(wd_bc.u.data_handle(), wd_bc.u.extent(0), wd_bc.u.extent(1)),
        pml_time_coef, Rsum, Rtrans,
        displ, pml_grad, pml_N, pml_N_rhs,ispec_start_pml, nspec_used_pml, elem_offset_,
        offset_pml,is_rk,gpu::GPU_MODE
    );

    // compute internal forces
    kernels::compute_internal_force_ac(
        displ,mesh_->d_jacodet,mesh_->d_jacomat,conn,
        ddchi,ispec_start,nspec_used,elem_offset_,
        gpu::GPU_MODE
    );
    if(keep_pml) kernels::compute_pml_force_ac(
        pml_time_coef,
        Rsum, Rtrans, mesh_->d_jacodet, mesh_->d_jacomat, conn,
        displ,
        pml_M,
        pml_M_rhs,
        ddchi, ispec_start_pml, nspec_used_pml, elem_offset_, offset_pml,
        is_rk,gpu::GPU_MODE
    );

    // Attenuation memory force: the M_R sum_p a_p w_p g^p of (7.14) under rk, and its
    // explicit Newmark predictor under (7.18) -- where the implicit half (Gamma M_R)
    // is already inside rmassinv, so only this is left to subtract before the mass
    // inverse. Applied over the same elements the mass matrix weighted, hence the PML
    // batch too. att_ddchi is empty without attenuation, so this is then a no-op.
    if(att_ddchi.size() > 0) {
        kernels::compute_att_force_ac(
            att_ddchi, ddchi_prev, mem_coef,
            mat_fluid_->d_Dfactor_k, mat_fluid_->d_xkappa,
            mesh_->d_jacodet, conn,
            wd_bc.elem_lookup, wd_bc.conn, ddchi_wd_prev, ddchi,
            ispec_start, nspec_used, elem_offset_, is_rk, gpu::GPU_MODE
        );
        if(keep_pml) kernels::compute_att_force_ac(
            att_ddchi, ddchi_prev, mem_coef,
            mat_fluid_->d_Dfactor_k, mat_fluid_->d_xkappa,
            mesh_->d_jacodet, conn,
            wd_bc.elem_lookup, wd_bc.conn, ddchi_wd_prev, ddchi,
            ispec_start_pml, nspec_used_pml, elem_offset_, is_rk, gpu::GPU_MODE
        );
    }

    // add the external loads if this is the send stage, so the halo assembles
    // them together with -K chi
    if(send_stage) {
        this -> add_external_loads(t, ddchi);
    }
}

/**
 * @brief accumulate the external loads at time t into `field`
 *
 * The fluid counterpart of ElasticSolver::add_external_loads: point (or adjoint)
 * sources, the Neumann load and the injected discontinuity, with no stiffness
 * and no state advanced, so an implicit scheme can ask for F at t_{n+1} on its
 * own.
 *
 * @param t     current time
 * @param field accumulated, shape(ndof)
 */
void AcousticSolver::add_external_loads(Real t, View<Real,1> field)
{
    // the field is a scalar nodal one; view it as a single-component dof field
    View<Real,2> field_2d(field.data_handle(), ndof, 1);
    if(SIMU_TYPE != 'A') {
        // One path whether or not the fluid attenuates: the displacement-source skip
        // must not depend on attenuation, and the generic add_forward_source() knows
        // nothing about it. Without attenuation the material views are empty and the
        // kernel reduces to evts_terms * S(t).
        kernels::add_forward_source_visco_ac(
            field, conn, evts_elemnts, evts_is_force, evts_terms, stf_func,
            mat_fluid_->d_scale_kappa, mat_fluid_->d_Dfactor_k,
            t, param.t0, param.dt, param.nt, gpu::GPU_MODE
        );
    } else {
        kernels::add_adjoint_source(field_2d, conn, recv_elemnts, recv_terms,
                                    stf_adj, t, param.t0, param.dt, param.nt, gpu::GPU_MODE);
    }

    // surface integrals: Neumann load and the injected discontinuity. The fluid
    // mass matrix is kappa^-1-weighted, not rho-weighted (CPML.pdf 8.15), so this
    // passes the lumped mass built by prepare_discontinuity_mass_() rather than
    // d_xrho.
    bc_ptr->apply_neumann(field_2d, conn);
    bc_ptr->apply_discontinuity_force(mass_wd, field_2d, conn);
}

/**
 * @brief damp the wavefield inside the sponge layer, a no-op without one
 *
 * mask_taper is a per-dof multiplicative factor (1 outside the layer, decaying
 * inwards), so this reuses apply_massinv, which is the same element-wise product.
 */
void AcousticSolver::apply_sponge_taper()
{
    if(!mesh_->ENABLE_SPONGE) return;

    auto taper = View(mask_taper.data_handle(), mask_taper.size());
    kernels::apply_massinv(View(chi.data_handle(), chi.size()), taper, gpu::GPU_MODE);
    kernels::apply_massinv(View(dchi.data_handle(), dchi.size()), taper, gpu::GPU_MODE);
    kernels::apply_massinv(View(ddchi.data_handle(), ddchi.size()), taper, gpu::GPU_MODE);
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

    // Advance (newmark) or differentiate (rk) the memory variables. Both are driven
    // by chi.., so both belong here rather than before the forces: chi.. only exists
    // once the mass inverse above has run. Under Newmark ddchi_prev still holds
    // chi..n, parked by newmark_update(0) before the force accumulation overwrote it.
    const auto &wd_bc = bc_ptr->discontinuity_bc;

    if(param.TIME_SCHEME == TimeSchemeOption::RK) {
        // d(g^p)/dt = -w_p g^p + chi.., (7.12), into the matching slot of y_rhs.
        // On the negative side of an injection interface the driving acceleration is
        // chi..^- = chi..^+ + Dchi..Gamma, CPML.pdf (8.17).
        kernels::compute_att_ddchi_rhs_ac(
            att_ddchi, ddchi, mem_coef, conn,
            wd_bc.elem_lookup, wd_bc.conn, wd_bc.a,
            att_ddchi_rhs, gpu::GPU_MODE
        );
    }
    else {
        // g^p_n+1 = alpha_p g^p_n + beta~_p chi..n + gamma~_p chi..n+1, (7.15) line 4,
        // with both accelerations taken on the negative side, (8.17)
        kernels::update_att_ddchi_ac(
            att_ddchi, ddchi_prev, ddchi, mem_coef, conn,
            wd_bc.elem_lookup, wd_bc.conn, ddchi_wd_prev, wd_bc.a,
            gpu::GPU_MODE
        );

        // park Dchi..Gamma_n+1 for the next step's beta~_p term. Must come AFTER the
        // recurrence above, which still needs the step-n value, and after the force
        // kernels, which read it as chi..n.
        if(ddchi_wd_prev.size() > 0) {
            detail::deep_copy(ddchi_wd_prev, wd_bc.a);
        }
    }
}

} // namespace WaveSem3D
