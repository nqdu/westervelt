#include "solver/elastic/ElasticSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/elastic.hpp"
#include "kernels/sources.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/mpi/mpi.hpp"
#include "kernels/utils.hpp"

namespace WaveSem3D
{

/**
 * @brief compute strain tensor at each element, including regular and PML elements
 */
void ElasticSolver::
compute_strain()
{
    bool keep_pml = true;
    const bool is_rk = (param.TIME_SCHEME ==  TimeSchemeOption::RK);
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
        kernels::compute_strain_el(
            displ, mesh_->d_jacomat, conn, 
            wd_bc.elem_lookup, wd_bc.conn, wd_bc.u,
            strain,
            ispec_start, nspec_used, elem_offset_, gpu::GPU_MODE
        );
        if(keep_pml) kernels::compute_pml_strain_el(
            displ, mesh_->d_jacomat, conn,
            pml_time_coef, Rsum, Rtrans,
            strain, pml_grad,pml_N,pml_N_rhs,
            ispec_start_pml, nspec_used_pml, elem_offset_, 
            offset_pml, is_rk, gpu::GPU_MODE
        );
    }
}

void ElasticSolver::
compute_forces(Real t,bool send_stage)
{
    bool keep_pml = true;
    const bool is_rk = (param.TIME_SCHEME ==  TimeSchemeOption::RK);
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

    // compute strains at regular and pml elements
    kernels::compute_strain_el(
        displ, mesh_->d_jacomat, conn, 
        wd_bc.elem_lookup, wd_bc.conn, wd_bc.u,
        strain,
        ispec_start, nspec_used, elem_offset_, 
        gpu::GPU_MODE
    );
    if(keep_pml) kernels::compute_pml_strain_el(
        displ, mesh_->d_jacomat, conn,
        pml_time_coef, Rsum, Rtrans,
        strain, pml_grad,pml_N,pml_N_rhs,
        ispec_start_pml, nspec_used_pml, elem_offset_, offset_pml, 
        is_rk, gpu::GPU_MODE
    );

    #define RUN_REGULAR(model) \
        kernels::compute_internal_force_el( \
            model, strain, mesh_->d_jacodet,  \
            mesh_->d_jacomat, conn, accel, \
        ispec_start, nspec_used, elem_offset_, gpu::GPU_MODE);
    #define RUN_PML(model) \
        if(keep_pml) kernels::compute_pml_force_el( \
            model, strain, \
            pml_M, pml_time_coef, Rsum, Rtrans,  \
            pml_M_rhs, \
            mesh_->d_jacodet, mesh_->d_jacomat, conn, accel, \
            ispec_start_pml, nspec_used_pml, elem_offset_, offset_pml,  \
            is_rk, gpu::GPU_MODE);
    
    // based on constitutive model, compute internal forces at regular and pml elements.
    // exactly one law contributes to `accel` per call: LinearElastic covers both the
    // isotropic and the anisotropic elastic cases, ViscoElastic replaces it (rather than
    // adding to it) whenever attenuation is on.
    if(!mat_solid_->ATTENUATION) {
        auto model = mat_solid_->ANISOTROPY
                   ? kernels::LinearElastic(mat_solid_->d_xcij)
                   : kernels::LinearElastic(mat_solid_->d_xkappa, mat_solid_->d_xmu);
        RUN_REGULAR(model);
        RUN_PML(model);
    }
    else {
        // Regular elements carry the full viscoelastic law, which also advances the
        // memory variables as it forms the stress (kernels/constituitive.hpp).
        // The anisotropic form applies the same two complex moduli M1/M2 to the Voigt
        // averages Kbar/mubar extracted from cij, eq. (6.21); it cannot go through
        // xkappa/xmu, which for an anisotropic model hold only the Voigt average
        // create_voigt_average() writes for reporting.
        auto model = mat_solid_->ANISOTROPY
                   ? kernels::ViscoElastic(
                         mat_solid_->d_scale_kappa, mat_solid_->d_scale_mu,
                         mat_solid_->d_xcij,
                         mat_solid_->d_Dfactor_k, mat_solid_->d_Dfactor_m,
                         att_eps, att_eps_rhs, mem_coef, is_rk)
                   : kernels::ViscoElastic(
                         mat_solid_->d_scale_kappa, mat_solid_->d_scale_mu,
                         mat_solid_->d_xkappa, mat_solid_->d_xmu,
                         mat_solid_->d_Dfactor_k, mat_solid_->d_Dfactor_m,
                         att_eps, att_eps_rhs, mem_coef, is_rk);
        RUN_REGULAR(model);

        // The PML runs the ELASTIC law even when attenuation is on. The C-PML here is
        // derived for an elastic medium -- compute_pml_strain_el hands the force routine
        // the coordinate-STRETCHED strain, so driving memory variables off it would not
        // be the viscoelastic C-PML (Martin & Komatitsch 2009) but an underived mixture.
        // This is exact provided the model tapers Q up to 9999 -- the value interp_model
        // itself writes for "no attenuation" -- before the layer, which drives
        // scale_kappa/scale_mu -> 1 and Dfactor -> 0 there; the raw xkappa/xmu
        // are then the right moduli, since they are the ones the dispersion correction
        // makes the effective moduli equal at f_ref. Residual reflection ~1/(4Q) ~ 1e-4,
        // an order of magnitude under the PML's own floor. Revisit for Q < ~50 models.
        // The elastic law still has to match the medium's own symmetry, hence the same
        // cij/kappa-mu choice as above -- for an anisotropic model xkappa/xmu are not
        // the moduli the layer must be continuous with.
        auto pml_model = mat_solid_->ANISOTROPY
                       ? kernels::LinearElastic(mat_solid_->d_xcij)
                       : kernels::LinearElastic(mat_solid_->d_xkappa, mat_solid_->d_xmu);
        RUN_PML(pml_model);
    }


    // add the external loads, at the send stage so the halo assembles them
    // together with -K u
    if(send_stage) {
        this -> add_external_loads(t, accel);
    }

    #undef RUN_REGULAR
    #undef RUN_PML
}

/**
 * @brief accumulate the external loads at time t into `field`
 *
 * Everything that sits on the right of M u.. + K u = F: the point sources (the
 * adjoint sources for a SIMU_TYPE 'A' run), the Neumann traction and the
 * discontinuity flux. Split out of compute_forces() so an implicit scheme can
 * ask for F on its own -- it needs the load at t_{n+1} while the stiffness is
 * inside its operator -- without re-deriving which pieces make it up.
 *
 * @param t     current time
 * @param field accumulated, shape(ndof,NDIM)
 */
void ElasticSolver::
add_external_loads(Real t, View<Real,2> field)
{
    if(SIMU_TYPE != 'A') {
        kernels::add_forward_source(field, conn, evts_elemnts, evts_terms,
                                    stf_func, t, param.t0, param.dt, param.nt, gpu::GPU_MODE);
    }
    else {
        kernels::add_adjoint_source(field, conn, recv_elemnts, recv_terms,
                                    stf_adj, t, param.t0, param.dt, param.nt, gpu::GPU_MODE);
    }

    // surface integrals: Neumann traction and the driven discontinuity
    bc_ptr->apply_neumann(field, conn);
    bc_ptr->apply_discontinuity_force(mass_wd, field, conn);
}


/**
 * @brief damp the wavefield inside the sponge layer, a no-op without one
 *
 * mask_taper is a per-dof multiplicative factor (1 outside the layer, decaying
 * inwards), so this reuses apply_massinv, which is the same element-wise product.
 */
void ElasticSolver::
apply_sponge_taper()
{
    if(!mesh_->ENABLE_SPONGE) return;

    auto taper = View(mask_taper.data_handle(),mask_taper.size());
    kernels::apply_massinv(View(displ.data_handle(),displ.size()), taper, gpu::GPU_MODE);
    kernels::apply_massinv(View(veloc.data_handle(),veloc.size()), taper, gpu::GPU_MODE);
    kernels::apply_massinv(View(accel.data_handle(),accel.size()), taper, gpu::GPU_MODE);
}

void ElasticSolver::
invert_mass_matrix()
{
    kernels::apply_massinv(
        View(accel.data_handle(),accel.size()),
        View(rmassinv.data_handle(),rmassinv.size()),
        gpu::GPU_MODE
    );

    // apply boundary conditions for acceleration
    // fixed and dirichlet boundary conditions for acceleration
    bc_ptr->apply_dirichlet(accel,conn,2);
    bc_ptr->apply_fixed(accel,conn);
}

} // namespace WaveSem3D