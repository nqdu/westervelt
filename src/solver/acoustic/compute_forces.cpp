#include "solver/acoustic/AcousticSolver.hpp"
#include "solver/utils/memory_variables.hpp"
#include "mesh/MaterialType.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"

#include "share/gpu/gpu.hpp"
#include "constants.hpp"
#include "kernels/acoustic.hpp"
#include "kernels/sources.hpp"
#include "kernels/utils.hpp"

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace WaveSem3D {

void AcousticSolver::compute_displ()
{
    const bool is_rk = param_->TIME_SCHEME == TimeSchemeOption::RK;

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

/**
 * @brief element-wise fluid acceleration grad(ddchi)/rho at the regular elements
 *
 * compute_displ_ac() applied to ddchi, with the acceleration jump of a wavefield
 * discontinuity in place of the potential jump. Nothing in the solver's state is
 * touched, so the adjoint kernels (src/adjoint) can call it on any solver; PML
 * elements are left as they are, their entries are not meaningful.
 *
 * @param accel OUT, shape(nspec,NDIM,N)
 */
void AcousticSolver::compute_grad_elem(View<const Real,1> field, View<Real,3> out) const
{
    for(int istage = 0; istage < 2; ++istage) {
        const int ispec_start = (istage == 0) ? 0 : cnt_reg_mpi_ + cnt_pml_mpi_;
        const int nspec_used = (istage == 0) ? cnt_reg_mpi_ : cnt_reg_inner_;
        kernels::compute_displ_ac(
            field, mat_fluid_->d_xrho,
            mesh_->d_jacomat, conn,
            View<const int,1>{}, View<const int,2>{}, View<const Real,2>{},
            out, ispec_start, nspec_used, elem_offset_,
            gpu::GPU_MODE
        );
    }
}

void AcousticSolver::compute_forces(Real t, bool send_stage)
{
    const bool is_rk = param_->TIME_SCHEME == TimeSchemeOption::RK;

    bool keep_pml = true;
    // the PML only runs when its state matters: forward, adjoint and segment replays
    if(SIMU_TYPE == 'C' && param_->SAVE_STATE != CheckpointOption::CKPOINTING) keep_pml = false;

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

    // displacement (gradient of chi) and internal force at the regular and the PML
    // elements, one merged pass each (displ is still written). The displacement-only
    // routines stay for compute_displ(), which a reconstruction needs without the force.
    kernels::compute_internal_force_ac(
        chi, mat_fluid_->d_xrho,
        mesh_->d_jacodet, mesh_->d_jacomat, conn,
        wd_bc.elem_lookup, wd_bc.conn,
        View(wd_bc.u.data_handle(), wd_bc.u.extent(0), wd_bc.u.extent(1)),
        displ, ddchi, ispec_start, nspec_used, elem_offset_,
        gpu::GPU_MODE
    );
    if(keep_pml) kernels::compute_pml_internal_force_ac(
        chi, mat_fluid_->d_xrho,
        mesh_->d_jacodet, mesh_->d_jacomat, conn,
        wd_bc.elem_lookup, wd_bc.conn,
        View(wd_bc.u.data_handle(), wd_bc.u.extent(0), wd_bc.u.extent(1)),
        pml_time_coef, Rsum, Rtrans,
        displ, pml_grad, pml_N, pml_N_rhs, pml_M, pml_M_rhs,
        ddchi, ispec_start_pml, nspec_used_pml, elem_offset_, offset_pml,
        is_rk, gpu::GPU_MODE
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
 * @brief put the source windows of the next NT_STF steps on the device, at step it
 *
 * Called at it % NT_STF == 0 (initialize() and advance_step()), for steps
 * it .. it+NT_STF-1. Column j = 0 .. NT_STF+1 of the window is the sample at
 *
 *     t0_ + (it_begin + it - 1 + j) * dt_,
 *
 * the chunk's NT_STF steps (columns 1 .. NT_STF) and one more sample on each side:
 * the rk stages of the first step, inside (t_{g-1}, t_g), interpolate from column 0,
 * and an evaluation at t_g that floors to g reads g+1, column NT_STF+1 at the last
 * step. Step it of a backward walk evaluates them in [t_g, t_{g+1}),
 * g = nt-2-it, so its window ends at sample nt-1-it. A CKPOINTING replay steps
 * forward, its segments start at multiples of NT_SAMP, and NT_SAMP is a multiple of
 * NT_STF (SolverConfig), so a segment starts a window.
 *
 * Forward: row 0 S from SeisOBS::get_stf_window(), rows 1..NSLS the G_p of a pressure
 * source, the recurrence restarted from its state at g0 (gp_state_), built in
 * h_stf_func_. Adjoint (SIMU_TYPE 'A'): read by adj_window_(). Copied to the device on
 * the GPU (the same array on the CPU). Every rank reaches a new window at the same
 * time, which an external stf file and the h5 adjoint file need: reading them is
 * collective.
 *
 * @param it the local step, 0 .. nt-1
 */
void AcousticSolver::stf_window(int it)
{
    using constants::NDIM;
    const int NT = param_->NT_STF;
    const bool backward = SIMU_TYPE == 'C' && param_->SAVE_STATE == CheckpointOption::BACKWARD;
    const int g0 = backward ? param_->it_begin + param_->nt - 2 - it - NT
                            : param_->it_begin + it - 1;
    stf_g0_ = g0;
    if(SIMU_TYPE == 'A') {
        this -> adj_window_(g0);
        return;
    }

    const int len = (int)stf_func.extent(2);
    const Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
    std::vector<Real> s_vec((size_t)nevts * NDIM * len);
    auto s = View(s_vec.data(), nevts, NDIM, len);
    seis_->get_stf_window(*mesh_, static_cast<int>(MaterialType::FLUID), dt_ * scale_t,
                          t0_ * scale_t, g0, len, s);

    const int NSLS = nstf_src - 1;
    std::vector<Real> coef((size_t)std::max(NSLS,1) * 3, (Real)0.0);
    if(NSLS > 0) compute_visco_conv_coefs(NSLS, mat_fluid_->w_sls.data(), dt_, coef.data());
    // only a pressure source is convolved (see setup_sources_receivers()); a force
    // source keeps rows 1..NSLS at 0, and the kernel never reads them
    std::vector<uint8_t> is_force(nevts, 0);
    if(NSLS > 0 && nevts > 0) {
        detail::deep_copy(View(is_force.data(), nevts), evts_is_force);
    }

    detail::fill(h_stf_func_, 0);
    for(int ie = 0; ie < nevts; ie ++) {
        for(int j = 0; j < len; j ++) h_stf_func_(ie,0,j) = s(ie,0,j);
        if(NSLS == 0 || gp_state_.empty() || is_force[ie]) continue;

        const double *st = gp_state_.data() + ((size_t)(it / NT) * nevts + ie) * nstf_src;
        std::vector<double> e(st, st + nstf_src);
        for(int j = 0; j < len; j ++) {
            const double s_cur = s(ie,0,j);
            for(int p = 0; p < NSLS; p ++) {
                e[1+p] = coef[p*3+0] * e[1+p] + coef[p*3+1] * e[0] + coef[p*3+2] * s_cur;
                h_stf_func_(ie,1+p,j) = (Real)e[1+p];
            }
            e[0] = s_cur;
        }
    }
    if(gpu::GPU_MODE) detail::deep_copy(stf_func, h_stf_func_);
}

/**
 * @brief the adjoint window from sample g0, see stf_window()
 *
 * The files hold each trace forward in time and the adjoint run starts at the end, so
 * sample g of the window is disk sample nt-1-g (0 outside the trace). Read into
 * h_stf_adj_ and copied to stf_adj (the same array on the CPU). Reading the h5 file is
 * collective: every rank calls get_var() for every receiver of this material, in the
 * order of SeisOBS, with the receiver's owner as the reading rank.
 */
void AcousticSolver::adj_window_(int g0)
{
    const int nt = param_->nt;

    const int len = (int)stf_adj.extent(2);
    detail::fill(h_stf_adj_, 0);
    // disk samples of the window, nt-1-(g0+len-1) .. nt-1-g0, clipped to the trace
    const int d_lo = std::max(nt - g0 - len, 0), d_hi = std::min(nt - 1 - g0, nt - 1);

    if(!param_->SEISMO_FORMAT_AS_H5) {
        if(d_hi < d_lo) return;
        // two columns per sample, time and value
        std::vector<Real> buffer((size_t)(d_hi - d_lo + 1) * 2);
        for(int ir = 0; ir < nrecvs; ++ir) {
            const std::string filename = IO::OUTPUT_DIR + "/" + recv_names[ir] + "." + adj_component +
                                         (adj_tag.empty() ? "" : "." + adj_tag) + ".adj.bin";
            std::ifstream fp(filename, std::ios::binary);
            if(!fp.is_open()) {
                throw std::runtime_error("AcousticSolver::adj_window_ cannot open " + filename +
                                         ": rerun misfit.py, which writes it");
            }
            fp.seekg((std::streamoff)d_lo * 2 * sizeof(Real));
            fp.read(reinterpret_cast<char*>(buffer.data()), buffer.size() * sizeof(Real));
            for(int d = d_lo; d <= d_hi; d ++) {
                h_stf_adj_(ir,0,nt - 1 - d - g0) = buffer[(size_t)(d - d_lo) * 2 + 1];
            }
        }
    }
    else {
        const int myrank = mpi::rank();
        const int phyid = static_cast<int>(MaterialType::FLUID);
        const int offset = mesh_->elem_offset[phyid], nelem = mesh_->elem_counts[phyid];

        // the receivers of this material, known to their owner only: share the flags
        const int nr = seis_->nrecvs;
        std::vector<int> mine(nr, 0), used(nr, 0);
        for(int ir = 0; ir < nr; ir ++) {
            mine[ir] = seis_->recv_ranks[ir] == myrank && seis_->recvs_map[ir] >= offset &&
                       seis_->recvs_map[ir] < offset + nelem;
        }
        if(nr > 0) mpi::sum_all(mine.data(), used.data(), nr);

        const std::string h5name = IO::OUTPUT_DIR + "/seismograms_adj_" +
                    (adj_tag.empty() ? IO::PHYSICS_SUFFIX[phyid] : adj_tag) + ".h5";
        HDF5File fs(h5name, "r");
        std::vector<Real> buffer(nt);
        int irloc = 0;
        for(int ir = 0; ir < nr; ir ++) {
            if(!used[ir]) continue;
            const int owner = seis_->recv_ranks[ir];
            const std::string name = seis_->network[ir] + "." + seis_->staname[ir];
            std::vector<hsize_t> dims;
            if(!fs.has_var(name + "/" + adj_component, dims)) {
                mpi::abort("AcousticSolver: " + h5name + " has no " + name + "/" + adj_component +
                           ", the adjoint source this solver reads: rerun misfit.py\n");
            }
            fs.get_var(name + "/" + adj_component, buffer.data(), {owner == myrank ? nt : 0, 1}, owner);
            if(owner != myrank) continue;
            for(int d = d_lo; d <= d_hi; d ++) {
                h_stf_adj_(irloc,0,nt - 1 - d - g0) = buffer[d];
            }
            irloc ++;
        }
        fs.close();
    }

    // The adjoint run integrates the adjoint potential mu itself (see
    // src/adjoint/AcousticKernel.hpp), whose source for a pressure misfit
    // g = dchi/dp is -d2g/dt2 (P = -chi..), which tests/adjoint_fd/misfit.py writes in
    // physical units. The pressure is p = -scale_pressure * chi'' in the solver's
    // units, so -g integrated twice needs the factor scale_pressure * scale_t (with
    // chi_phys = scale_pressure * scale_t^2 * chi), and its second derivative in the
    // solver's time t_phys / scale_t two more factors of scale_t. With it the adjoint
    // field, and the kernels built from it, come out in the solver's own units.
    const Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
    const Real scale_pressure = param_->SCALE_FORCE * mesh_->SCALE_LENGTH;
    // (a solver whose adjoint field is the PDF's multiplier itself sets
    // adj_scale_t_power = 1: its source is the residual, no time derivative)
    // multiplied out left to right, so the default is ((sp * st) * st) * st exactly
    Real adj_scale = scale_pressure;
    for(int k = 0; k < adj_scale_t_power; k ++) adj_scale *= scale_t;
    Real *adj = h_stf_adj_.data_handle();
    for(size_t i = 0; i < h_stf_adj_.size(); i ++) adj[i] *= adj_scale;

    if(gpu::GPU_MODE) detail::deep_copy(stf_adj, h_stf_adj_);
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
        // the window of this step, loaded by stf_window(); the forward axis runs over
        // the whole split run, samples 0 .. it_begin + nt
        kernels::add_forward_source_visco_ac(
            field, conn, evts_elemnts, evts_is_force, evts_terms, stf_func,
            mat_fluid_->d_scale_kappa, mat_fluid_->d_Dfactor_k,
            t, t0_, dt_, param_->it_begin + param_->nt + 1, stf_g0_, gpu::GPU_MODE
        );
    } else {
        kernels::add_adjoint_source(field_2d, conn, recv_elemnts, recv_terms,
                                    stf_adj, t, t0_, dt_, param_->nt, stf_g0_, gpu::GPU_MODE);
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

    // rk: ddchi is the ddchi slot of y_rhs, and the dchi slot is a copy of dchi taken
    // before this taper, so the rhs the next update uses gets the same mask
    if(param_->TIME_SCHEME == TimeSchemeOption::RK) {
        kernels::apply_massinv(View(rk_ptr->y_rhs.data_handle(), dchi.size()), taper, gpu::GPU_MODE);
    }
}

void AcousticSolver::invert_mass_matrix()
{
    kernels::apply_massinv(
        View(ddchi.data_handle(), ddchi.size()),
        View(rmassinv.data_handle(), rmassinv.size()),
        gpu::GPU_MODE
    );

    this -> complete_acceleration();
}

/**
 * @brief everything invert_mass_matrix() does once ddchi holds the acceleration
 *
 * Split out so that a solver which turns the assembled force into chi.. by other
 * means -- WesterveltSolver's nodal solve of the nonlinear mass, Westervelt.pdf
 * (47)-(50) -- can still impose the boundary conditions on chi.. and advance the memory
 * variables exactly as here. invert_mass_matrix() is the mass inverse followed by
 * this, unchanged for every existing caller.
 */
void AcousticSolver::complete_acceleration()
{
    // fixed and dirichlet boundary conditions for the second derivative
    auto ddchi_2d = View<Real,2>(ddchi.data_handle(), ndof, 1);
    bc_ptr->apply_dirichlet(ddchi_2d, conn, 2);
    bc_ptr->apply_fixed(ddchi_2d, conn);

    // Advance (newmark) or differentiate (rk) the memory variables. Both are driven
    // by chi.., so both belong here rather than before the forces: chi.. only exists
    // once the mass inverse above has run. Under Newmark ddchi_prev still holds
    // chi..n, parked by newmark_update(0) before the force accumulation overwrote it.
    const auto &wd_bc = bc_ptr->discontinuity_bc;

    if(param_->TIME_SCHEME == TimeSchemeOption::RK) {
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
