#include "solver/elastic/ElasticSolver.hpp"
#include "mesh/MaterialType.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/elastic.hpp"
#include "kernels/sources.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/mpi/mpi.hpp"
#include "kernels/utils.hpp"

#include <cmath>
#include <fstream>

namespace WaveSem3D
{

/**
 * @brief compute strain tensor at each element, including regular and PML elements
 */
void ElasticSolver::
compute_strain()
{
    bool keep_pml = true;
    const bool is_rk = (param_->TIME_SCHEME ==  TimeSchemeOption::RK);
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
    const bool is_rk = (param_->TIME_SCHEME ==  TimeSchemeOption::RK);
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
 * Forward: computed by SeisOBS::get_stf_window() into h_stf_func_; adjoint
 * (SIMU_TYPE 'A'): read by adj_window_(). Copied to the device on the GPU (the same
 * array on the CPU). Every rank reaches a new window at the same time, which an
 * external stf file and the h5 adjoint file need: reading them is collective.
 *
 * @param it the local step, 0 .. nt-1
 */
void ElasticSolver::
stf_window(int it)
{
    const int NT = param_->NT_STF;
    const bool backward = SIMU_TYPE == 'C' && param_->SAVE_STATE == CheckpointOption::BACKWARD;
    const int g0 = backward ? param_->it_begin + param_->nt - 2 - it - NT
                            : param_->it_begin + it - 1;
    stf_g0_ = g0;
    if(SIMU_TYPE == 'A') {
        this -> adj_window_(g0);
        return;
    }

    const Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
    seis_->get_stf_window(*mesh_, static_cast<int>(MaterialType::SOLID), dt_ * scale_t,
                          t0_ * scale_t, g0, (int)stf_func.extent(2), h_stf_func_);
    if(gpu_mode_) detail::deep_copy(stf_func, h_stf_func_);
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
void ElasticSolver::
adj_window_(int g0)
{
    using constants::NDIM;
    const int nt = param_->nt;

    const int len = (int)stf_adj.extent(2);
    detail::fill(h_stf_adj_, 0);
    // disk samples of the window, nt-1-(g0+len-1) .. nt-1-g0, clipped to the trace
    const int d_lo = std::max(nt - g0 - len, 0), d_hi = std::min(nt - 1 - g0, nt - 1);
    const std::vector<char> comp{'X','Y','Z'};

    if(!param_->SEISMO_FORMAT_AS_H5) {
        if(d_hi < d_lo) return;
        // two columns per sample, time and value
        std::vector<Real> buffer((size_t)(d_hi - d_lo + 1) * 2);
        for(int ir = 0; ir < nrecvs; ir ++) {
        for(int idim = 0; idim < NDIM; idim ++) {
            const std::string filename = IO::OUTPUT_DIR + "/" + recv_names[ir]
                                       + ".BX" + comp[idim] + ".adj.bin";
            std::ifstream fp(filename, std::ios::binary);
            if(!fp.is_open()) {
                mpi::abort_rank(mpi::rank(), "Cannot open adjoint source file " + filename);
            }
            fp.seekg((std::streamoff)d_lo * 2 * sizeof(Real));
            fp.read((char*)buffer.data(), buffer.size() * sizeof(Real));
            for(int d = d_lo; d <= d_hi; d ++) {
                h_stf_adj_(ir,idim,nt - 1 - d - g0) = buffer[(size_t)(d - d_lo) * 2 + 1];
            }
        }}
    }
    else {
        const int myrank = mpi::rank();
        const int phyid = static_cast<int>(MaterialType::SOLID);
        const int offset = mesh_->elem_offset[phyid], nelem = mesh_->elem_counts[phyid];

        // the receivers of this material, known to their owner only: share the flags
        const int nr = seis_->nrecvs;
        std::vector<int> mine(nr, 0), used(nr, 0);
        for(int ir = 0; ir < nr; ir ++) {
            mine[ir] = seis_->recv_ranks[ir] == myrank && seis_->recvs_map[ir] >= offset &&
                       seis_->recvs_map[ir] < offset + nelem;
        }
        if(nr > 0) mpi::sum_all(mine.data(), used.data(), nr);

        HDF5File fs(IO::OUTPUT_DIR + "/seismograms_adj_" + IO::PHYSICS_SUFFIX[phyid] + ".h5", "r");
        std::vector<Real> buffer(nt);
        int irloc = 0;
        for(int ir = 0; ir < nr; ir ++) {
            if(!used[ir]) continue;
            const int owner = seis_->recv_ranks[ir];
            const std::string name = seis_->network[ir] + "." + seis_->staname[ir];
            for(int idim = 0; idim < NDIM; idim ++) {
                fs.get_var(name + "/BX" + comp[idim], buffer.data(),
                           {owner == myrank ? nt : 0, 1}, owner);
                if(owner != myrank) continue;
                for(int d = d_lo; d <= d_hi; d ++) {
                    h_stf_adj_(irloc,idim,nt - 1 - d - g0) = buffer[d];
                }
            }
            if(owner == myrank) irloc ++;
        }
        fs.close();
    }

    // The files hold dchi/du in physical units: the derivative of the misfit with
    // respect to the physical displacement, per physical second. The solver's
    // displacement is the physical one over scale_displ and its time step is the
    // physical one over scale_t, so the force the adjoint equation needs is the
    // file's value times scale_displ * scale_t. With it the adjoint field, and the
    // kernels built from it, come out in the solver's own units (see src/adjoint).
    const Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
    const Real scale_displ = param_->SCALE_FORCE * std::pow(mesh_->SCALE_LENGTH,2) / SCALE_MODULUS;
    const Real adj_scale = scale_displ * scale_t;
    Real *adj = h_stf_adj_.data_handle();
    for(size_t i = 0; i < h_stf_adj_.size(); i ++) adj[i] *= adj_scale;

    if(gpu_mode_) detail::deep_copy(stf_adj, h_stf_adj_);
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
    // the window of this step, loaded by stf_window(); the forward axis runs over the
    // whole split run, samples 0 .. it_begin + nt
    if(SIMU_TYPE != 'A') {
        kernels::add_forward_source(field, conn, evts_elemnts, evts_terms,
                                    stf_func, t, t0_, dt_, param_->it_begin + param_->nt + 1,
                                    stf_g0_, gpu::GPU_MODE);
    }
    else {
        kernels::add_adjoint_source(field, conn, recv_elemnts, recv_terms,
                                    stf_adj, t, t0_, dt_, param_->nt, stf_g0_, gpu::GPU_MODE);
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

    // rk: accel is the a slot of y_rhs, and the v slot is a copy of veloc taken
    // before this taper, so the rhs the next update uses gets the same mask
    if(param_->TIME_SCHEME == TimeSchemeOption::RK) {
        kernels::apply_massinv(View(rk_ptr->y_rhs.data_handle(),veloc.size()), taper, gpu::GPU_MODE);
    }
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