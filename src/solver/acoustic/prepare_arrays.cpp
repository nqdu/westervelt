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
#include <set>
#include <vector>

namespace WaveSem3D {

/**
 * @brief size of the attenuation block inside the rk state vector, 0 without attenuation
 */
size_t AcousticSolver::rk_natt_() const
{
    if(!mat_fluid_->ATTENUATION) return 0;

    // att_ddchi is ELEMENT-WISE, shape(nspec,NSLS,N) with the same GLL padding as
    // every other element array: (8.17) makes g^p jump across an injection
    // interface, so it can no longer be stored per dof (see AcousticSolver.hpp).
    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : constants::NGLLEM;
    return (size_t)nspec * mat_fluid_->nsls_att * N;
}

/**
 * @brief size of the PML block (pml_M + pml_N) inside the rk state vector, 0 without PML
 */
size_t AcousticSolver::rk_npml_() const
{
    using namespace constants;
    if(!mesh_->ENABLE_PML) return 0;

    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : NGLLEM;
#ifndef WSEM_USE_CURVSYS
    return (size_t)nspec_abs * (NDIM + NDIM) * N;        // pml_M(NDIM) + pml_N(NDIM)
#else
    return (size_t)nspec_abs * (NDIM + NDIM*NDIM) * N;   // pml_N is N_{li} in curvilinear coordinates
#endif
}

/**
 * @brief compute the global mass matrix
 *
 * Without attenuation the acoustic equation (3.17) is kappa^-1 chi_tt = ..., so
 * the mass weight is the compliance J = 1/kappa.
 *
 * With attenuation the viscoacoustic weak form (7.13) replaces it by the
 * UNRELAXED compliance,
 *
 *     (J_U chi_tt, phi) + sum_p a_p w_p (J_R g^p, phi) + (rho^-1 grad chi, grad phi)
 *         = (J * s, phi).
 *
 * Only the first term is a mass matrix. The memory term is accumulated
 * ELEMENT-WISE in compute_forces, like every other force contribution, so no
 * per-mechanism matrix is assembled here.
 *
 * The weight comes straight out of the database. set_sls_model(is_modulus=false)
 * tabulates it relative to the stored kappa = M(omega_0), so with J_0 = 1/kappa
 *
 *     scale_kappa   = J_U / J_0            ->  J_U       = scale_kappa / kappa
 *     Dfactor_k(p)  = (J_R/J_0) a_p w_p    ->  a_p w_p J_R = Dfactor_k(p) / kappa
 *
 * i.e. the fluid DIVIDES by the stored modulus where the solid multiplies -- the
 * compliance being the reciprocal. Only the first is needed here; Dfactor_k
 * enters solely through the c2 coupling below and, at force time, element-wise.
 *
 * NEWMARK and the c2 coupling. The memory variables are advanced by the analytic
 * recurrence g^{p,n+1} = c0_p g^{p,n} + c1_p chi_tt^n + c2_p chi_tt^{n+1}, whose
 * last term is the acceleration being solved for. Substituting it into (7.13)
 * and collecting chi_tt^{n+1} moves that part onto the left-hand side:
 *
 *     [ J_U + sum_p (a_p w_p J_R) c2_p ] chi_tt^{n+1}
 *         = f - K chi^{n+1} - sum_p (a_p w_p J_R) [ c0_p g^{p,n} + c1_p chi_tt^n ],
 *
 * so the effective mass carries an extra sum_p Dfactor_k(p) c2_p. It is a
 * strictly positive addition (Dfactor_k > 0 in the compliance convention, and
 * c2 > 0), so the matrix stays invertible. Under RK there is no such coupling --
 * the integrator advances g^p from the stage state and (7.12) is evaluated at
 * that state -- so the weight is J_U alone.
 */
void AcousticSolver::compute_mass_matrix()
{
    if(mesh_ == nullptr || mat_fluid_ == nullptr) {
        throw std::runtime_error("AcousticSolver::compute_mass_matrix requires build() first");
    }

    using constants::NGLLEM;
    using libgll::wgll_elem;

    const bool att = mat_fluid_->ATTENUATION;
    const bool is_rk = (param_->TIME_SCHEME == TimeSchemeOption::RK);
    const int NSLS = att ? mat_fluid_->nsls_att : 0;

    std::vector<Real> temp(mesh_->ndof, (Real)0.0);

    for(int ielem = 0; ielem < mesh_->nelmnts; ielem++) {
        const int ispec = ielem - elem_offset_;
        if(ispec < 0 || ispec >= nspec) {
            continue;
        }

        for(int igll3 = 0; igll3 < NGLLEM; igll3++) {
            const int inode = mesh_->conn(ielem, igll3);
            const double jw = mesh_->jacodet(ielem, igll3) * wgll_elem[igll3];
            const double kappa_inv = 1. / mat_fluid_->xkappa(ispec, igll3);

            if(!att) {
                temp[inode] += jw * kappa_inv;
                continue;
            }

            // J_U, plus the implicit part of the memory term under Newmark
            double weight = mat_fluid_->scale_kappa(ispec, igll3);
            if(!is_rk) {
                for(int p = 0; p < NSLS; p ++) {
                    weight += mat_fluid_->Dfactor_k(ispec, p, igll3)
                            * h_mem_coef(p, 2);   // c2_p
                }
            }
            temp[inode] += jw * weight * kappa_inv;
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

    // Same weight, restricted to the injection interface. Built here rather than in
    // prepare_boundary_conditions() so that it can never drift from the mass matrix
    // the solution is divided by -- (8.17) subtracts M^- Dchi..Gamma from the very
    // row that rmassinv then inverts.
    this -> prepare_discontinuity_mass_();
}

/**
 * @brief lumped mass and the previous-step jump at the injection interface,
 *        CPML.pdf (8.17).
 *
 * mass_wd is the diagonal of M^- at the interface points, keyed on the FACE like
 * every other discontinuity array. The weight is the one compute_mass_matrix()
 * assembles at the same points:
 *
 *     no attenuation : 1/kappa
 *     rk             : J_U            = scale_kappa/kappa
 *     newmark        : J_U + Gamma J_R = (scale_kappa + sum_p Dfactor_k(p) c2_p)/kappa
 *
 * The Newmark form carries Gamma because the Schur elimination (7.18) folds Gamma M_R
 * into the effective mass, and eliminating chi..^- = chi..^+ + Dchi..Gamma multiplies
 * the jump by that same effective mass -- not by M_U alone.
 *
 * ddchi_wd_prev holds Dchi..Gamma at step n. Only the Newmark recurrence (7.15) needs
 * it (it reads chi..n as well as chi..n+1); under RK the integrator owns the history,
 * so it stays empty and every kernel branches it off.
 */
void AcousticSolver::prepare_discontinuity_mass_()
{
    using namespace constants;

    auto &bc = bc_ptr->discontinuity_bc;
    if(bc.nfaces <= 0) return;   // same guard apply_discontinuity_force() uses

    const auto &bdry = *bc.bdry_ptr;
    const bool att = mat_fluid_->ATTENUATION;
    const bool is_rk = (param_->TIME_SCHEME == TimeSchemeOption::RK);
    const int NSLS = att ? mat_fluid_->nsls_att : 0;

    std::vector<Real> h_mass_vec((size_t)bc.nfaces * NGLLSF, (Real)0.0);
    View<Real,2> h_mass(h_mass_vec.data(), bc.nfaces, NGLLSF);

    // ONE contribution per (element, node). M^- is a volume mass matrix, so its
    // diagonal at an interface node is the sum over the jump-side ELEMENTS that
    // contain it -- but the kernel loops over FACES. An element owning two or three
    // faces of Gamma (the box edges) would otherwise pay its mass twice or three
    // times at the nodes they share, so the repeat visits are left at zero here.
    // Note the scope: per element, NOT globally. Two different elements sharing an
    // edge node must both contribute, exactly as the assembled M^- would.
    // The traction term in the same kernel is a genuine surface integral and stays
    // per-face; only this inertial term is deduplicated.
    //
    // The face owner IS the negative side, whichever way extrapolation is set: the
    // flag only chooses which region that is. So this is always M^-. Whether the face
    // list can reach all of M^- depends on the shape of the negative region at Gamma:
    //
    //   negative = box interior (extrapolation: false) -- convex, so every negative
    //     element touching Gamma owns a face there and M^- is reproduced exactly,
    //     once the dedup below removes a corner element's repeated faces.
    //   negative = box exterior (extrapolation: true) -- concave at every box edge.
    //     The element diagonally across an edge touches Gamma but owns no face, so
    //     neither this mass nor conn_wd reaches it; the dedup simply never fires
    //     because each face is then named through a different neighbour.
    std::set<std::pair<int,int>> seen;

    for(int iface0 = 0; iface0 < bc.nfaces; iface0 ++) {
        const int iface = iface0 + bc.face_start;
        const int ielem = bdry.face_ielem(iface);
        const int ispec = ielem - elem_offset_;

        for(int igll2 = 0; igll2 < NGLLSF; igll2 ++) {
            const int igll3 = bdry.gll_nodes(iface, igll2);
            if(!seen.insert({ielem, igll3}).second) continue;  // already paid

            const double jw = mesh_->jacodet(ielem, igll3) * libgll::wgll_elem[igll3];
            const double kappa_inv = 1. / mat_fluid_->xkappa(ispec, igll3);

            double weight = 1.;
            if(att) {
                weight = mat_fluid_->scale_kappa(ispec, igll3);
                if(!is_rk) {
                    for(int p = 0; p < NSLS; p ++) {
                        weight += mat_fluid_->Dfactor_k(ispec, p, igll3)
                                * h_mem_coef(p, 2);   // c2_p
                    }
                }
            }
            h_mass(iface0, igll2) = (Real)(jw * weight * kappa_inv);
        }
    }

    mass_wd = pool_.addDevice<Real>("AcousticSolver/mass_wd", bc.nfaces, NGLLSF);
    detail::deep_copy(mass_wd, h_mass);

    if(att && !is_rk) {
        ddchi_wd_prev = pool_.addDevice<Real>("AcousticSolver/ddchi_wd_prev",
                                              bc.nfaces, NGLLSF, bc.ncomp);
        detail::fill(ddchi_wd_prev, 0);
    }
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

    // Anything that is not RK carries chi/dchi/ddchi as Newmark variables --
    // NEWMARK_IMPLICIT included, which is how TASISolver drives this solver as a
    // state container. Testing for NEWMARK alone sent that scheme into the RK
    // branch below, where get_coefs() aborts. ElasticSolver::prepare_arrays
    // takes the same !is_rk form, and the two must agree: TASI maps both fields
    // out of their nk_ptr.
    if(param_->TIME_SCHEME != TimeSchemeOption::RK) {
        // set unique_ptr for newmark data and map chi/dchi/ddchi onto its vectors
        nk_ptr = std::make_unique<NewmarkTimeScheme>(ndof);
        chi = View(nk_ptr->u.data_handle(), ndof);
        dchi = View(nk_ptr->v.data_handle(), ndof);
        ddchi = View(nk_ptr->a.data_handle(), ndof);
    }
    else {
        // for RK method, the y = [chi,dchi,att_ddchi,pml_M,pml_N]
        // and  y_rhs = [dchi,ddchi,dg^p,dpml_M,dpml_N]
        size_t n = ndof * 2; // chi/dchi
        rk_ptr = std::make_unique<RKTimeScheme>(n + rk_natt_() + rk_npml_());

        // get  rk coefs
        rk_ptr->get_coefs();

        // mapping chi/dchi onto rk_ptr. ddchi is not an rk variable: it is the
        // dchi slot of y_rhs, i.e. the time derivative the force kernels write into
        Real *y = rk_ptr->y.data_handle();
        chi = View(y, ndof);
        dchi = View(y + ndof, ndof);
        ddchi = View(rk_ptr->y_rhs.data_handle() + ndof, ndof);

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

    // comm arrays
    this->prepare_comm_arrays();

    // seismograms
    this->prepare_seismograms();

    // prepare boundary condition arrays
    this->prepare_boundary_conditions();

    // attenuation memory variables. MUST precede compute_mass_matrix: under
    // Newmark the c2 coefficient of the g^p recurrence folds into the mass
    // matrix (see there), so h_mem_coef has to exist first.
    if(mat_fluid_->ATTENUATION) {
        this->prepare_att_arrays();
    }

    this->compute_mass_matrix();

    // memory variables for PML
    if(mesh_->ENABLE_PML) {
        this ->prepare_pml_coefs();
    }

    // set taper to mass matrix if required
    if(mesh_->ENABLE_SPONGE) {
        std::vector<Real> h_mask_vec(ndof, (Real)1.0);
        View<Real,1> h_mask(h_mask_vec.data(), ndof);
        // the sponge elements are sorted as regular ones (only PML elements form the
        // pml_mpi/pml_inner blocks, and nspec_abs counts those), so find them by is_abs
        for(int ispec = 0; ispec < nspec; ispec ++) {
            int ielem = ispec + elem_offset_;
            if(!mesh_->is_abs[ielem]) continue;
            int ielem_pml = mesh_->g2abs_map[ielem];
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
                int inode = h_conn(ispec,igll3);
                h_mask(inode) = mat_db_->sponge_taper(ielem_pml,igll3);
            }
        }
        mask_taper = pool_.addDevice<Real>("AcousticSolver/mask_taper", ndof);
        detail::deep_copy(mask_taper, h_mask);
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

    // rk stage times assume gamma[0] = 0, see BCManager::read()
    int nstage = 1;
    if(param_->TIME_SCHEME == TimeSchemeOption::RK) {
        nstage = rk_ptr->nstages;
    }
    bc_ptr->initialize(
        *mesh_, *param_, static_cast<int>(MaterialType::FLUID),
        SIMU_TYPE, 1, nullptr, nstage
    );
    bc_ptr->prepare_arrays(h_conn);

    // a segment replay jumps backward in time, and the files only read one way
    if(SIMU_TYPE == 'C' && param_->SAVE_STATE == CheckpointOption::CKPOINTING &&
       bc_ptr->has_external_fields()) {
        mpi::abort("SIMU_TYPE = C with adjoint.save_state.type = checkpointing does not "
                   "support boundary fields from a file yet!\n");
    }
    if(nstage > 1 && bc_ptr->has_external_fields() && rk_ptr->gamma[0] != 0) {
        mpi::abort("boundary fields from a file need simulation.RK.gamma[0] = 0!\n");
    }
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
    const int nt_seis = param_->NT_SEISMO;
    if(nt_seis <= 0) {
        return;
    }

    if(param_->SAVE_SEISMO_PRESSURE) {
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

    if(param_->SAVE_SEISMO_DISPL) {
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

    if(SIMU_TYPE == 'A') {
        // one window of the adjoint sources, NT_STF + 2 samples, see stf_window()
        stf_adj = pool_.addDevice<Real>("AcousticSolver/stf_adj", nrecvs, 1, param_->NT_STF + 2);
        h_stf_adj_ = gpu::GPU_MODE ? pool_.addHost<Real>("AcousticSolver/h_stf_adj", nrecvs, 1,
                                                         param_->NT_STF + 2)
                                   : stf_adj;
    }
}

void AcousticSolver::prepare_pml_coefs()
{
    // no need to prepare the PML when it is not run
    if(SIMU_TYPE == 'C' && param_->SAVE_STATE != CheckpointOption::CKPOINTING) return;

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
    h_Rtrans_vec.resize(nspec_abs * dim2 * NGLLEM, (Real)0.0);
    h_Rsum_vec.resize(nspec_abs * dim1 * NGLLEM, (Real)0.0);
    h_Rtrans = View(h_Rtrans_vec.data(), nspec_abs, dim2, NGLLEM);
    h_Rsum = View(h_Rsum_vec.data(), nspec_abs, dim1, NGLLEM);
    Rtrans = pool_.addDevice<Real>("ElasticSolver/Rtrans", nspec_abs, dim2, N);
    Rsum = pool_.addDevice<Real>("ElasticSolver/Rsum", nspec_abs, dim1, N);
    pml_grad = pool_.addDevice<Real>("ElasticSolver/pml_grad", nspec_abs, NDIM, N);
    detail::fill(Rtrans, 0);
    detail::fill(Rsum, 0);
    detail::fill(pml_grad, (Real)0.0);
    
    // allocate space for rk/newmark variables in PML
    if(param_->TIME_SCHEME == TimeSchemeOption::NEWMARK) {
        pml_time_coef = pool_.addDevice<Real>("AcousticSolver/pml_time_coef", nspec_abs, 3, NDIM, N);
        pml_M_rhs = pool_.addDevice<Real>("AcousticSolver/pml_M_rhs", nspec_abs, NDIM, N);
        pml_M = pool_.addDevice<Real>("AcousticSolver/pml_M", nspec_abs, NDIM, N);
        pml_N = pool_.addDevice<Real>("AcousticSolver/pml_N", nspec_abs, dim1, N);
        detail::fill(pml_time_coef, 0);
        detail::fill(pml_M_rhs, 0);
        detail::fill(pml_M, 0);
        detail::fill(pml_N, 0);
    }
    else {
        pml_time_coef = pool_.addDevice<Real>("AcousticSolver/pml_time_coef", nspec_abs, 1, NDIM, N);
        detail::fill(pml_time_coef, 0);

        // pml_M/pml_N are rk variables: y = [chi,dchi,att_ddchi,pml_M,pml_N], so the
        // PML block is the tail. pml_M/pml_N are rank 3 for the fluid (M_i and
        // N_i/N_{li}), not rank 4 as in the solid
        size_t offset = rk_ptr->n - rk_npml_();
        Real *y_ptr = rk_ptr->y.data_handle() + offset;
        Real *yrhs_ptr = rk_ptr->y_rhs.data_handle() + offset;

        pml_M = View(y_ptr, nspec_abs, NDIM, N);
        pml_N = View(y_ptr + pml_M.size(), nspec_abs, dim1, N);
        pml_M_rhs = View(yrhs_ptr, nspec_abs, NDIM, N);
        pml_N_rhs = View(yrhs_ptr + pml_M_rhs.size(), nspec_abs, dim1, N);
    }

    // temporary host arrays
    std::vector<Real> pml_bak_vec, pml_spatial_vec;
    pml_spatial_vec.resize(nspec_abs * NDIM * 2 * NGLLEM, (Real)0.0);
    View<Real,4> pml_spatial(pml_spatial_vec.data(), nspec_abs, NDIM, 2, NGLLEM);
    View<Real,4> pml_bak;
    if(param_->TIME_SCHEME == TimeSchemeOption::NEWMARK) {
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

        if(param_->TIME_SCHEME == TimeSchemeOption::NEWMARK) {
            get_pml_conv_coefs(
                iel_abs,*mat_db_,dt_,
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
            sizeof(Real) * dim1 * NGLLEM
        );
        std::memcpy(
            &h_Rtrans(ispec_abs,0,0),
            &mat_db_->Rtrans(iel_abs,0,0),
            sizeof(Real) * dim2 * NGLLEM
        );
    }

    // copy to device
    detail::deep_copy2D(Rtrans, h_Rtrans);
    detail::deep_copy2D(Rsum, h_Rsum);
    detail::deep_copy2D(pml_time_coef, pml_bak);
}

/**
 * @brief prepare arrays for fluid attenuation: the memory variables g^p and the
 *        convolution coefficients. Fluid counterpart of ElasticSolver::prepare_att_arrays.
 *
 * The memory variables are NODAL, shape(NSLS,ndof), not element-wise like the
 * solid's att_eps. CPML.pdf (7.11)-(7.12) define
 *
 *     g^p(t) = e^{-w_p t} H(t) * ddchi(t),    d g^p/dt = -w_p g^p + ddchi,
 *
 * with the relaxed compliance J_R deliberately left OUTSIDE the definition. That
 * is what makes them nodal: the driving term is ddchi alone with unit
 * coefficient, w_p is a global constant for a constant-Q model, and the discrete
 * ddchi lives in the same C^0 space as chi -- so g^p is continuous and needs one
 * scalar per dof per mechanism. Every material property is relegated to weighted
 * mass matrices assembled once at setup. Had the variable been rescaled as
 * J_R a_p w_p g^p its driving term would carry the discontinuous J_R(x), forcing
 * an element-wise (L^2) quantity stored at every quadrature point and update
 * coefficients that are spatially varying fields rather than scalars.
 *
 * Layout is (NSLS,ndof), dof innermost. This matches every other per-point array
 * in the solver and is what the device wants: one thread per dof reads
 * att_ddchi(p,idof) with consecutive threads hitting consecutive addresses, so
 * the p-loop is NSLS separate fully coalesced streams. The transpose (ndof,NSLS)
 * would make each thread's NSLS values contiguous but scatter the threads by a
 * stride of NSLS, which is the wrong trade on GPU.
 *
 * @warning Nothing consumes this state yet -- no acoustic kernel reads
 *          att_ddchi, scale_kappa or Dfactor_k, so a fluid run with ATTENUATION
 *          on propagates elastically. The weak form (7.13) still has to be
 *          wired into compute_forces.
 */
void AcousticSolver::prepare_att_arrays()
{
    const int NSLS = mat_fluid_->nsls_att;

    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : constants::NGLLEM;

    if(param_->TIME_SCHEME == TimeSchemeOption::RK) {
        // g^p is an rk variable: y = [chi,dchi,att_ddchi,pml_M,pml_N], so it
        // sits between [chi,dchi] and the PML block, with d(g^p)/dt in the
        // matching slot of y_rhs -- the pairing pml_M/pml_M_rhs also uses.
        size_t offset = rk_ptr->n - rk_npml_() - rk_natt_();
        att_ddchi     = View(rk_ptr->y.data_handle() + offset, nspec, NSLS, N);
        att_ddchi_rhs = View(rk_ptr->y_rhs.data_handle() + offset, nspec, NSLS, N);
    }
    else {
        att_ddchi = pool_.addDevice<Real>("AcousticSolver/att_ddchi", nspec, NSLS, N);
        detail::fill(att_ddchi, 0);   // g^p(0) = 0, eq. (7.12)

        // chi..n, saved by newmark_update(0) before ddchi becomes the force
        // accumulator. Only the Newmark recurrence (7.15) needs it: under RK the
        // g^p are state inside y and the integrator supplies their history.
        ddchi_prev = pool_.addDevice<Real>("AcousticSolver/ddchi_prev", ndof);
        detail::fill(ddchi_prev, 0);
    }

    // Per mechanism coefficients, shape(NSLS,3), meaning set by the time scheme --
    // the same split ElasticSolver uses:
    //   newmark: (alpha_p, beta~_p, gamma~_p), the analytic recurrence (7.16). c2
    //            also folds into the mass matrix, which is why a host mirror is kept.
    //   rk:      column 0 holds w_p itself. The integrator owns g^p, so all the
    //            kernels need is the relaxation rate of the ODE (7.12).
    mem_coef = pool_.addDevice<Real>("AcousticSolver/mem_coef", NSLS, 3);
    h_mem_coef = pool_.addHost<Real>("AcousticSolver/h_mem_coef", NSLS, 3);
    detail::fill(mem_coef, 0);
    for(int p = 0; p < NSLS; p ++) {
        for(int c = 0; c < 3; c ++) h_mem_coef(p,c) = (Real)0.;
    }

    if(mat_db_ != nullptr && mat_db_->HAS_ATT) {
        if(param_->TIME_SCHEME == TimeSchemeOption::RK) {
            for(int p = 0; p < NSLS; p ++) {
                h_mem_coef(p,0) = mat_fluid_->w_sls[p];
            }
        }
        else {
            compute_visco_conv_coefs(NSLS, mat_fluid_->w_sls.data(), dt_,
                                     h_mem_coef.data_handle());
        }
        detail::deep_copy(mem_coef, h_mem_coef);
    }
}

} // namespace WaveSem3D
