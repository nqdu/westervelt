#include "solver/elastic/ElasticSolver.hpp"
#include "solver/utils/memory_variables.hpp"
#include "share/quadrature/libgll.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"

#include <fmt/format.h>

#include <set>
#include <utility>

namespace WaveSem3D {

/**
 * @brief size of the attenuation block inside the rk state vector, 0 without attenuation
 */
size_t ElasticSolver::rk_natt_() const
{
    using namespace constants;
    if(!mat_solid_->ATTENUATION) return 0;

    const int NST_COMP = (NDIM + 1) * NDIM / 2;
    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : NGLLEM;
    return (size_t)nspec * mat_solid_->nsls_att * NST_COMP * N;
}

/**
 * @brief size of the PML block (pml_M + pml_N) inside the rk state vector, 0 without PML
 */
size_t ElasticSolver::rk_npml_() const
{
    using namespace constants;
    if(!mesh_->ENABLE_PML) return 0;

    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : NGLLEM;
#ifndef WSEM_USE_CURVSYS
    return (size_t)nspec_abs * NDIM*NDIM * N * 2;
#else
    return (size_t)nspec_abs * NDIM*NDIM*(1+NDIM) * N;
#endif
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
    rmassinv = pool_.addDevice<Real>("ElasticSolver/rmassinv", ndof, NDIM);
    std::vector<Real> h_rmassinv_vec(ndof*NDIM, (Real)0.0);
    View<Real,2> h_rmassinv(h_rmassinv_vec.data(), ndof, NDIM);
    for(int i = 0; i < mesh_->ndof; i ++) {
        int inode = h_dof_lookup(i);
        if(inode < 0) continue;
        for(int idim = 0; idim < NDIM; idim ++) {
            h_rmassinv(inode,idim) = temp[i];
        }
    }
    detail::deep_copy(rmassinv, h_rmassinv);

    // Lumped mass at the injection interface, the diagonal of M^- in the
    // DT_Gamma - M^- Dw..Gamma load of CPML.pdf (8.14). Built from the same
    // rho * jacodet * wgll expression as the loop above, and keyed on the FACE so
    // apply_discontinuity_bc needs no material or quadrature lookup. Elastic
    // attenuation drives its memory variables from the strain, not the
    // acceleration, so unlike the fluid nothing extra folds into this mass.
    auto &bc = bc_ptr->discontinuity_bc;
    if(bc.nfaces > 0) {   // same guard apply_discontinuity_force() uses
        using constants::NGLLSF;
        const auto &bdry = *bc.bdry_ptr;

        std::vector<Real> h_mass_vec((size_t)bc.nfaces * NGLLSF, (Real)0.0);
        View<Real,2> h_mass(h_mass_vec.data(), bc.nfaces, NGLLSF);

        // ONE contribution per (element, node): M^- is a volume mass matrix but the
        // kernel loops over faces, so an element owning two or three faces of Gamma
        // (the box edges) would pay its mass twice or three times at the nodes they
        // share. Per element, NOT globally -- two different elements sharing an edge
        // node must both contribute, as the assembled M^- would. The traction term in
        // the same kernel is a real surface integral and stays per-face.
        // Exact when the negative region is convex at Gamma (extrapolation: false,
        // i.e. faces owned from inside the box), where every negative element touching
        // Gamma owns a face; see AcousticSolver::prepare_discontinuity_mass_.
        std::set<std::pair<int,int>> seen;

        for(int iface0 = 0; iface0 < bc.nfaces; iface0 ++) {
            const int iface = iface0 + bc.face_start;
            const int ielem = bdry.face_ielem(iface);
            const int ispec = ielem - elem_offset_;
            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++) {
                const int igll3 = bdry.gll_nodes(iface, igll2);
                if(!seen.insert({ielem, igll3}).second) continue;  // already paid

                h_mass(iface0, igll2) = mesh_->jacodet(ielem,igll3) * wgll_elem[igll3]
                                      * mat_solid_->xrho(ispec,igll3);
            }
        }

        mass_wd = pool_.addDevice<Real>("ElasticSolver/mass_wd", bc.nfaces, NGLLSF);
        detail::deep_copy(mass_wd, h_mass);
    }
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
    bool is_rk = (param_->TIME_SCHEME == TimeSchemeOption::RK);
    if(!is_rk) {
        nk_ptr = std::make_unique<NewmarkTimeScheme>(ndof*NDIM);

        // map displ/veloc/accel to newmark variables for easier update
        displ = View(nk_ptr->u.data_handle(),ndof, NDIM);
        veloc = View(nk_ptr->v.data_handle(),ndof, NDIM);
        accel = View(nk_ptr->a.data_handle(),ndof, NDIM);
    }
    else {
        // for RK method, the y = [u,v,strain_att,pml_M,pml_N]
        // and  y_rhs = [v,a,dstrain_att,dpml_M,dpml_N]
        size_t n = ndof * NDIM * 2; // displ and veloc 
        rk_ptr = std::make_unique<RKTimeScheme>(n + rk_natt_() + rk_npml_());

        // get rk coefs
        rk_ptr -> get_coefs();

        // map displ/veloc to rk variables for easier update
        displ = View(rk_ptr->y.data_handle(),ndof, NDIM);
        veloc = View(rk_ptr->y.data_handle() + ndof*NDIM, ndof, NDIM);
        accel = View(rk_ptr->y_rhs.data_handle() + ndof*NDIM, ndof, NDIM);

    }

    // allocate displ/accel veloc
    if(gpu::GPU_MODE) {
        h_accel = pool_.addHost<Real>("ElasticSolver/h_accel", ndof, NDIM);
        h_veloc = pool_.addHost<Real>("ElasticSolver/h_veloc", ndof, NDIM);
        h_displ = pool_.addHost<Real>("ElasticSolver/h_displ", ndof, NDIM);
    }
    else{
        h_accel = View(accel.data_handle(), ndof, NDIM);
        h_veloc = View(veloc.data_handle(), ndof, NDIM);
        h_displ = View(displ.data_handle(), ndof, NDIM);
    }
    detail::deep_copy(h_accel, accel);
    detail::deep_copy(h_veloc, veloc);
    detail::deep_copy(h_displ, displ);

    // strain
    strain = pool_.addDevice<Real>("ElasticSolver/strain", nspec, NST_COMP, N);
    detail::fill(strain,0);
    if(gpu::GPU_MODE) {
        h_strain = pool_.addHost<Real>("ElasticSolver/h_strain", nspec, NST_COMP, NGLLEM);
    }
    else {
        h_strain = View(strain.data_handle(), nspec, NST_COMP, N);
    }
    detail::deep_copy2D(h_strain, strain);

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
        // the sponge elements are sorted as regular ones (only PML elements form the
        // pml_mpi/pml_inner blocks, and nspec_abs counts those), so find them by is_abs
        for(int ispec = 0; ispec < nspec; ispec ++) {
            int ielem = ispec + elem_offset_;
            if(!mesh_->is_abs[ielem]) continue;
            int ielem_pml = mesh_->g2abs_map[ielem];
            // h_conn/sponge_taper are NGLLEM-wide; N is the padded device width
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
                int inode = h_conn(ispec,igll3);
                for(int i = 0; i < NDIM; i ++) {
                    h_mask(inode,i) = mat_db_->sponge_taper(ielem_pml,igll3);
                }
            }
        }
        mask_taper = pool_.addDevice<Real>("ElasticSolver/mask_taper", ndof, NDIM);
        detail::deep_copy(mask_taper, h_mask);
    }

    // prepare boundary condition arrays
    this -> prepare_boundary_conditions();

    // prepare seismogram arrays
    this -> prepare_seismograms();

    // compute mass matrix if required
    this-> compute_mass_matrix();
}

/**
 * @brief prepare arrays for PML, including transformation matrix and memory variables
 */
void ElasticSolver ::
prepare_pml_arrays()
{
    using namespace constants;
    // int myrank = mpi::rank();

    // no need to prepare PML arrays when the PML is not run
    if(SIMU_TYPE == 'C' && param_->SAVE_STATE != CheckpointOption::CKPOINTING) return;

    // time scheme
    const bool is_rk = param_->TIME_SCHEME == TimeSchemeOption::RK;

    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    //allocate space for Rtrans/Rsum in PML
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
    detail::fill(Rtrans, 0);
    detail::fill(Rsum, 0);

    // allocate space for rk/newmark variables in PML
    if(!is_rk) {
        pml_time_coef = pool_.addDevice<Real>("ElasticSolver/pml_time_coef", nspec_abs, 3, NDIM, N);
        pml_M_rhs = pool_.addDevice<Real>("ElasticSolver/pml_M_rhs", nspec_abs, NDIM, NDIM, N);
        pml_M = pool_.addDevice<Real>("ElasticSolver/pml_M", nspec_abs, NDIM, NDIM, N);
        pml_N = pool_.addDevice<Real>("ElasticSolver/pml_N", nspec_abs, NDIM, dim1, N);

        // previous step's du/dx, read back by the analytic recurrence in update_pml_N.
        // Newmark only: the RK path differentiates N instead (compute_N_rhs) and never
        // touches this, so it stays unallocated there -- an empty View is fine as an
        // argument since only the !is_rk branch ever indexes it.
        pml_grad = pool_.addDevice<Real>("ElasticSolver/pml_grad", nspec_abs, NDIM, NDIM, N);

        detail::fill(pml_time_coef, 0);
        detail::fill(pml_M_rhs, 0);
        detail::fill(pml_M, 0);
        detail::fill(pml_N, 0);
        detail::fill(pml_grad, (Real)0.0);
    }
    else {
        pml_time_coef = pool_.addDevice<Real>("ElasticSolver/pml_time_coef", nspec_abs, 1, NDIM, N);
        detail::fill(pml_time_coef, 0);

        // pml_M/pml_N are rk variables: y = [u,v,att,pml_M,pml_N], so the PML block
        // is the tail. Their time derivatives occupy the same slots of y_rhs.
        size_t offset = rk_ptr->n - rk_npml_();
        Real *y_ptr = rk_ptr->y.data_handle() + offset;
        Real *yrhs_ptr = rk_ptr->y_rhs.data_handle() + offset;

        pml_M = View(y_ptr, nspec_abs, NDIM, NDIM, N);
        pml_N = View(y_ptr + pml_M.size(), nspec_abs, NDIM, dim1, N);
        pml_M_rhs = View(yrhs_ptr, nspec_abs, NDIM, NDIM, N);
        pml_N_rhs = View(yrhs_ptr + pml_M_rhs.size(), nspec_abs, NDIM, dim1, N);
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

        if(!is_rk) {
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
    if(!is_rk) {
        detail::deep_copy2D(pml_time_coef, pml_bak);
    }
    else {
        detail::deep_copy2D(pml_time_coef, pml_bak);
    }
}

/**
 * @brief  prepare arrays for attenuation, including memory variables and convolution coefficients
 */
void ElasticSolver::
prepare_att_arrays()
{
    using namespace constants;
    const int NSLS = mat_solid_->nsls_att;
    const int NST_COMP = (NDIM + 1) * NDIM / 2;
    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }
    bool is_rk = (param_->TIME_SCHEME == TimeSchemeOption::RK);
    if(is_rk) {
        // prepare attenuation memory variables for RK method. att_eps is a slice of the
        // rk state vector y, and its time derivative occupies the matching slot of
        // y_rhs -- the same pairing pml_M/pml_M_rhs and pml_N/pml_N_rhs use.
        size_t offset = rk_ptr->n - rk_npml_() - rk_natt_();
        att_eps = View(rk_ptr->y.data_handle() + offset, nspec, NSLS, NST_COMP, N);
        att_eps_rhs = View(rk_ptr->y_rhs.data_handle() + offset, nspec, NSLS, NST_COMP, N);

        // allocate mem_coef
        mem_coef = pool_.addDevice<Real>("ElasticSolver/mem_coef", NSLS, 1); // = w_sls
    }
    else {
        att_eps = pool_.addDevice<Real>("ElasticSolver/att_eps", nspec, NSLS, NST_COMP, N);
        detail::fill(att_eps, 0);

        // no previous-strain buffer: att_eps holds b = att + (c1/c0)*strain, so the
        // recurrence closes on the current strain alone. Zero start stays correct
        // because the wavefield begins quiescent (s_0 = 0 => b_0 = 0).

        // allocate mem_coef
        mem_coef = pool_.addDevice<Real>("ElasticSolver/mem_coef", NSLS, 3); // = convolution coefficients for the memory variables
    }

    // allocate host buffers for mem_coef
    std::vector<Real> h_mem_coef_vec(NSLS * mem_coef.extent(1), (Real)0.0);
    auto h_mem_coef = View(h_mem_coef_vec.data(), NSLS, mem_coef.extent(1));
    if(!is_rk) {
        // the physical convolution coefficients (c0,c1,c2); c1 weights the previous
        // strain, c2 the current one. ViscoElastic derives the shift c1/c0 it needs
        // for the substituted variable b on the fly.
        compute_visco_conv_coefs(NSLS, mat_solid_->w_sls.data(), dt_, h_mem_coef_vec.data());
    }
    else {
        for(int isls = 0; isls < NSLS; isls ++) {
            h_mem_coef(isls,0) = mat_solid_->w_sls[isls];
        }
    }

    // copy to device
    detail::deep_copy(mem_coef, h_mem_coef);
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
    int nt_seis = param_->NT_SEISMO;

    // macros to reduce code repetition
    #define ALLOCATE_SEISMO(flag, var, dim3) \
        if(flag) { \
            var = pool_.addDevice<Real>("ElasticSolver/" #var, nt_seis, nrecvs, dim3); \
            detail::fill(var, 0); \
            if(gpu::GPU_MODE) { \
                h_##var = pool_.addHost<Real>("ElasticSolver/h_" #var, nt_seis, nrecvs, dim3); \
            } \
            else { \
                h_##var = View(var.data_handle(), nt_seis, nrecvs, dim3); \
            } \
            detail::deep_copy(h_##var, var); \
        }
    
    // allocate seismogram arrays
    ALLOCATE_SEISMO(param_->SAVE_SEISMO_DISPL, seismo_d, NDIM);
    ALLOCATE_SEISMO(param_->SAVE_SEISMO_ACCEL, seismo_a, NDIM);
    ALLOCATE_SEISMO(param_->SAVE_SEISMO_VELOC, seismo_v, NDIM);
    ALLOCATE_SEISMO(param_->SAVE_SEISMO_STRAIN, seismo_st, 6);

    // ADJOINT source time function
    if(SIMU_TYPE == 'A') {
        // one window of the adjoint sources, NT_STF + 2 samples, see stf_window()
        stf_adj = pool_.addDevice<Real>("ElasticSolver/stf_adj", nrecvs, NDIM, param_->NT_STF + 2);
        h_stf_adj_ = gpu_mode_ ? pool_.addHost<Real>("ElasticSolver/h_stf_adj", nrecvs, NDIM,
                                                     param_->NT_STF + 2)
                               : stf_adj;
    }

    #undef ALLOCATE_SEISMO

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

    // rk stage times assume gamma[0] = 0, see BCManager::read()
    int nstage = 1;
    if(param_->TIME_SCHEME == TimeSchemeOption::RK) {
        nstage = rk_ptr->nstages;
    }
    bc_ptr->initialize(
        *mesh_,*param_,static_cast<int>(MaterialType::SOLID),
        SIMU_TYPE,3,nullptr,nstage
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


} // namespace WaveSem3D