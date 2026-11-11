#include "solver/ASI/ASI.hpp"
#include "share/io/IO.hpp"
#include "solver/utils/memory_variables.hpp"
#include <cmath>

namespace WaveSem3D
{

void ASISolver::build(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in
)
{
    // assign pointers
    mesh_ = mesh_in;
    mat_db_ = matdb_in;

    // build fluid solver
    acsol = std::make_unique<AcousticSolver>();
    acsol->build(mesh_, mat_db_, param_in);

    // build solid solver
    elsol = std::make_unique<ElasticSolver>();
    elsol->build(mesh_, mat_db_, param_in);
    param_ = &param_in;
    dt_ = elsol->dt_;
}

ASISolver::ASISolver(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in)
{
    this->build(mesh_in, matdb_in, param_in);
}


/**
 * @brief check input parameters, including CFL and maximum frequencies
 * 
 */
void ASISolver::check_simu_parameters()
{
    // first get mesh resolution
    Real dmax,dmin;
    Real elsize_min,elsize_max;
    mesh_->check_distance(dmin,dmax);
    mesh_->check_elemsize(elsize_min,elsize_max);

    // get min velocity in the mesh, for fluid
    Real vmin,vmax;
    Real vmin_fl, vmax_fl;
    if(mat_db_->check_material_exists(MaterialType::FLUID) == false){
        vmax_fl = 0.0;
        vmin_fl = std::numeric_limits<Real>::max();
    }
    else {
        const auto mat_fluid_ = dynamic_cast<const MaterialFluid*>(mat_db_->get(MaterialType::FLUID));
        auto info = mat_fluid_->get_info(false);
        vmax_fl = info["max_vp"];
        vmin_fl = info["min_vp"];
    }

    // get min velocity in the mesh, for solid
    Real vmin_so, vmax_so;
    if(mat_db_->check_material_exists(MaterialType::SOLID) == false){
        vmax_so = 0.0;
        vmin_so = std::numeric_limits<Real>::max();
    }
    else {
        const auto mat_solid_ = dynamic_cast<const MaterialSolid*>(mat_db_->get(MaterialType::SOLID));
        auto info_so = mat_solid_->get_info(false);
        vmax_so = info_so["max_vp"];
        vmin_so = info_so["min_vs"];
    }

    // get overall min/max velocity
    vmin = std::min(vmin_fl, vmin_so);
    vmax = std::max(vmax_fl, vmax_so);

    // get scale factors
    const auto SCALE_MODULUS = mat_db_->SCALE_MODULUS;
    const auto SCALE_RHO = mat_db_->SCALE_RHO;
    const SolverConfig &param = *param_;


    int myrank = mpi::rank();
    if(myrank == 0){
        // print simulation informations (CFL, max frequency)
        printf("\nAcoustic + (visco)Elastic Simulation Parameters Check:\n");
        printf("----------------------------\n");

        // print dt/nt/t0 in physical unit
        double scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
        printf("Time step dt = %g\n",dt_ * scale_t);
        printf("No. of time steps nt = %d\n",param.nt);
        printf("Start time t0 = %g\n",t0_ * scale_t);

        // compute CFL
        double cflcoef = vmax * dt_ / dmin;
        printf("CFL  = %g\n", cflcoef);

        // compute the minimum period resolved
        using constants::NGLLX;
        double avg_size = elsize_max / (NGLLX - 1);
        double pmax = avg_size / vmin * 5;
        double maxf = 1. / pmax;
        maxf /= scale_t;
        printf("Maximum Frequency Resolved %g\n",maxf);
    }

    mpi::barrier_all();
}

/**
 * @brief initialize the ASI solver, including acoustic and elastic solvers
 */
void ASISolver::initialize()
{
    // initialize acoustic and elastic solvers
    // the sub-solvers read their own copy
    acsol->SIMU_TYPE = SIMU_TYPE;
    elsol->SIMU_TYPE = SIMU_TYPE;
    acsol->initialize();
    elsol->initialize();

    // load constants
    using namespace constants;

    // get coupling surfaces and find nfaces_pml  
    auto &coupl = mesh_->coupling_surfaces.at(IO::FLUID_SOLID);
    nfaces_pml = 0;
    std::vector<int> face2pml_vec(coupl.nfaces,-1);  
    auto h_face2pml = View(face2pml_vec.data(), coupl.nfaces);
    // is_abs also marks a sponge layer, which has no PML profile (pml_beta) and
    // needs no coupling memory: the sponge taper alone damps both sides
    for(int iface = 0; iface < coupl.nfaces; iface ++){
        int ielem1 = coupl.face_ielem1(iface);
        if(mesh_->ENABLE_PML && mesh_->is_abs[ielem1]){
            h_face2pml(iface) = nfaces_pml;
            nfaces_pml += 1;
        }
    }

    // allocate the coupling memory variables xi (acoustic side) and zeta (elastic
    // side). Newmark owns them outright and needs the previous-step sources
    // pml_prev_ac/pml_prev_el; RK instead maps them onto its own state vector
    // y = [pml_coupl_xi, pml_coupl_zeta] and only needs the rhs slices.
    if(param_->TIME_SCHEME == TimeSchemeOption::NEWMARK) {
        pml_coupl_xi = pool_.addDevice<Real>("pml_couple_xi", nfaces_pml, NDIM, NDIM, NGLLSF);
        pml_prev_ac = pool_.addDevice<Real>("pml_prev_ac", nfaces_pml, NGLLSF);
        detail::fill(pml_prev_ac, 0.0);
        detail::fill(pml_coupl_xi, 0.0);

        pml_coupl_zeta = pool_.addDevice<Real>("pml_coupl_zeta", nfaces_pml, NDIM, NGLLSF);
        pml_prev_el = pool_.addDevice<Real>("pml_prev_el", nfaces_pml, NDIM, NGLLSF);
        detail::fill(pml_prev_el, 0.0);
        detail::fill(pml_coupl_zeta, 0.0);
    }
    else {
        const size_t nxi = (size_t)nfaces_pml * NDIM * NDIM * NGLLSF;
        const size_t nzeta = (size_t)nfaces_pml * NDIM * NGLLSF;
        rk_ptr = std::make_unique<RKTimeScheme>(nxi + nzeta);
        rk_ptr->get_coefs();

        Real *y = rk_ptr->y.data_handle();
        Real *y_rhs = rk_ptr->y_rhs.data_handle();
        pml_coupl_xi = View(y, nfaces_pml, NDIM, NDIM, NGLLSF);
        pml_coupl_zeta = View(y + nxi, nfaces_pml, NDIM, NGLLSF);
        pml_coupl_xi_rhs = View(y_rhs, nfaces_pml, NDIM, NDIM, NGLLSF);
        pml_coupl_zeta_rhs = View(y_rhs + nxi, nfaces_pml, NDIM, NGLLSF);
    }

    // allocate memory for face2pml and coefs_coupl
    face2pml = pool_.addDevice<int>("face2pml", coupl.nfaces);
    detail::deep_copy(face2pml, h_face2pml);

    // device copy of the mesh global->absorbing element map, used by the coupling
    // kernels to index Rsum/Rtrans (which are nelmnts_abs-sized) in the PML branch
    d_g2abs_map = pool_.addDevice<int>("g2abs_map", mesh_->nelmnts);
    detail::deep_copy(d_g2abs_map,
        View<const int,1>(mesh_->g2abs_map.data(), mesh_->nelmnts));

    // setup PML variables for ASI
    this ->setup_coupling_pml();

    // record for the interface state, once the arrays above exist
    this -> open_checkpoint_();
}

void ASISolver::setup_coupling_pml()
{
    using namespace constants;
    std::vector<Real> pml_bak_vec;
    View<Real,4> pml_bak;
    const SolverConfig &param = *param_;
    bool is_rk = param.TIME_SCHEME == TimeSchemeOption::RK;
    if(!is_rk) {
        pml_bak_vec.resize(nfaces_pml * 3 * NDIM * NGLLSF, (Real)0.0);
        
        pml_bak = View(pml_bak_vec.data(), nfaces_pml, 3, NDIM, NGLLSF);
    }
    else {
        pml_bak_vec.resize(nfaces_pml * NDIM * NGLLSF, (Real)0.0);
        pml_bak = View(pml_bak_vec.data(), nfaces_pml, 1, NDIM, NGLLSF);
    }

    // Build per-face recurrence coefficients from ONE side of each coupling face.
    // The memory variable decays with that side's PML rate, so the acoustic-side
    // term (ac2el, tracking chi_ddot) uses face_ielem1/gll_nodes1, while the
    // elastic-side term (el2ac, tracking the solid displacement u) must use
    // face_ielem2/gll_nodes2. With per-material vpmax the two sides' pml_beta
    // differ, so this side choice matters.
    auto &coupl = mesh_->coupling_surfaces.at(IO::FLUID_SOLID);
    auto build_side = [&](View<const int,1> face_ielem, View<const int,2> gll_nodes,
                          const char *name) {
        std::fill(pml_bak_vec.begin(), pml_bak_vec.end(), (Real)0.0);
        int n = 0;
        for(int iface = 0; iface < coupl.nfaces; iface ++) {
            // gate on side-1 so n stays aligned with face2pml/nfaces_pml
            if(!(mesh_->ENABLE_PML && mesh_->is_abs[coupl.face_ielem1(iface)])) continue;
            int ielem = face_ielem(iface);
            int iel_abs = mesh_->g2abs_map[ielem];
            if(iel_abs < 0) { n += 1; continue; } // side element not in PML: leave zeros

            Real temp[3][NDIM][NGLLEM];
            if(!is_rk) {
                get_pml_conv_coefs(iel_abs, *mat_db_, dt_, &temp[0][0][0]);
                for(int igll2 = 0; igll2 < NGLLSF; igll2 ++) {
                    int igll3 = gll_nodes(iface,igll2);
                    for(int idim = 0; idim < NDIM; idim ++) {
                        pml_bak(n,0,idim,igll2) = temp[0][idim][igll3];
                        pml_bak(n,1,idim,igll2) = temp[1][idim][igll3];
                        pml_bak(n,2,idim,igll2) = temp[2][idim][igll3];
                    }
                }
            }
            else {
                for(int igll2 = 0; igll2 < NGLLSF; igll2 ++) {
                    int igll3 = gll_nodes(iface,igll2);
                    for(int idim = 0; idim < NDIM; idim ++) {
                        pml_bak(n,0,idim,igll2) = mat_db_->pml_beta(iel_abs,idim,igll3);
                    }
                }
            }
            n += 1;
        }
        auto dev = pool_.addDevice<Real>(name, nfaces_pml, pml_bak.extent(1), NDIM, NGLLSF);
        detail::deep_copy(dev, pml_bak);
        return dev;
    };

    // acoustic side (ac2el) and elastic side (el2ac)
    coefs_coupl_ac = build_side(coupl.face_ielem1, coupl.gll_nodes1, "coefs_coupl_ac");
    coefs_coupl_el = build_side(coupl.face_ielem2, coupl.gll_nodes2, "coefs_coupl_el");
}

} // namespace WaveSem3D