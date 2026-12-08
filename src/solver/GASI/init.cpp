#include "solver/GASI/GASI.hpp"

#include "kernels/gravity.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"

#include "database/material.hpp"

#include <cmath>
#include <vector>

namespace WaveSem3D
{

void GASISolver::build(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in)
{
    mesh_ = mesh_in;
    mat_db_ = matdb_in;

    acsol = std::make_unique<AcousticSolver>();
    acsol->build(mesh_, mat_db_, param_in);

    elsol = std::make_unique<ElasticSolver>();
    elsol->build(mesh_, mat_db_, param_in);
    param_ = &param_in;
    dt_ = elsol->dt_;

    gravsol = std::make_unique<GravitySolver>();
    gravsol->build(mesh_, mat_db_, param_in);
}

GASISolver::GASISolver(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in)
{
    this->build(mesh_in, matdb_in, param_in);
}

void GASISolver::initialize()
{
    if(gpu::GPU_MODE && gpu::backend() == gpu::Backend::Metal) {
        mpi::abort("GASISolver: not supported on the Metal GPU backend (gravity "
                   "kernels and Krylov solves); run without --gpu_mode\n");
    }
    // the fluid-solid coupling carries no PML memory variables here (time_evolution
    // passes empty face2pml/Rsum/Rtrans to the coupling kernels)
    if(mesh_->ENABLE_PML) {
        mpi::abort("GASISolver: the mesh has a PML, but GASI has no PML coupling at the "
                   "fluid-solid interface. Re-mesh with abc_type \"None\" or \"Sponge\"\n");
    }

    // mechanical sub-solvers (unchanged): fluid chi and solid s
    // the sub-solvers read their own copy
    acsol->SIMU_TYPE = SIMU_TYPE;
    elsol->SIMU_TYPE = SIMU_TYPE;
    acsol->initialize();
    elsol->initialize();

    // gravity: assemble the Poisson operator, then load the reference field
    // produced by the separate stage (xfwd_grav0)
    gravsol->initialize();
    if(gravsol->enabled()) {
        gravsol->read_reference(gravsol->reference_file());
    }

    int N = constants::NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    // dynamic potential gradient and element-wise grad(p0)
    grad_phi_ = pool_.addDevice<Real>("GASI/grad_phi", mesh_->nelmnts, constants::NDIM, N);
    grad_p0_  = pool_.addDevice<Real>("GASI/grad_p0",  mesh_->nelmnts, constants::NDIM, N);
    detail::fill(grad_phi_, 0.0);
    detail::fill(grad_p0_, 0.0);

    if(gravsol->enabled()) {
        kernels::compute_scalar_gradient(
            gravsol->pressure(), mesh_->d_conn, mesh_->d_jacomat,
            mesh_->d_is_inf_elem, grad_p0_,
            0, mesh_->nelmnts, gpu::GPU_MODE);
    }

    // auxiliary fluid vector field u (rho s = grad(chi) + u), ELEMENT-LOCAL:
    // Eq. (85) has no spatial derivative of u, so every fluid GLL point of every
    // element carries its own value and the update needs no assembly, no mass
    // matrix and no halo. The shared NewmarkTimeScheme owns u as its
    // displacement, w_dot its velocity and w_ddot its acceleration; the flat
    // arrays are aliased to the (nspec_ac,NDIM,N) layout of fluid_q_.
    const int nspec_ac = acsol->nspec;
    w_nk = std::make_unique<NewmarkTimeScheme>();
    w_nk->init(static_cast<size_t>(nspec_ac) * constants::NDIM * N);
    w      = View<Real,3>(w_nk->u.data_handle(), nspec_ac, constants::NDIM, N);
    w_dot  = View<Real,3>(w_nk->v.data_handle(), nspec_ac, constants::NDIM, N);
    w_ddot = View<Real,3>(w_nk->a.data_handle(), nspec_ac, constants::NDIM, N);

    fluid_q_ = pool_.addDevice<Real>("GASI/fluid_q", nspec_ac, constants::NDIM, N);
    kg_      = pool_.addDevice<Real>("GASI/kg",      nspec_ac, constants::NDIM, N);
    A_       = pool_.addDevice<Real>("GASI/A",       nspec_ac, constants::NDIM, N);
    detail::fill(fluid_q_, 0.0);
    detail::fill(kg_, 0.0);
    detail::fill(A_, 0.0);

    if(gravsol->enabled()) {
        this->check_fluid_model_();
        this->setup_fluid_gravity_();
    }

    if(SIMU_TYPE == 'A' && gravsol->enabled()) {
        if(gpu::GPU_MODE) {
            mpi::abort("GASISolver: the adjoint with gravity runs on the CPU only so far\n");
        }
        const auto *mf = dynamic_cast<const MaterialFluid*>(mat_db_->get(MaterialType::FLUID));
        if(mf != nullptr && mf->ATTENUATION) {
            mpi::abort("GASISolver: the adjoint with gravity has no attenuating fluid yet\n");
        }
        zero_aux_ = pool_.addDevice<Real>("GASI/zero_aux", nspec_ac, constants::NDIM, N);
        detail::fill(zero_aux_, 0.0);
        this->read_adjoint_pressure_();
    }

    // w is this solver's own state, so it needs its own checkpoint; the adjoint
    // run reads nothing (its field starts from rest)
    if(SIMU_TYPE != 'A') this->open_state_();
}

/**
 * @brief reject the fluid models the Eulerian-pressure potential cannot take yet
 *
 * With chi_ddot = -p_E (Elasto_Gravity.pdf Eq. 59), chi jumps by
 * [chi_ddot] = [rho_F] g_n d across a fluid density interface (Eq. 65), and a
 * fluid surface on the vacuum has p = 0, i.e. chi_ddot = q.g rather than
 * chi = 0. Both need duplicated chi traces and the interface mass blocks of
 * Eqs. (89), (137), which are not implemented: a continuous chi would impose
 * the wrong interface law there without any error. So both are refused here.
 *
 * Both tests are nodal and therefore see every partition: per mesh node, the
 * sum and count of the fluid density over the fluid elements that touch it,
 * and whether a fluid and a vacuum element touch it, assembled across ranks.
 */
void GASISolver::check_fluid_model_() const
{
    using namespace constants;
    const auto &fb = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)];
    const auto &gb = mesh_->material_batches[static_cast<int>(MaterialType::GRAVITY)];
    const int fo = fb.start_index;
    const int nspec_ac = acsol->nspec;
    const int ngrav = gb.cnt_reg_mpi + gb.cnt_pml_mpi + gb.cnt_reg_inner + gb.cnt_pml_inner;

    const auto *mf = dynamic_cast<const MaterialFluid*>(mat_db_->get(MaterialType::FLUID));
    if(nspec_ac > 0 && mf == nullptr) {
        mpi::abort("GASISolver: the fluid elements have no fluid material\n");
    }

    // per node: [sum rho, count, touches fluid, touches vacuum]
    const int ndof = mesh_->ndof;
    std::vector<Real> acc(static_cast<size_t>(ndof) * 4, 0.0);
    for(int fs = 0; fs < nspec_ac; ++fs) {
        for(int q = 0; q < NGLLEM; ++q) {
            const int n = mesh_->conn(fo + fs, q);
            acc[4*n + 0] += mf->xrho(fs, q);
            acc[4*n + 1] += 1.0;
            acc[4*n + 2] = 1.0;
        }
    }
    for(int e = gb.start_index; e < gb.start_index + ngrav; ++e) {
        for(int q = 0; q < NGLLEM; ++q) {
            acc[4*mesh_->conn(e, q) + 3] = 1.0;
        }
    }
    mesh_->synchronize(acc.data(), 4);

    int bad[2] = {0, 0};      // [density jump, fluid on the vacuum]
    Real worst = 0;
    for(int fs = 0; fs < nspec_ac; ++fs) {
        for(int q = 0; q < NGLLEM; ++q) {
            const int n = mesh_->conn(fo + fs, q);
            const Real mean = acc[4*n] / acc[4*n + 1];
            const Real rel = std::abs(mf->xrho(fs, q) - mean) / std::abs(mean);
            if(rel > worst) worst = rel;
        }
    }
    if(worst > 1.0e-5) bad[0] = 1;
    for(int n = 0; n < ndof; ++n) {
        if(acc[4*n + 2] > 0 && acc[4*n + 3] > 0) { bad[1] = 1; break; }
    }
    int bad_all[2] = {0, 0};
    mpi::max_all(bad, bad_all, 2);

    if(bad_all[0]) {
        mpi::abort("GASISolver: the fluid density jumps between fluid elements. With the "
                   "Eulerian-pressure potential (Elasto_Gravity.pdf Eq. 65) chi is "
                   "discontinuous there and needs duplicated traces with an interface "
                   "mass, which is not implemented. Use a fluid density that is "
                   "continuous across element faces.\n");
    }
    if(bad_all[1]) {
        mpi::abort("GASISolver: a fluid element touches the vacuum. A fluid free surface "
                   "needs p = 0, i.e. chi_ddot = q.g (Elasto_Gravity.pdf Eq. 59), which "
                   "is not implemented. Cover the fluid with solid.\n");
    }
}

/**
 * @brief fluid coefficients kg_ = kappa^-1 g, A_ = grad(ln rho) - rho kg_
 *        (Eqs. 84-85), and the scratch for the fluid receivers
 */
void GASISolver::setup_fluid_gravity_()
{
    using namespace constants;
    const int fo = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)].start_index;
    const int nspec_ac = acsol->nspec;

    if(nspec_ac > 0) {
        const auto *mf = dynamic_cast<const MaterialFluid*>(mat_db_->get(MaterialType::FLUID));
        // host arrays packed to NGLLEM; the device copies are padded
        std::vector<Real> hk(static_cast<size_t>(nspec_ac) * NDIM * NGLLEM);
        std::vector<Real> ha(hk.size());
        View<Real,3> h_kg(hk.data(), nspec_ac, NDIM, NGLLEM);
        View<Real,3> h_A(ha.data(), nspec_ac, NDIM, NGLLEM);
        kernels::gasi_fluid_coefficients(mf->xrho, mf->xkappa, gravsol->h_g_node,
                                         mesh_->conn, mesh_->jacomat, h_kg, h_A,
                                         fo, nspec_ac);
        if(gpu::GPU_MODE) {
            detail::deep_copy2D(kg_, h_kg);
            detail::deep_copy2D(A_, h_A);
        }
        else {
            detail::deep_copy(kg_, h_kg);
            detail::deep_copy(A_, h_A);
        }
    }

    // fluid receivers: the acoustic receivers record -chi_ddot = p_E and
    // rho^-1 grad(chi); compute_seismograms() adds q.g and u/rho to them
    if(acsol->nrecvs > 0 && param_->NT_SEISMO > 0) {
        const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : NGLLEM;
        const int nt_seismo = static_cast<int>(acsol->seismo_p.extent(0) > 0
                                               ? acsol->seismo_p.extent(0)
                                               : acsol->seismo_d.extent(0));
        if(param_->SAVE_SEISMO_PRESSURE) {
            obs_qg_  = pool_.addDevice<Real>("GASI/obs_qg", nspec_ac, 1, N);
            seis_qg_ = pool_.addDevice<Real>("GASI/seis_qg", nt_seismo, acsol->nrecvs, 1);
            detail::fill(obs_qg_, 0.0);
            detail::fill(seis_qg_, 0.0);
        }
        if(param_->SAVE_SEISMO_DISPL) {
            obs_urho_ = pool_.addDevice<Real>("GASI/obs_urho", nspec_ac, NDIM, N);
            seis_u_   = pool_.addDevice<Real>("GASI/seis_u", nt_seismo, acsol->nrecvs, NDIM);
            detail::fill(obs_urho_, 0.0);
            detail::fill(seis_u_, 0.0);
        }
        // the q.g field needs a destination even when only u/rho is recorded
        if(obs_qg_.size() == 0) {
            obs_qg_ = pool_.addDevice<Real>("GASI/obs_qg", nspec_ac, 1, N);
            detail::fill(obs_qg_, 0.0);
        }
    }
}

void GASISolver::check_simu_parameters()
{
    acsol->check_simu_parameters();
    elsol->check_simu_parameters();
}

void GASISolver::finalize()
{
    acsol->finalize();
    elsol->finalize();
}

} // namespace WaveSem3D
