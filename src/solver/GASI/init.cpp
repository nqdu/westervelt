#include "solver/GASI/GASI.hpp"

#include "kernels/gravity.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"

#include <fmt/core.h>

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
    // mechanical sub-solvers (unchanged): fluid chi and solid s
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

    // auxiliary fluid vector field w (rho s = grad(chi) + w). The shared
    // NewmarkTimeScheme owns w as its displacement u, w_dot its velocity v and
    // w_ddot its acceleration a; the flat (ndof_ac*NDIM) arrays are aliased to
    // (ndof_ac,NDIM) views for the coupling kernels. w_rhs is the per-step force
    // scratch and w_massinv the lumped mass inverse.
    const int ndof_ac = acsol->ndof;
    w_nk = std::make_unique<NewmarkTimeScheme>();
    w_nk->init(static_cast<size_t>(ndof_ac) * constants::NDIM);
    w      = View<Real,2>(w_nk->u.data_handle(), ndof_ac, constants::NDIM);
    w_dot  = View<Real,2>(w_nk->v.data_handle(), ndof_ac, constants::NDIM);
    w_ddot = View<Real,2>(w_nk->a.data_handle(), ndof_ac, constants::NDIM);

    w_rhs     = pool_.addDevice<Real>("GASI/w_rhs",     ndof_ac, constants::NDIM);
    w_massinv = pool_.addDevice<Real>("GASI/w_massinv", ndof_ac, constants::NDIM);
    grad_chi_ = pool_.addDevice<Real>("GASI/grad_chi",  acsol->nspec, constants::NDIM, N);
    v_src_    = pool_.addDevice<Real>("GASI/poisson_v", mesh_->nelmnts, constants::NDIM, N);
    detail::fill(v_src_, 0.0);
    detail::fill(w_rhs, 0.0);
    detail::fill(w_massinv, 0.0);

    // lumped mass of the auxiliary field (diagonal of int psi psi over the
    // fluid), assembled locally and summed on shared dofs with the acoustic
    // halo; its inverse multiplies the auxiliary force each step
    {
        const Real* wg = libgll::wgll_elem.data();
        const int fo = mesh_->material_batches[static_cast<int>(MaterialType::FLUID)].start_index;
        // h_conn, not conn: this is a host loop and conn is device memory under
        // GPU_MODE. mesh_->jacodet is host in both modes.
        std::vector<Real> hm(static_cast<size_t>(ndof_ac), 0.0);
        for(int fs = 0; fs < acsol->nspec; ++fs) {
            const int ie = fo + fs;
            for(int q = 0; q < constants::NGLLEM; ++q) {
                hm[acsol->h_conn(fs,q)] += mesh_->jacodet(ie,q) * wg[q];
            }
        }
        // The acoustic halo, not Mesh::synchronize(): hm is indexed by ACOUSTIC
        // dof while the mesh gather uses mesh-level node numbering, so the two
        // are not interchangeable. Under GPU_MODE the halo packs on the device,
        // so the host buffer is staged through device memory for the exchange.
        if(acsol->halo_ptr) {
            if(gpu::GPU_MODE) {
                auto d_tmp = pool_.addDevice<Real>("GASI/w_mass_tmp", ndof_ac, 1);
                View<const Real,2> h_in(hm.data(), ndof_ac, 1);
                detail::deep_copy(d_tmp, h_in);
                acsol->halo_ptr->sync_data(d_tmp);
                View<Real,2> h_out(hm.data(), ndof_ac, 1);
                detail::deep_copy(h_out,
                    View<const Real,2>(d_tmp.data_handle(), ndof_ac, 1));
                pool_.eraseDevice("GASI/w_mass_tmp");
            }
            else {
                View<Real,2> hm2(hm.data(), ndof_ac, 1);
                acsol->halo_ptr->sync_data(hm2);
            }
        }
        else {
            mesh_->synchronize(hm.data(), 1);
        }

        std::vector<Real> hmv(static_cast<size_t>(ndof_ac) * constants::NDIM);
        for(int d = 0; d < ndof_ac; ++d) {
            const Real inv = (hm[d] > 0.0) ? 1.0 / hm[d] : 0.0;
            for(int i = 0; i < constants::NDIM; ++i) hmv[static_cast<size_t>(d)*constants::NDIM + i] = inv;
        }
        View<Real,2> vm(hmv.data(), ndof_ac, constants::NDIM);
        // deep_copy, NOT deep_copy2D: the 2-D path assumes the device row is
        // padded to alignUp(row_bytes), which is only true for element-sized
        // arrays (NGLL3PAD*sizeof(Real) == alignUp(NGLLEM*sizeof(Real))). This
        // is dof-sized and packed on both sides, so the 2-D path would stride
        // 128 bytes through 12-byte rows.
        detail::deep_copy(w_massinv, View<const Real,2>(vm.data_handle(),
                                                        ndof_ac, constants::NDIM));
    }

    // vector halo for w_rhs: its per-step force has to be summed on dofs shared
    // between ranks, exactly like the acoustic and elastic forces are
    w_halo_ = std::make_unique<PhysicsHalo>();
    w_halo_->build(constants::NDIM, mesh_->num_nbrs,
                   acsol->h_dof_lookup.data_handle(),
                   mesh_->nbr_ranks.data(),
                   mesh_->nbr_ptr.data(),
                   mesh_->nbr_indices.data());

    // w is this solver's own state, so it needs its own checkpoint
    this->open_state_();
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
