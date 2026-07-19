#include "solver/heat/HeatSolver.hpp"
#include "tensor.hpp"
#include "share/gpu/gpu.hpp"
#include "solver/utils/PhysicsHalo.hpp"

namespace WaveSem3D
{

SpMatOpHeat::SpMatOpHeat(const Mesh &mesh, const MaterialDatabase &db)
{
    mesh_ = &mesh;
    db_ = &db;

    dm_ = DataManager(gpu::GPU_MODE ? detail::MemorySpace::Device : detail::MemorySpace::Host);
}

void SpMatOpHeat::initialize(Real dt, View<const Real,1> rmass, std::unique_ptr<PhysicsHalo> halo) {
    rmass_ = rmass;
    // initialize the mass matrix for heat equation

    // get inv_count
    std::vector<Real>  temp(mesh_->ndof, 1);
    View<Real,1> h_inv_count(temp.data(), mesh_->ndof);
    mesh_->synchronize(temp.data(),1);

    // set inv_count_ for parallel_dot
    for(int i=0;i<mesh_->ndof;i++) {
        h_inv_count(i) = 1.0 / h_inv_count(i);
    }

    // set inv_count_ for parallel_dot
    inv_count_ = dm_.add<Real>("SpMatOpHeat/inv_count", mesh_->ndof);

    // copy to device if needed
    detail::deep_copy(inv_count_, h_inv_count);

    // set value
    dt_ = dt;

    // set halo for heat equation
    halo_ptr = std::move(halo);

    // this is symmetric, so set is_symmetric_ to true
    is_symmetric_ = true;
}

void HeatSolver::build(const Mesh *mesh_in, const MaterialDatabase *matdb_in, const SolverConfig &param_in)
{
    mesh_ = mesh_in;
    mat_db_ = matdb_in;
    param = param_in;

    // copy variables from mesh
    nelmnts = mesh_->nelmnts;
    ndof = mesh_->ndof;
    conn = mesh_->d_conn;

    // build data manager for host/device transfer
    dm_ = DataManager(gpu::GPU_MODE ? detail::MemorySpace::Device : detail::MemorySpace::Host);

    // build halo for heat equation
    halo_ptr_ = std::make_unique<PhysicsHalo>();
    halo_ptr_->build(
        1, // ndim
        mesh_->num_nbrs,
        nullptr, // ig2local is not needed for heat equation
        mesh_->nbr_ranks.data(),
        mesh_->nbr_ptr.data(),
        mesh_->nbr_indices.data()
    );

    // build sparse matrix operator for heat equation
    spmat_ptr_ = std::make_unique<SpMatOpHeat>(*mesh_, *mat_db_);
}


void HeatSolver::
initialize_mass_matrix_() {
    // initialize the mass matrix for heat equation
    rmass_ = dm_.add<Real>("HeatSolver/rmass", ndof);


}

} // namespace WaveSem3D