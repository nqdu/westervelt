#include "solver/heat/HeatSolver.hpp"
#include "tensor.hpp"
#include "share/gpu/gpu.hpp"
#include "solver/utils/PhysicsHalo.hpp"

#include <vector>

namespace WaveSem3D
{

SpMatOpHeat::SpMatOpHeat(const Mesh &mesh, const MaterialDatabase &db)
{
    mesh_ = &mesh;
    db_ = &db;
}

void SpMatOpHeat::initialize(Real dt, View<const Real,1> rmass,
                             const uint8_t *enable_phys, PhysicsHalo *halo,
                             View<int,2> conn, BCManager *bc_ptr) {
    rmass_ = rmass;
    if(pool_.containsDevice("SpMatOpHeat/mass_workspace") == false) {
        mass_workspace_ = pool_.addDevice<Real>("SpMatOpHeat/mass_workspace", mesh_->ndof);
    } else {
        mass_workspace_ = pool_.getDevice<Real>("SpMatOpHeat/mass_workspace", mesh_->ndof);
    }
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
    if(pool_.containsDevice("SpMatOpHeat/inv_count") == false) {
        inv_count_ = pool_.addDevice<Real>("SpMatOpHeat/inv_count", mesh_->ndof);
    } else {
        inv_count_ = pool_.getDevice<Real>("SpMatOpHeat/inv_count", mesh_->ndof);
    }
    
    // copy to device if needed
    detail::deep_copy(inv_count_, h_inv_count);

    // set value
    dt_ = dt;
    enable_phys_ = enable_phys;
    conn_ = conn;
    bc_ptr_ = bc_ptr;
    nrows = mesh_->ndof;
    ncols = mesh_->ndof;

    // set halo for heat equation
    halo_ptr = halo;

    // this is symmetric, so set is_symmetric_ to true
    is_symmetric_ = true;
}

} // namespace WaveSem3D