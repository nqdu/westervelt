#include "solver/heat/HeatSolver.hpp"
#include "share/gpu/gpu.hpp"

namespace WaveSem3D
{

void HeatSolver::build(const Mesh *mesh_in, const MaterialDatabase *matdb_in)
{
    mesh_ = mesh_in;
    mat_db_ = matdb_in;

    // copy variables from mesh
    nelmnts = mesh_->nelmnts;
    ndof = mesh_->ndof;
    conn = mesh_->d_conn;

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

    // set initial enable_phys mask for each physics type
    int nphys = static_cast<int>(MaterialType::SIZE);
    for(int iph=0;iph<nphys;iph++) {
        enable_phys[iph] = mesh_->has_material[iph];
    }


    // build sparse matrix operator for heat equation
    spmat_ptr_ = std::make_unique<SpMatOpHeat>(*mesh_, *mat_db_);
}


void HeatSolver::
initialize_mass_matrix_() {
    // initialize the mass matrix for heat equation
    if(pool_.containsDevice("HeatSolver/rmass") == false) {
        rmass_ = pool_.addDevice<Real>("HeatSolver/rmass", ndof);
    } else {
        rmass_ = pool_.getDevice<Real>("HeatSolver/rmass", ndof);
    }

    // compute mass matrix
    std::vector<Real> h_rmass_vec(ndof, 0);
    auto h_rmass = View(h_rmass_vec.data(), ndof);
    auto db_heat_ = dynamic_cast<const MaterialHeat*>(mat_db_->get(MaterialType::HEAT));
    for(int ispec=0;ispec<nelmnts;ispec++) {
        for(int igll=0;igll<constants::NGLLEM;igll++) {
            int inode = conn(ispec,igll);
            h_rmass[inode] += db_heat_->Cvxrho(ispec,igll);
        }
    }

    // sync across MPI ranks
    mesh_->synchronize(h_rmass.data_handle(),1);

    // copy to device if needed
    detail::deep_copy(rmass_, h_rmass);

    // compute inverse mass matrix
    for(int i=0;i<ndof;i++) {
        h_rmass(i) = 1.0 / h_rmass(i);
    }
    rmassinv_ = pool_.addDevice<Real>("HeatSolver/rmassinv", ndof);
    detail::deep_copy(rmassinv_, h_rmass);
}

} // namespace WaveSem3D