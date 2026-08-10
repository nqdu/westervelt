#ifndef _WSEM_HEAT_SOLVER_H
#define _WSEM_HEAT_SOLVER_H

#include "solver/spmat/spmat.hpp"
#include "mesh/Mesh.hpp"
#include "database/database.hpp"
#include "solver/utils/config.hpp"
#include "solver/utils/PhysicsHalo.hpp"

namespace WaveSem3D
{

// define a overload spmat operator for heat equation, which is a special case of acoustic equation with only one component
class SpMatOpHeat : public SpMatOpBase
{
public:
    SpMatOpHeat(const Mesh &mesh, const MaterialDatabase &db);
    void initialize();

    const Mesh *mesh_;
    const MaterialDatabase *db_;

    View<const Real,1> temperature_;
    View<const Real,3> conductivity_; // shape(nelmnts,NDIM,NGLLEM)
    View<const Real,1> rmass_; // mass matrix for heat equation, shape(ndof)
    const uint8_t *enable_phys_; // masks for each physics type, shape(MaterialType::SIZE)
    Real dt_; // time step size

    mutable PhysicsHalo *halo_ptr; // halo for heat equation, used for MPI communication

    void initialize(Real dt, View<const Real,1> rmass, std::unique_ptr<PhysicsHalo> halo);
    void set_vars(View<const Real,1> temperature,
                  View<const Real,3> conductivity) {
        temperature_ = temperature;
        conductivity_ = conductivity;
    }

    virtual void Adotx(View<const Real,1> x, View<Real,1> y) const override; // y = A * x
};

class HeatSolver
{

public:
    HeatSolver() = default;

    // variables for heat equation
    int nelmnts,ndof; // no. of elements and dof in this slice, copy from mesh.nelmnts and mesh.ndof
    Real dt; // time step size for heat equation, set by user
    int nstep; // number of time steps for heat equation, set by user

    // masks for each physics type, shape(MaterialType::SIZE)
    std::array<uint8_t, static_cast<size_t>(MaterialType::SIZE)> enable_phys; // has_material[mat_type] = 1 if this material type is used in this mesh

    View<int,2> conn; // connectivity for heat equation, copy from mesh.conn, shape(nelmnts,NGLLEM)
    View<Real,1> theta; // perturbation of temperature field (theta = T - T0) shape(ndof)


public:
    HeatSolver(const Mesh &mesh, const MaterialDatabase &db);

    // configs
    void build(const Mesh *mesh_in, const MaterialDatabase *matdb_in);

    // iterate for one time step, forward Euler scheme
    void iterate_time(int it,bool interp_seismograms = false);

    // iterate for one time step with Crank-Nicolson scheme
    void iterate_time_cn(int it,bool interp_seismograms = false);

    void initialize();

private:
    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;

    // mass matrix for heat equation, shape(ndof)
    View<Real,1> rmass_, rmassinv_;

    // data manager for host/device transfer
    MemoryPool pool_;

    // sparse matrix for heat equation
    std::unique_ptr<SpMatOpHeat> spmat_ptr_;

    // halo for heat equation, used for MPI communication
    std::unique_ptr<PhysicsHalo> halo_ptr_;

    // forces for K * T 
    View<Real,1> force_; // forces for K * T, shape(ndof)


    // functions
    void initialize_mass_matrix_();
};

} // namespace WaveSem3D

#endif // _WSEM_HEAT_SOLVER_H