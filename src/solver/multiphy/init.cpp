#include "solver/multiphy/FSI.hpp"

namespace WaveSem3D
{

void FSISolver::build(
    const Mesh *mesh_in,
    const MaterialDatabase *matdb_in,
    const SolverConfig &param_in
)
{
    // assign pointers
    mesh_ = mesh_in;
    mat_db_ = matdb_in;

    // build fluid solver
    fluid_solver_ = std::make_unique<AcousticSolver>(*mesh_, *mat_db_);
    fluid_solver_->build(mesh_, mat_db_, param_in);

    // build solid solver
    solid_solver_ = std::make_unique<ElasticSolver>(*mesh_, *mat_db_);
    solid_solver_->build(mesh_, mat_db_, param_in);
}

FSISolver::FSISolver(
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
void FSISolver::check_simu_parameters()
{
    // first get mesh resolution
    Real dmax,dmin;
    Real elsize_min,elsize_max;
    mesh_->check_distance(dmin,dmax);
    mesh_->check_elemsize(elsize_min,elsize_max);

    // get min velocity in the mesh
    Real vmin,vmax;
    Real vmin_fl, vmax_fl;
    const auto mat_fluid_ = dynamic_cast<const MaterialFluid*>(mat_db_->get(MaterialType::FLUID));
    auto info = mat_fluid_->get_info(false);
    vmax_fl = info["max_vp"];
    vmin_fl = info["min_vp"];

    Real vmin_so, vmax_so;
    const auto mat_solid_ = dynamic_cast<const MaterialSolid*>(mat_db_->get(MaterialType::SOLID));
    auto info_so = mat_solid_->get_info(false);
    vmax_so = info_so["max_vp"];
    vmin_so = info_so["min_vs"];
    vmin = std::min(vmin_fl, vmin_so);
    vmax = std::max(vmax_fl, vmax_so);

    // get scale factors
    const auto SCALE_MODULUS = mat_db_->SCALE_MODULUS;
    const auto SCALE_RHO = mat_db_->SCALE_RHO;
    const auto &param = fluid_solver_-> param;


    int myrank = mpi::rank();
    if(myrank == 0){
        // print simulation informations (CFL, max frequency)
        printf("\nFluid + Solid Simulation Parameters Check:\n");
        printf("----------------------------\n");

        // print dt/nt/t0 in physical unit
        double scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
        printf("Time step dt = %g\n",param.dt * scale_t);
        printf("No. of time steps nt = %d\n",param.nt);
        printf("Start time t0 = %g\n",param.t0 * scale_t);

        // compute CFL
        double cflcoef = vmax * param.dt / dmin;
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

} // namespace WaveSem3D