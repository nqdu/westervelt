#include "solver/heat/HeatSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/heat_eq.hpp"
#include "kernels/spmat_blas.hpp"
#include "kernels/utils.hpp"

namespace WaveSem3D
{

namespace {
void compute_forces_with_mask(
    const Mesh &mesh,
    const MaterialDatabase &db,
    const uint8_t *enable_phys,
    View<const Real,1> temperature,
    View<Real,1> force,
    int iphase,
    bool gpu_mode
) {
    int nphys = static_cast<int>(MaterialType::SIZE);
    auto mat_heat = dynamic_cast<const MaterialHeat*>(db.get(MaterialType::HEAT));

    for(int iph = 0; iph < nphys; iph++) {
        if(enable_phys[iph] == 0) {
            continue;
        }
        const auto &batch = mesh.material_batches[iph];
        int istart = batch.start_index;
        int nspec_used = batch.cnt_reg_mpi + batch.cnt_pml_mpi;
        if(iphase == 1) {
            istart += nspec_used;
            nspec_used = batch.cnt_reg_inner + batch.cnt_pml_inner;
        }
        if(nspec_used == 0) {
            continue;
        }
        // call kernel to update temperature field for this physics type
        kernels::compute_forces_heat(
            temperature,
            mesh.d_conn,
            mesh.d_jacodet,
            mesh.d_jacomat,
            mat_heat->d_xkappa_T,
            istart,nspec_used,
            force,gpu_mode
        );
    }
}

} // namespace

void HeatSolver::iterate_time(int it,bool interp_seismograms) 
{
    int nphys = static_cast<int>(MaterialType::SIZE);
    auto mat_heat = dynamic_cast<const MaterialHeat*>(mat_db_->get(MaterialType::HEAT));

    // set force to 0
    detail::fill(force_, 0.0);

    // compute forces for each physics type, in two phases: mpi and inner
    for(int iphase = 0; iphase < 2; iphase++) {
        compute_forces_with_mask(
            *mesh_,
            *mat_db_,
            enable_phys.data(),
            temperature,
            force_,
            iphase,
            gpu::GPU_MODE
        );
    }

    // scale force by dt and mass matrix
    kernels::spmat_scal(dt,force_,gpu::GPU_MODE);
    kernels::apply_massinv(
        force_,
        rmassinv_,
        gpu::GPU_MODE
    );

    // update temperature field
    kernels::spmat_axpy(1.0,force_,temperature,gpu::GPU_MODE);
}

void SpMatOpHeat::Adotx(View<const Real,1> x, View<Real,1> y) const {
    // y = A * x
    // A = M + dt/2 * K
    // M is the mass matrix, K is the stiffness matrix

    // compute y = M * x
    detail::deep_copy(y,x,gpu::stream_compute);
    kernels::apply_massinv(y,rmass_,gpu::GPU_MODE);

    // scale it with 2 / dt
    kernels::spmat_scal(2.0/dt_, y, gpu::GPU_MODE);

    // compute y += K * x
    auto &batch = mesh_->material_batches;
    int nmats = batch.size();
    for(int iphase = 0; iphase < 2; iphase ++) {
        compute_forces_with_mask(
            *mesh_,
            *db_,
            enable_phys_,
            x,
            y,
            iphase,
            gpu::GPU_MODE
        );
    }

    // scale back
    kernels::spmat_scal(dt_/2.0, y, gpu::GPU_MODE);

}

void HeatSolver::iterate_time_cn(int it,bool interp_seismograms) 
{
    // Crank-Nicolson scheme
    // (M + dt/2 * K) * T^{n+1} = (M - dt/2 * K) * T^n

    // compute rhs = (M - dt/2 * K) * T^n
    // first compute rhs = M * T^n
    View<Real,1> rhs;
    if(pool_.containsDevice("HeatSolver/rhs") == false) {
        rhs = pool_.addDevice<Real>("HeatSolver/rhs", ndof);
    } else {
        rhs = pool_.getDevice<Real>("HeatSolver/rhs", ndof);
    }
    detail::deep_copy(rhs,temperature,gpu::stream_compute);
    kernels::apply_massinv(rhs,rmass_,gpu::GPU_MODE);

    // scale it with 2 / dt
    kernels::spmat_scal(2.0/dt, rhs, gpu::GPU_MODE);

    // compute rhs -= K * T^n
    for(int iphase = 0; iphase < 2; iphase ++) {
        compute_forces_with_mask(
            *mesh_,
            *mat_db_,
            enable_phys.data(),
            temperature,
            rhs,
            iphase,
            gpu::GPU_MODE
        );
    }

    // scale back
    kernels::spmat_scal(dt/2.0, rhs, gpu::GPU_MODE);

    // solve (M + dt/2 * K) * T^{n+1} = rhs
    spmat_ptr_->cg(rhs,temperature,1e-6,1000,false);
}

} // namespace WaveSem3D