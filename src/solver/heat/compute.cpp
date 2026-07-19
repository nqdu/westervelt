#include "solver/heat/HeatSolver.hpp"
#include "tensor.hpp"
#include "kernels/heat_eq.hpp"
#include "kernels/utils.hpp"
#include "kernels/spmat_blas.hpp"
#include "share/gpu/gpu.hpp"
#include "solver/utils/PhysicsHalo.hpp"

namespace WaveSem3D
{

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
        // loop each material type
        for(int im = 0; im < nmats; im ++) {
            // check if this material type is enabled
            if(!enable_phys_[im]) continue;

            int ispec_start = batch[im].start_index;
            int nspec_used = batch[im].cnt_reg_mpi + batch[im].cnt_pml_mpi;

            if(iphase == 1) {
                ispec_start = ispec_start + nspec_used;
                nspec_used = batch[im].cnt_reg_inner + batch[im].cnt_pml_inner;
            }

            if(nspec_used <= 0) continue;

            // call the kernel to compute forces for heat equation
            kernels::compute_forces_heat(
                temperature_,
                mesh_->d_conn,
                mesh_->d_jacodet,
                mesh_->d_jacomat,
                conductivity_,
                ispec_start,nspec_used,
                y,
                gpu::GPU_MODE
            );
        }

        // apply halo exchange for y
        auto y_view = View(y.data_handle(), mesh_->ndof, 1);
        if(iphase == 0) {
            halo_ptr->async_send(y_view);
        }
        else{
            halo_ptr->async_update(y_view);
        }
    }

    // scale back
    kernels::spmat_scal(dt_/2.0, y, gpu::GPU_MODE);

}
} // namespace WaveSem3D