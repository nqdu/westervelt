#include "solver/acoustic/AcousticSolver.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "kernels/acoustic.hpp"
#include "share/gpu/gpu.hpp"
#include "constants.hpp"

#include <fmt/format.h>
#include <fmt/base.h>
#include <cmath>

namespace WaveSem3D {


void AcousticSolver::assemble_global_field(const std::string &name, Real *glob_field) const
{
    using namespace constants;
    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    const auto &valid_field_names_ = IO::VALID_FIELD_NAMES;

    // check if name is valid
    if(valid_field_names_.find(name) == valid_field_names_.end()){
        fmt::print("Field name {} is not valid!\n", name);
        mpi::abort();
    }

    // create a buffer View
    View<Real,3> buffer = h_displ;
    std::vector<Real> buffer_vec;
    if(name.find("displ") != std::string::npos) {
        buffer = h_displ;
    }
    else if(name.find("veloc") != std::string::npos) {
        buffer_vec.resize(nspec * NDIM * NGLLEM);
        buffer = View(buffer_vec.data(), nspec, NDIM, NGLLEM);
        detail::deep_copy2D(buffer, pool_.getDevice<Real>("AcousticSolver/veloc", nspec, NDIM, N));
    }
    else if(name.find("accel") != std::string::npos) {
        buffer_vec.resize(nspec * NDIM * NGLLEM);
        buffer = View(buffer_vec.data(), nspec, NDIM, NGLLEM);
        detail::deep_copy2D(buffer, pool_.getDevice<Real>("AcousticSolver/accel", nspec, NDIM, N));
    }


    for(int ispec = 0; ispec < nspec; ++ispec) {
        for(int igll = 0; igll < NGLLEM; ++igll) {
            const size_t idx_glob = static_cast<size_t>(ispec + elem_offset_) * NGLLEM + igll;
            const int inode = h_conn(ispec, igll);

            Real value = std::numeric_limits<Real>::quiet_NaN();
            if(name == "displ_x" || name == "displ_y" || name == "displ_z" ||
               name == "veloc_x" || name == "veloc_y" || name == "veloc_z" ||
               name == "accel_x" || name == "accel_y" || name == "accel_z" ) {
                const int idim = name.back() - 'x';
                value = buffer(ispec, idim, igll);
            } 
            else if(name == "displ_norm" || name == "veloc_norm" || name == "accel_norm") {
                const Real ux = buffer(ispec, 0, igll);
                const Real uy = buffer(ispec, 1, igll);
                const Real uz = buffer(ispec, 2, igll);
                value = std::sqrt(ux * ux + uy * uy + uz * uz);
            } 
            else if(name == "pressure") {
                value = -h_ddchi(inode);
            } 
            else if(name.find("strain") != std::string::npos) {
                value = (Real)0.0;
            }
            else {
                throw std::runtime_error("AcousticSolver::assemble_global_field: unknown field name " + name);
            }

            glob_field[idx_glob] = value;
        }
    }
}

/**
 * @brief Sync the required fields for snapshot from device to host mirrors
 */
void AcousticSolver::sync_snapshot()
{
    // get constants
    using namespace constants;
    int N = NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    for(const auto &field_name : param_->SNAPSHOT_FIELDS) {
        if(field_name == "pressure") {
            detail::deep_copy(h_ddchi, ddchi);
        }
        if(field_name.find("displ") != std::string::npos) {
            detail::deep_copy2D(h_displ, displ);
        }

        // check if veloc/accel is required
        if(field_name.find("veloc") != std::string::npos || field_name.find("accel") != std::string::npos) {

            View<const Real,1> chi_view;
            std::string name;
            if(field_name.find("veloc") != std::string::npos) {
                name = "AcousticSolver/veloc";
                chi_view = dchi;
            } 
            else {
                name = "AcousticSolver/accel";
                chi_view = ddchi;
            }

            View<Real,3> d_buffer;
            if(!pool_.containsDevice(name)) {
                d_buffer = pool_.addDevice<Real>(name, nspec, constants::NDIM, N);
            }
            else {
                d_buffer = pool_.getDevice<Real>(name, nspec, constants::NDIM, N);
            }

            // compute veloc/accel from chi/dchi
            const auto &bdry = bc_ptr->discontinuity_bc;
            kernels::compute_displ_ac(
                chi_view,mat_fluid_->d_xrho,
                mesh_->d_jacomat,conn,
                bdry.elem_lookup,bdry.conn,
                View(bdry.u.data_handle(), bdry.u.extent(0), bdry.u.extent(1)),
                d_buffer,
                0,nspec,
                elem_offset_,gpu::GPU_MODE
            );
        }

    }
}

void AcousticSolver::write_snapshot(int it)
{
    using constants::NGLLEM;

    if(!param_->SAVE_SNAPSHOT) {
        return;
    }

    // sync required fields from device to host mirrors
    this->sync_snapshot();

    // prepare buffer for global field
    std::vector<Real> buffer_vec(mesh_->nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), mesh_->nelmnts, NGLLEM);

    // named by the global step, so the jobs of a split run do not overwrite each other
    std::string app = fmt::format("{:0{}d}", param_->it_begin + it, IO::FORMATTED_SNAPSHOT_BASE);
    const std::string basename = IO::OUTPUT_DIR + "/snap_it" + app;

    if(param_->SAVE_SNAP_AS_VTK) {
        const std::string filename = basename + ".vtkhdf";
        VTKWriter vtkwriter(mesh_->nelmnts, mesh_->ndof,
                            mesh_->conn.data_handle(),
                            mesh_->globcoord.data_handle(),
                            mesh_->SCALE_LENGTH);
        vtkwriter.write_header_volume(filename, param_->SNAPSHOT_HIGH_RESOLUTION);

        for(const auto &field_name : param_->SNAPSHOT_FIELDS) {
            this->assemble_global_field(field_name, buffer.data_handle());
            vtkwriter.write_data_volume(buffer.data_handle(), field_name, filename, param_->SNAPSHOT_HIGH_RESOLUTION);
        }
    } else {
        const std::string filename = basename + ".h5";
        HDF5File fs(filename, "w");
        for(const auto &field_name : param_->SNAPSHOT_FIELDS) {
            this->assemble_global_field(field_name, buffer.data_handle());
            fs.put_var(field_name, buffer.data_handle(), {mesh_->nelmnts, NGLLEM});
        }
        fs.close();
    }
}

} // namespace WaveSem3D