#include "solver/ASI/ASI.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "constants.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace WaveSem3D {

/**
 * @brief sync the required snapshot fields from device to host mirrors,
 *        for both the fluid and solid sub-solvers
 */
void ASISolver::sync_snapshot()
{
    acsol->sync_snapshot();
    elsol->sync_snapshot();
}

/**
 * @brief write the current snapshot to a single file for the coupled domain
 *
 * The fluid and solid sub-solvers each own a disjoint set of global elements
 * (indexed through their own elem_offset_), so both can assemble into the same
 * global buffer without conflict: the acoustic solver fills the fluid elements
 * and the elastic solver fills the solid elements. The combined buffer is then
 * written once per field.
 *
 * @param it current time step
 */
void ASISolver::write_snapshot(int it)
{
    using constants::NGLLEM;

    const auto &param = acsol->param;
    if(!param.SAVE_SNAPSHOT) {
        return;
    }

    // sync required fields from device to host mirrors for both sub-solvers
    this->sync_snapshot();

    // allocate a buffer to assemble the global field, shape(mesh->nelmnts,NGLLEM)
    std::vector<Real> buffer_vec(mesh_->nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), mesh_->nelmnts, NGLLEM);

    // assemble both physics into the shared buffer for one field
    auto assemble_coupled = [&](const std::string &field_name) {
        acsol->assemble_global_field(field_name, buffer.data_handle());
        elsol->assemble_global_field(field_name, buffer.data_handle());
    };

    // set basename
    int num = static_cast<int>(std::pow(10, 6)) + it;
    std::string app = std::to_string(num).erase(0, 1);
    const std::string basename = IO::OUTPUT_DIR + "/snap_it" + app;

    if(param.SAVE_SNAP_AS_VTK) {
        const std::string filename = basename + ".vtkhdf";
        VTKWriter vtkwriter(mesh_->nelmnts, mesh_->ndof,
                            mesh_->conn.data_handle(),
                            mesh_->globcoord.data_handle(),
                            mesh_->SCALE_LENGTH);
        vtkwriter.write_header_volume(filename, param.SNAPSHOT_HIGH_RESOLUTION);

        for(const auto &field_name : param.SNAPSHOT_FIELDS) {
            assemble_coupled(field_name);
            vtkwriter.write_data_volume(buffer.data_handle(), field_name, filename,
                                        param.SNAPSHOT_HIGH_RESOLUTION);
        }
    }
    else {
        const std::string filename = basename + ".h5";
        HDF5File fs(filename, "w");
        for(const auto &field_name : param.SNAPSHOT_FIELDS) {
            assemble_coupled(field_name);
            fs.put_var(field_name, buffer.data_handle(), {mesh_->nelmnts, NGLLEM});
        }
        fs.close();
    }
}

/**
 * @brief write seismograms for both sub-solvers
 *
 * Each sub-solver writes into its own per-physics file
 * (seismograms_<suffix>.{h5,bin}), so there is no conflict.
 *
 * @param it current time step
 */
void ASISolver::write_seismograms(int it) const
{
    acsol->write_seismograms(it);
    elsol->write_seismograms(it);
}

/**
 * @brief read the adjoint sources for both sub-solvers
 */
void ASISolver::read_adj_source()
{
    acsol->read_adj_source();
    elsol->read_adj_source();
}

void ASISolver::compute_seismograms(int it)
{
    acsol->compute_seismograms(it);
    elsol->compute_seismograms(it);
}

void ASISolver::finalize()
{
    acsol->finalize();
    elsol->finalize();
    if(wfio_ptr) {
        wfio_ptr->close();
    }
}

} // namespace WaveSem3D
