#include "solver/TASI/TASI.hpp"

#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "constants.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace WaveSem3D {

/**
 * @brief does any configured snapshot field need the elastic strain?
 */
bool TASISolver::strain_requested_() const
{
    for(const auto &name : elsol->param.SNAPSHOT_FIELDS) {
        if(name.find("strain") != std::string::npos) return true;
    }
    return false;
}

/**
 * @brief sync the snapshot fields from device to host mirrors, for every sub-solver
 */
void TASISolver::sync_snapshot()
{
    // Same story as the fluid's `displ` below, for the solid: SpMatOpElasticBlock
    // forms the strain on its own scratch inside Adotx, so elsol->strain is never
    // written by a TASI step and a strain_* snapshot would come out zero. Only
    // when one was asked for -- this is a full gradient over every solid element.
    if(strain_requested_()) elsol->compute_strain();
    elsol->sync_snapshot();
    if(acsol) {
        // The fluid's `displ` is grad(chi)/rho, which the explicit solver forms
        // on its way to the internal force. The monolithic step never takes that
        // route -- SpMatOpAcousticBlock computes the gradient on its OWN scratch
        // inside Adotx -- so nothing has written acsol->displ since the last
        // call. Both the snapshot assembly and the fluid displacement
        // seismograms read it, so without this the water half of a displ_* field
        // is identically zero while the solid half is right.
        acsol->compute_displ();
        acsol->sync_snapshot();
    }
}

/**
 * @brief write the current snapshot
 *
 * The mechanical fields go into one file, assembled exactly as ASISolver does:
 * the solid and fluid sub-solvers own disjoint sets of global elements, so both
 * fill the same global buffer without conflict. The temperature gets its own
 * file through HeatSolver::write_snapshot -- it spans every element rather than
 * a physics region, and it is written as the TOTAL T_0 + theta, so folding it
 * into the mechanical buffer would put two different quantities in one dataset.
 *
 * @param it current time step
 */
void TASISolver::write_snapshot(int it)
{
    using constants::NGLLEM;

    const auto &param = elsol->param;
    if(!param.SAVE_SNAPSHOT) {
        return;
    }

    this->sync_snapshot();

    std::vector<Real> buffer_vec((size_t)mesh_->nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), mesh_->nelmnts, NGLLEM);

    auto assemble_coupled = [&](const std::string &field_name) {
        elsol->assemble_global_field(field_name, buffer.data_handle());
        if(acsol) acsol->assemble_global_field(field_name, buffer.data_handle());
    };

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

    // temperature, in its own snap_heat_it*.{h5,vtkhdf}
    htsol->write_snapshot(it);
}

/**
 * @brief write the mechanical seismograms
 *
 * Each sub-solver writes its own per-physics file, so there is no conflict. The
 * heat receivers are NOT written here: HeatSolver buffers the whole run and
 * writes it once from finalize(), because a heat run records one scalar per
 * receiver and does not need the chunked machinery the wave solvers use.
 *
 * @param it current time step
 */
void TASISolver::write_seismograms(int it) const
{
    elsol->write_seismograms(it);
    if(acsol) acsol->write_seismograms(it);
}

void TASISolver::read_adj_source()
{
    elsol->read_adj_source();
    if(acsol) acsol->read_adj_source();
}

void TASISolver::compute_seismograms(int it)
{
    if(elsol->param.SAVE_SEISMO_STRAIN) elsol->compute_strain();
    elsol->compute_seismograms(it);
    htsol->compute_seismograms(it);
    if(acsol) {
        // same reason as in sync_snapshot(): the fluid displacement channel
        // reads acsol->displ, which the monolithic step does not fill. Only
        // when it is actually being recorded -- this runs every step.
        if(elsol->param.SAVE_SEISMO_DISPL) acsol->compute_displ();
        acsol->compute_seismograms(it);
    }
}

void TASISolver::finalize()
{
    elsol->finalize();
    htsol->finalize();   // this is where the heat seismograms are written
    if(acsol) acsol->finalize();
}

} // namespace WaveSem3D
