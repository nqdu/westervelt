#include "solver/TASI/TASI.hpp"

#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

#include <cmath>
#include <fmt/format.h>
#include <string>
#include <vector>

namespace WaveSem3D {

/**
 * @brief does any configured snapshot field need the elastic strain?
 */
bool TASISolver::strain_requested_() const
{
    for(const auto &name : param_->SNAPSHOT_FIELDS) {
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

    const SolverConfig &param = *param_;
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

    const std::string app = fmt::format("{:0{}d}", it, IO::FORMATTED_SNAPSHOT_BASE);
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

void TASISolver::compute_seismograms(int it)
{
    if(param_->SAVE_SEISMO_STRAIN) elsol->compute_strain();
    elsol->compute_seismograms(it);
    htsol->compute_seismograms(it);
    if(acsol) {
        // same reason as in sync_snapshot(): the fluid displacement channel
        // reads acsol->displ, which the monolithic step does not fill. Only
        // when it is actually being recorded -- this runs every step.
        if(param_->SAVE_SEISMO_DISPL) acsol->compute_displ();
        acsol->compute_seismograms(it);
    }
}

void TASISolver::finalize()
{
    elsol->finalize();
    htsol->finalize();   // this is where the heat seismograms are written
    if(acsol) acsol->finalize();
    if(th_wfio_) th_wfio_->close();
}

/**
 * @brief open th_wfio_, the temperature part of the saved forward state
 *
 * Mirrors ElasticSolver::prepare_checkpointing() for the same mode: one record per
 * NT_SAMP steps, written forward and read back to front. SUBSAMPLE stores theta,
 * CKPOINTING theta and zdot_. Called from initialize(), after zdot_ exists.
 */
void TASISolver::open_state_()
{
    const SolverConfig &param = *param_;
    if(param.SAVE_STATE != CheckpointOption::SUBSAMPLE &&
       param.SAVE_STATE != CheckpointOption::CKPOINTING) return;
    if(SIMU_TYPE != 'F' && SIMU_TYPE != 'C') return;

    // the wavefield is cached on node-local disks; the sub-solvers have created
    // the directory already, but do not rely on their order
    if(mpi::rank(mpi::NODE_COMM) == 0) IO::sys_mkdir(param.FWD_TMP_DIR);
    mpi::barrier_all();

    const bool ckpt = param.SAVE_STATE == CheckpointOption::CKPOINTING;
    const int64_t nth = htsol->ndof;
    const std::string file = param.FWD_TMP_DIR + "forward_tasi_theta.bin";
    // WavefieldIO keeps floor(nstep/NT_SAMP) records and a short last segment still needs one
    const int nstep = ckpt ? (param.nt + param.NT_SAMP - 1) / param.NT_SAMP * param.NT_SAMP
                           : param.nt;
    th_wfio_ = std::make_unique<WavefieldIO>();
    th_wfio_->open(ckpt ? 2 * nth : nth, file.data(), nstep, param.NT_SAMP,
                   SIMU_TYPE == 'F' ? 'w' : 'r',
                   1,     // decimated: one record per NT_SAMP steps
                   'B');  // the read direction; the decimated layout reads back to front

    if(ckpt && SIMU_TYPE == 'C') {
        theta_ckpt_ = pool_.addDevice<Real>("TASISolver/theta_ckpt", param.NT_SAMP, nth);
    }
}

/**
 * @brief SUBSAMPLE: save theta after forward step `it`, at it = NT_SAMP-1, 2*NT_SAMP-1, ...
 */
void TASISolver::write_state_(int it)
{
    if(th_wfio_ == nullptr || (it + 1) % param_->NT_SAMP != 0) return;
    detail::deep_copy(th_wfio_->buffer(), View<const Real,1>(htsol->theta));
    th_wfio_->write();
}

/**
 * @brief SUBSAMPLE: restore theta of forward step f = nt-1-it at the saved samples
 */
void TASISolver::read_state_(int it)
{
    const int f = param_->nt - 1 - it;
    if(th_wfio_ == nullptr || (f + 1) % param_->NT_SAMP != 0) return;
    th_wfio_->read();
    detail::deep_copy(htsol->theta, View<const Real,1>(th_wfio_->buffer()));
}

/**
 * @brief CKPOINTING: save theta and zdot_ before the segment starting at this step
 */
void TASISolver::write_checkpoint_()
{
    if(th_wfio_ == nullptr) return;
    const int64_t nth = htsol->ndof;
    Real *buf = th_wfio_->buffer().data_handle();
    detail::deep_copy(View<Real,1>(buf, nth), View<const Real,1>(htsol->theta));
    detail::deep_copy(View<Real,1>(buf + nth, nth), View<const Real,1>(zdot_));
    th_wfio_->write();
}

/**
 * @brief CKPOINTING: restore them for the next segment back in time
 */
void TASISolver::read_checkpoint_()
{
    if(th_wfio_ == nullptr) return;
    const int64_t nth = htsol->ndof;
    th_wfio_->read();
    const Real *buf = th_wfio_->buffer().data_handle();
    detail::deep_copy(htsol->theta, View<const Real,1>(buf, nth));
    detail::deep_copy(zdot_, View<const Real,1>(buf + nth, nth));
}

} // namespace WaveSem3D
