#include "solver/ASI/ASI.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/format.h>
#include <filesystem>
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

    const SolverConfig &param = *param_;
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
    // named by the global step, so the jobs of a split run do not overwrite each other
    std::string app = fmt::format("{:0{}d}", param_->it_begin + it, IO::FORMATTED_SNAPSHOT_BASE);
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

/**
 * @brief dump the coupled state (fluid, solid and interface) after this job's last step, global step it_begin + nt - 1
 *
 * To OUTPUT_FILES/RESTART/asi_it<step>.h5, the step padded to
 * IO::FORMATTED_SNAPSHOT_BASE digits, with root attributes
 * it, dt (physical), nprocs and time_scheme. The blocks are staged through one host
 * vector, so device arrays take the same path, and written as one dataset `state`,
 * every rank's slab after the one before, plus `len`, each rank's total: the block
 * list differs between ranks (an empty array is left out of it). Collective.
 */
void ASISolver::
write_restart() const
{
    const SolverConfig &param = *param_;
    const int it = param.it_begin + param.nt - 1;
    const std::string filename = IO::RESTART_DIR + fmt::format("asi_it{:0{}d}.h5", it, IO::FORMATTED_SNAPSHOT_BASE);

    const auto blocks = [this] {
        // the fluid's, then the solid's, then the interface's own
        auto list = acsol -> checkpoint_blocks();
        for(const auto &b : elsol -> checkpoint_blocks()) list.push_back(b);
        for(const auto &b : this -> checkpoint_blocks_()) list.push_back(b);
        return list;
    }();
    size_t n = 0;
    for(const auto &b : blocks) n += b.second;
    std::vector<Real> host(n);
    size_t offset = 0;
    for(const auto &[ptr, len] : blocks) {
        detail::deep_copy(View(host.data() + offset, len), View<const Real,1>(ptr, len));
        offset += len;
    }

    if(mpi::rank() == 0) {
        IO::sys_mkdir(IO::OUTPUT_DIR);
        IO::sys_mkdir(IO::RESTART_DIR);
        fmt::print("\nwriting long-time checkpoint {}\n", filename);
    }
    mpi::barrier_all();

    const int nprocs = mpi::size();
    const int64_t n64 = static_cast<int64_t>(n);
    HDF5File fs(filename, "w");
    fs.put_attr("it", &it, 1);
    fs.put_attr("dt", &param.dt, 1);
    fs.put_attr("nprocs", &nprocs, 1);
    fs.put_attr("time_scheme", param.time_scheme_name());
    fs.put_var("len", &n64, {1});
    fs.put_var("state", host.data(), {static_cast<int>(n)});
    fs.close();
}

/**
 * @brief load what write_restart() of the previous job dumped, global step it_begin - 1
 *
 * Aborts if the file is missing, its header differs from this run (step, dt, number
 * of ranks, time scheme) or this rank's stored total differs from its block list.
 */
void ASISolver::
read_restart()
{
    const SolverConfig &param = *param_;
    const int it = param.it_begin - 1;
    const std::string filename = IO::RESTART_DIR + fmt::format("asi_it{:0{}d}.h5", it, IO::FORMATTED_SNAPSHOT_BASE);
    const int nprocs = mpi::size();
    const std::string scheme = param.time_scheme_name();

    if(!std::filesystem::exists(filename)) {
        mpi::abort(fmt::format("simulation.it_begin = {} starts from {}, which does not "
                               "exist; run the job before it with "
                               "simulation.longtime_checkpointing = true\n",
                               param.it_begin, filename));
    }

    HDF5File fs(filename, "r");
    int it_file = -1, nprocs_file = -1;
    Real dt_file = 0;
    std::string scheme_file;
    fs.get_attr("it", &it_file, 1);
    fs.get_attr("dt", &dt_file, 1);
    fs.get_attr("nprocs", &nprocs_file, 1);
    fs.get_attr("time_scheme", scheme_file);
    if(it_file != it || dt_file != param.dt || nprocs_file != nprocs || scheme_file != scheme) {
        mpi::abort(fmt::format("{} was written at step {} with dt = {}, {} ranks and time "
                               "scheme {}; this job needs step {}, dt = {}, {} ranks, {}\n",
                               filename, it_file, dt_file, nprocs_file, scheme_file,
                               it, param.dt, nprocs, scheme));
    }

    const auto blocks = [this] {
        // the fluid's, then the solid's, then the interface's own
        auto list = acsol -> checkpoint_blocks();
        for(const auto &b : elsol -> checkpoint_blocks()) list.push_back(b);
        for(const auto &b : this -> checkpoint_blocks_()) list.push_back(b);
        return list;
    }();
    size_t n = 0;
    for(const auto &b : blocks) n += b.second;

    // this rank's stored total first, so a mismatch gets a message of its own rather
    // than a misaligned read
    int64_t stored = 0;
    fs.get_var("len", &stored, {1});
    if(stored != static_cast<int64_t>(n)) {
        mpi::abort_rank(mpi::rank(),
            fmt::format("{} holds {} values on this rank, this run has {}; check the "
                        "partition, time scheme, attenuation and PML\n", filename, stored, n));
    }
    std::vector<Real> host(n);
    fs.get_var("state", host.data(), {static_cast<int>(n)});
    fs.close();

    size_t offset = 0;
    for(const auto &[ptr, len] : blocks) {
        detail::deep_copy(View(ptr, len), View<const Real,1>(host.data() + offset, len));
        offset += len;
    }
    if(mpi::rank() == 0) fmt::print("\nstarting from long-time checkpoint {}\n", filename);
}

} // namespace WaveSem3D
