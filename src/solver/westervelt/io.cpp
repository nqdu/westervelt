#include "solver/westervelt/WesterveltSolver.hpp"
#include "solver/acoustic/seismogram_internal.hpp"
#include "kernels/seismograms.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/VTKWriter.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

#include <fmt/format.h>

#include <filesystem>
#include <fstream>
#include <type_traits>
#include <vector>

namespace WaveSem3D
{

namespace {

// the record layout of AcousticSolver's seismograms (see seismograms.cpp there), so
// the same readers work on both: h5 datasets of shape (npts,1), or a .bin of
// [len,name,npts samples] records after a [dt,t0,npts,nrecvs,it_begin] header
void write_trace_h5(HDF5File &fs, const std::string &dset, const Real *data,
                    int npts, int offset, int nt_save)
{
    hid_t h5type = std::is_same_v<Real, double> ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT;
    hsize_t glob_dims[2] = {static_cast<hsize_t>(npts), 1};
    hid_t dset_id = fs.create_or_open_dataset(dset, 2, h5type, glob_dims);
    hsize_t start[2] = {static_cast<hsize_t>(offset), 0};
    hsize_t count[2] = {static_cast<hsize_t>(nt_save), 1};
    hid_t fspace = H5Dget_space(dset_id);
    H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, nullptr, count, nullptr);
    hid_t mspace = H5Screate_simple(2, count, nullptr);
    H5Dwrite(dset_id, h5type, mspace, fspace, H5P_DEFAULT, data);
    H5Sclose(mspace);
    H5Sclose(fspace);
    H5Dclose(dset_id);
}

void write_trace_bin(std::fstream &fs, long &pos, const std::string &name, const Real *data,
                     int npts, int offset, int nt_save, bool first_chunk)
{
    const long name_field = static_cast<long>(sizeof(int) + name.size());
    if(first_chunk) {
        fs.seekp(pos);
        int len = static_cast<int>(name.size());
        fs.write(reinterpret_cast<const char*>(&len), sizeof(int));
        fs.write(name.data(), name.size());
    }
    const long data_start = pos + name_field;
    fs.seekp(data_start + static_cast<long>(offset) * static_cast<long>(sizeof(Real)));
    fs.write(reinterpret_cast<const char*>(data), static_cast<long>(nt_save) * static_cast<long>(sizeof(Real)));
    pos = data_start + static_cast<long>(npts) * static_cast<long>(sizeof(Real));
}

} // namespace

/**
 * @brief p = chi (and Pddot = ddchi) at the receivers, sample it % NT_SEISMO
 */
void WesterveltSolver::compute_seismograms(int it)
{
    if(param_->NT_SEISMO <= 0 || acsol->nrecvs == 0) return;
    const int it1 = it % param_->NT_SEISMO;
    AcousticSolver &ac = *acsol;
    if(seismo_p_.size() > 0) {
        View<Real,2> f(ac.chi.data_handle(), ac.ndof, 1);
        kernels::compute_seismogram_dof(it1, f, ac.conn, ac.recv_elemnts, ac.recv_terms,
                                        seismo_p_, gpu::GPU_MODE);
    }
    if(seismo_ptt_.size() > 0) {
        View<Real,2> f(ac.ddchi.data_handle(), ac.ndof, 1);
        kernels::compute_seismogram_dof(it1, f, ac.conn, ac.recv_elemnts, ac.recv_terms,
                                        seismo_ptt_, gpu::GPU_MODE);
    }
}

/**
 * @brief OUTPUT_FILES/seismograms_wv.{h5,bin}: <NET>.<STA>.BXP.semp = p and, with
 *        seismograms.fields.acceleration, <NET>.<STA>.BXP.sema = d^2p/dt^2
 *
 * Physical units: p * scale_pressure, and Pddot * scale_pressure / scale_t^2. Same
 * header and chunking as AcousticSolver::write_seismograms(); collective.
 */
void WesterveltSolver::write_seismograms(int it) const
{
    const SolverConfig &param = *param_;
    if(param.NT_SEISMO <= 0) return;
    if(!acoustic::detail::should_write_seismogram_chunk(it, param.nt, param.NT_SEISMO)) return;
    const auto ci = acoustic::detail::get_seismogram_chunk_info(it, param.nt, param.NT_SEISMO);
    if(ci.nt_save <= 0 || ci.offset < 0) return;

    const bool save_p = param.SAVE_SEISMO_PRESSURE;
    const bool save_a = save_ptt_;
    if(!save_p && !save_a) return;

    const int nt_save = ci.nt_save, offset = ci.offset;
    const int nrecvs = acsol->nrecvs;
    const int per_recv = ((save_p ? 1 : 0) + (save_a ? 1 : 0)) * nt_save;
    const bool use_h5 = param.SEISMO_FORMAT_AS_H5;
    const int myrank = mpi::rank(), nprocs = mpi::size();
    int nrecvs_glob = 0;
    mpi::sum(&nrecvs, &nrecvs_glob, 1, 0);

    const Real delta_phys = param.dt;
    const Real t0_phys = (t0_ + param.it_begin * dt_) * scale_t_;
    const Real scale_a = scale_pressure_ / (scale_t_ * scale_t_);

    const std::string stem = IO::OUTPUT_DIR + "/seismograms_" + IO::WESTERVELT_SUFFIX
        + (param.it_begin > 0 ? fmt::format("_it{:0{}d}", param.it_begin, IO::FORMATTED_SNAPSHOT_BASE) : "");
    HDF5File fs;
    std::fstream fbin;
    long pos = 2 * static_cast<long>(sizeof(Real)) + 3 * static_cast<long>(sizeof(int));
    if(use_h5) {
        if(ci.first_chunk) {
            fs.open(stem + ".h5", "w");
            fs.create_group("header");
            fs.put_attr("header/delta", &delta_phys, 1);
            fs.put_attr("header/t0", &t0_phys, 1);
            fs.put_attr("header/npts", &param.nt, 1);
            fs.put_attr("header/nrecvs", &nrecvs_glob, 1);
            fs.put_attr("header/it_begin", &param.it_begin, 1);
        }
        else {
            fs.open(stem + ".h5", "rw");
        }
    }
    else if(myrank == 0) {
        const std::string binname = stem + ".bin";
        if(ci.first_chunk) {
            fbin.open(binname, std::ios::out | std::ios::binary | std::ios::trunc);
            fbin.write(reinterpret_cast<const char*>(&delta_phys), sizeof(Real));
            fbin.write(reinterpret_cast<const char*>(&t0_phys), sizeof(Real));
            fbin.write(reinterpret_cast<const char*>(&param.nt), sizeof(int));
            fbin.write(reinterpret_cast<const char*>(&nrecvs_glob), sizeof(int));
            fbin.write(reinterpret_cast<const char*>(&param.it_begin), sizeof(int));
        }
        else {
            fbin.open(binname, std::ios::in | std::ios::out | std::ios::binary);
        }
    }

    auto write_receiver = [&](const std::string &name, const Real *p) {
        auto one = [&](const std::string &dset) {
            if(use_h5) write_trace_h5(fs, dset, p, param.nt, offset, nt_save);
            else write_trace_bin(fbin, pos, dset, p, param.nt, offset, nt_save, ci.first_chunk);
            p += nt_save;
        };
        if(save_p) one(name + ".BXP.semp");
        if(save_a) one(name + ".BXP.sema");
    };

    if(save_p) detail::deep_copy(h_seismo_p_, seismo_p_);
    if(save_a) detail::deep_copy(h_seismo_ptt_, seismo_ptt_);
    auto pack = [&](int ir, std::vector<Real> &payload) {
        payload.resize(per_recv);
        Real *p = payload.data();
        if(save_p) {
            for(int t = 0; t < nt_save; t ++) p[t] = h_seismo_p_(t, ir, 0) * scale_pressure_;
            p += nt_save;
        }
        if(save_a) {
            for(int t = 0; t < nt_save; t ++) p[t] = h_seismo_ptt_(t, ir, 0) * scale_a;
        }
    };

    constexpr int TAG_N = 22001, TAG_LEN = 22002, TAG_NAME = 22003, TAG_DATA = 22004;
    std::vector<Real> payload;
    if(myrank == 0) {
        for(int ir = 0; ir < nrecvs; ++ir) {
            pack(ir, payload);
            write_receiver(acsol->recv_names[ir], payload.data());
        }
        for(int rank = 1; rank < nprocs; ++rank) {
            int nr = 0;
            mpi::recv(&nr, 1, rank, TAG_N);
            for(int ir = 0; ir < nr; ++ir) {
                int len = 0;
                mpi::recv(&len, 1, rank, TAG_LEN);
                std::string name(len, '\0');
                mpi::recv(name.data(), len, rank, TAG_NAME);
                std::vector<Real> recvbuf(per_recv);
                mpi::recv(recvbuf.data(), per_recv, rank, TAG_DATA);
                write_receiver(name, recvbuf.data());
            }
        }
    }
    else {
        mpi::send(&nrecvs, 1, 0, TAG_N);
        for(int ir = 0; ir < nrecvs; ++ir) {
            int len = static_cast<int>(acsol->recv_names[ir].size());
            mpi::send(&len, 1, 0, TAG_LEN);
            mpi::send(acsol->recv_names[ir].data(), len, 0, TAG_NAME);
            pack(ir, payload);
            mpi::send(payload.data(), per_recv, 0, TAG_DATA);
        }
    }

    if(use_h5) fs.close();
    else if(myrank == 0) fbin.close();
}

/**
 * @brief OUTPUT_FILES/snap_wv_it<step>.{h5,vtkhdf}, field "pressure" = p (physical)
 */
void WesterveltSolver::write_snapshot(int it)
{
    using constants::NGLLEM;
    const SolverConfig &param = *param_;
    if(!param.SAVE_SNAPSHOT) return;

    AcousticSolver &ac = *acsol;
    detail::deep_copy(ac.h_chi, ac.chi);

    // fluid elements only: everything else stays NaN (there is nothing else)
    const int ifl = static_cast<int>(MaterialType::FLUID);
    const int offset = mesh_->elem_offset[ifl];
    std::vector<Real> buf((size_t)mesh_->nelmnts * NGLLEM, std::numeric_limits<Real>::quiet_NaN());
    for(int ispec = 0; ispec < ac.nspec; ispec ++) {
        for(int q = 0; q < NGLLEM; q ++) {
            buf[(size_t)(ispec + offset) * NGLLEM + q] = ac.h_chi(ac.h_conn(ispec, q)) * scale_pressure_;
        }
    }

    const std::string app = fmt::format("{:0{}d}", param.it_begin + it, IO::FORMATTED_SNAPSHOT_BASE);
    const std::string basename = IO::OUTPUT_DIR + "/snap_" + IO::WESTERVELT_SUFFIX + "_it" + app;
    if(param.SAVE_SNAP_AS_VTK) {
        const std::string filename = basename + ".vtkhdf";
        VTKWriter vtk(mesh_->nelmnts, mesh_->ndof, mesh_->conn.data_handle(),
                      mesh_->globcoord.data_handle(), mesh_->SCALE_LENGTH);
        vtk.write_header_volume(filename, param.SNAPSHOT_HIGH_RESOLUTION);
        vtk.write_data_volume(buf.data(), "pressure", filename, param.SNAPSHOT_HIGH_RESOLUTION);
    }
    else {
        HDF5File fs(basename + ".h5", "w");
        fs.put_var("pressure", buf.data(), {mesh_->nelmnts, NGLLEM});
        fs.close();
    }
}

/**
 * @brief the state after this job's last step, OUTPUT_FILES/RESTART/westervelt_it<step>.h5
 *
 * The wrapped solver's checkpoint_blocks() are the whole state (D_beta is static), in
 * the layout of ASISolver::write_restart(). Collective.
 */
void WesterveltSolver::write_restart() const
{
    const SolverConfig &param = *param_;
    const int it = param.it_begin + param.nt - 1;
    const std::string filename = IO::RESTART_DIR +
        fmt::format("{}_it{:0{}d}.h5", IO::WESTERVELT_NAME, it, IO::FORMATTED_SNAPSHOT_BASE);

    const auto blocks = acsol->checkpoint_blocks();
    size_t n = 0;
    for(const auto &b : blocks) n += b.second;
    std::vector<Real> host(n);
    size_t off = 0;
    for(const auto &[ptr, len] : blocks) {
        detail::deep_copy(View(host.data() + off, len), View<const Real,1>(ptr, len));
        off += len;
    }

    if(mpi::rank() == 0) {
        IO::sys_mkdir(IO::OUTPUT_DIR);
        IO::sys_mkdir(IO::RESTART_DIR);
        fmt::print("\nwriting restart file {}\n", filename);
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

void WesterveltSolver::read_restart()
{
    const SolverConfig &param = *param_;
    const int it = param.it_begin - 1;
    const std::string filename = IO::RESTART_DIR +
        fmt::format("{}_it{:0{}d}.h5", IO::WESTERVELT_NAME, it, IO::FORMATTED_SNAPSHOT_BASE);
    const int nprocs = mpi::size();
    const std::string scheme = param.time_scheme_name();

    if(!std::filesystem::exists(filename)) {
        mpi::abort(fmt::format("simulation.it_begin = {} starts from {}, which does not "
                               "exist; run the job before it with simulation.save_restart = true\n",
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

    const auto blocks = acsol->checkpoint_blocks();
    size_t n = 0;
    for(const auto &b : blocks) n += b.second;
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

    size_t off = 0;
    for(const auto &[ptr, len] : blocks) {
        detail::deep_copy(View(ptr, len), View<const Real,1>(host.data() + off, len));
        off += len;
    }
    if(mpi::rank() == 0) fmt::print("\nstarting from restart file {}\n", filename);
}

} // namespace WaveSem3D
