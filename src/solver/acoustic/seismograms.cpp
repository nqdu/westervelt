#include "solver/acoustic/AcousticSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "solver/acoustic/seismogram_internal.hpp"

#include "kernels/seismograms.hpp"
#include "constants.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"

#include <cmath>
#include <fmt/format.h>
#include <fstream>
#include <type_traits>
#include <vector>

namespace WaveSem3D {

namespace {

void write_seismogram_h5(HDF5File &fs, const std::string &dset,
                         const Real *data, int npts,
                         int offset, int nt_save)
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

void write_seismogram_bin(std::fstream &fs, long &pos,
                          const std::string &name, const Real *data,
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

void AcousticSolver::compute_seismograms(int it)
{
    if(param_->NT_SEISMO <= 0 || nrecvs == 0) {
        return;
    }

    const int it1 = it % param_->NT_SEISMO;

    if(param_->SAVE_SEISMO_DISPL) {
        kernels::compute_seismogram_elemwise(it1, displ, recv_elemnts, recv_terms, seismo_d, gpu::GPU_MODE);
    }
    if(param_->SAVE_SEISMO_PRESSURE) {
        View<Real,2> ddchi_2d(ddchi.data_handle(), ndof, 1);
        View<Real,3> seismo_p_3d(seismo_p.data_handle(), seismo_p.extent(0), seismo_p.extent(1), 1);
        kernels::compute_seismogram_dof(it1, ddchi_2d, conn, recv_elemnts, recv_terms, seismo_p_3d, gpu::GPU_MODE);
    }
}

void AcousticSolver::write_seismograms(int it) const
{
    // NOTE: do NOT early-return on a per-rank nrecvs <= 0 here. nrecvs is local,
    // and the code below runs collectives (mpi::sum, the collective HDF5File
    // open/close in the serial fallback, and rank 0's per-rank mpi::recv loop),
    // so a receiver-less rank returning early deadlocks the others. Ranks with
    // no receivers must fall through and participate (they send nrecvs=0).
    if(param_->NT_SEISMO <= 0) {
        return;
    }
    if(!acoustic::detail::should_write_seismogram_chunk(it, param_->nt, param_->NT_SEISMO)) {
        return;
    }

    const auto chunk_info = acoustic::detail::get_seismogram_chunk_info(it, param_->nt, param_->NT_SEISMO);
    if(chunk_info.nt_save <= 0 || chunk_info.offset < 0) {
        return;
    }

    const bool use_h5 = param_->SEISMO_FORMAT_AS_H5;
    const int nt_save = chunk_info.nt_save;
    const int offset = chunk_info.offset;
    const bool first_chunk = chunk_info.first_chunk;

    const Real scale_displ = param_->SCALE_FORCE * std::pow(mesh_->SCALE_LENGTH, 2) / SCALE_MODULUS;
    const Real scale_pressure = param_->SCALE_FORCE * mesh_->SCALE_LENGTH;

    const bool save_d = param_->SAVE_SEISMO_DISPL;
    const bool save_p = param_->SAVE_SEISMO_PRESSURE;
    const int per_recv = ((save_d ? constants::NDIM : 0) + (save_p ? 1 : 0)) * nt_save;

    const int myrank = mpi::rank();
    const int nprocs = mpi::size();
    int nrecvs_glob = 0;
    mpi::sum(&nrecvs, &nrecvs_glob, 1, 0);

    // physical sample interval and time of this job's first sample: the config's dt,
    // and t0_ moved to global step it_begin, rescaled out of the solver's units
    const Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
    const Real delta_phys = param_->dt;
    const Real t0_phys = (t0_ + param_->it_begin * dt_) * scale_t;

    HDF5File fs;
    std::fstream fbin;
    // global header: [dt, t0, npts, nrecvs, it_begin], then the records
    long pos = 2 * static_cast<long>(sizeof(Real)) + 3 * static_cast<long>(sizeof(int));
    int phyid = static_cast<int>(MaterialType::FLUID);
    // a later job of a split run (it_begin > 0) writes its own file, named by its
    // first global step, so it does not overwrite the files of the jobs before it
    const std::string stem = IO::OUTPUT_DIR + "/seismograms_" + IO::PHYSICS_SUFFIX[phyid]
        + (param_->it_begin > 0 ? fmt::format("_it{:0{}d}", param_->it_begin, IO::FORMATTED_SNAPSHOT_BASE) : "");
    const std::string h5name = stem + ".h5";
    const std::string binname = stem + ".bin";
    if(use_h5) {
        
        if(first_chunk) {
            fs.open(h5name, "w");
            fs.create_group("header");
            fs.put_attr("header/delta", &delta_phys, 1);
            fs.put_attr("header/t0", &t0_phys, 1);
            fs.put_attr("header/npts", &param_->nt, 1);
            fs.put_attr("header/nrecvs", &nrecvs_glob, 1);
            fs.put_attr("header/it_begin", &param_->it_begin, 1);
        } else {
            fs.open(h5name, "rw");
        }
    } else if(myrank == 0) {
        if(first_chunk) {
            fbin.open(binname, std::ios::out | std::ios::binary | std::ios::trunc);
            fbin.write(reinterpret_cast<const char*>(&delta_phys), sizeof(Real));
            fbin.write(reinterpret_cast<const char*>(&t0_phys), sizeof(Real));
            fbin.write(reinterpret_cast<const char*>(&param_->nt), sizeof(int));
            fbin.write(reinterpret_cast<const char*>(&nrecvs_glob), sizeof(int));
            fbin.write(reinterpret_cast<const char*>(&param_->it_begin), sizeof(int));
        } else {
            fbin.open(binname, std::ios::in | std::ios::out | std::ios::binary);
        }
    }

    auto write_receiver = [&](const std::string &name, const Real *payload) {
        const Real *p = payload;

        if(save_d) {
            constexpr char comp[constants::NDIM] = {'X', 'Y', 'Z'};
            for(int idim = 0; idim < constants::NDIM; ++idim) {
                const std::string dset = name + ".BH" + comp[idim] + ".semd";
                if(use_h5) {
                    write_seismogram_h5(fs, dset, p, param_->nt, offset, nt_save);
                } else {
                    write_seismogram_bin(fbin, pos, dset, p, param_->nt, offset, nt_save, first_chunk);
                }
                p += nt_save;
            }
        }

        if(save_p) {
            const std::string dset = name + ".BXP.semp";
            if(use_h5) {
                write_seismogram_h5(fs, dset, p, param_->nt, offset, nt_save);
            } else {
                write_seismogram_bin(fbin, pos, dset, p, param_->nt, offset, nt_save, first_chunk);
            }
        }
    };

    auto pack_payload = [&](int ir, std::vector<Real> &payload) {
        payload.resize(per_recv);
        Real *p = payload.data();

        if(save_d) {
            detail::deep_copy(h_seismo_d, seismo_d);
            for(int idim = 0; idim < constants::NDIM; ++idim) {
                for(int t = 0; t < nt_save; ++t) {
                    p[t] = h_seismo_d(t, ir, idim) * scale_displ;
                }
                p += nt_save;
            }
        }

        if(save_p) {
            detail::deep_copy(h_seismo_p, seismo_p);
            for(int t = 0; t < nt_save; ++t) {
                // p = -chi_tt, matching the pressure snapshot convention.
                // Pack physical pressure once for both HDF5 and binary output.
                p[t] = -h_seismo_p(t, ir) * scale_pressure;
            }
        }
    };

    constexpr int TAG_N = 21001;
    constexpr int TAG_LEN = 21002;
    constexpr int TAG_NAME = 21003;
    constexpr int TAG_DATA = 21004;

    if(myrank == 0) {
        std::vector<Real> payload;
        for(int ir = 0; ir < nrecvs; ++ir) {
            pack_payload(ir, payload);
            write_receiver(recv_names[ir], payload.data());
        }

        for(int rank = 1; rank < nprocs; ++rank) {
            int nrecvs_rank = 0;
            mpi::recv(&nrecvs_rank, 1, rank, TAG_N);
            for(int ir = 0; ir < nrecvs_rank; ++ir) {
                int len = 0;
                mpi::recv(&len, 1, rank, TAG_LEN);
                std::string name(len, '\0');
                mpi::recv(name.data(), len, rank, TAG_NAME);

                std::vector<Real> payload_recv(per_recv);
                mpi::recv(payload_recv.data(), per_recv, rank, TAG_DATA);
                write_receiver(name, payload_recv.data());
            }
        }
    } else {
        std::vector<Real> payload;
        mpi::send(&nrecvs, 1, 0, TAG_N);
        for(int ir = 0; ir < nrecvs; ++ir) {
            int len = static_cast<int>(recv_names[ir].size());
            mpi::send(&len, 1, 0, TAG_LEN);
            mpi::send(recv_names[ir].data(), len, 0, TAG_NAME);

            pack_payload(ir, payload);
            mpi::send(payload.data(), per_recv, 0, TAG_DATA);
        }
    }

    if(use_h5) {
        fs.close();
    } else if(myrank == 0) {
        fbin.close();
    }
}

} // namespace WaveSem3D
