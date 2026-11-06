#include "solver/elastic/ElasticSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/seismograms.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "constants.hpp"
#include <cmath>
#include <fmt/format.h>


namespace WaveSem3D {

/**
 * @brief write one seismogram component into the h5 file, by rank 0 only
 *
 * The dataset is allocated with the full length (npts,1) on the first chunk,
 * and each call only writes the nt_save points of the current chunk into the
 * time slab [offset, offset + nt_save).
 *
 * @param fs       opened hdf5 file (valid on rank 0)
 * @param dset     dataset name
 * @param data     seismogram chunk, shape(nt_save)
 * @param npts     total number of time steps in the dataset
 * @param offset   time index of the first sample of this chunk
 * @param nt_save  number of samples in this chunk
 */
static void write_seismogram_h5(HDF5File &fs,const std::string &dset,
                                const Real *data,int npts,
                                int offset,int nt_save)
{
    hid_t h5type = std::is_same_v<Real,double> ? H5T_NATIVE_DOUBLE
                                               : H5T_NATIVE_FLOAT;

    // create (first chunk) or open the full-length dataset, shape(npts,1)
    hsize_t glob_dims[2] = {(hsize_t)npts,1};
    hid_t dset_id = fs.create_or_open_dataset(dset,2,h5type,glob_dims);

    // select the time slab written by the current chunk
    hsize_t start[2] = {(hsize_t)offset,0};
    hsize_t count[2] = {(hsize_t)nt_save,1};
    hid_t fspace = H5Dget_space(dset_id);
    H5Sselect_hyperslab(fspace,H5S_SELECT_SET,start,NULL,count,NULL);
    hid_t mspace = H5Screate_simple(2,count,NULL);

    // independent write by this (rank 0) process
    H5Dwrite(dset_id,h5type,mspace,fspace,H5P_DEFAULT,data);

    // close
    H5Sclose(mspace);
    H5Sclose(fspace);
    H5Dclose(dset_id);
}

/**
 * @brief write all enabled datasets of one receiver from a packed payload
 *
 * The payload is already scaled and laid out as contiguous time series
 * (nt_save samples each), in the order:
 *   [displ: idim=0..NDIM-1] [veloc: ...] [accel: ...] [strain: istr=0..5]
 * where only the enabled blocks are present.
 *
 * @param name receiver name (e.g. "NET.STA")
 */
static void write_receiver_h5(HDF5File &fs,const std::string &name,
                              const Real *payload,int npts,int offset,
                              int nt_save,bool save_d,bool save_v,
                              bool save_a,bool save_st)
{
    using constants::NDIM;
    constexpr char comp[NDIM] = {'X','Y','Z'};
    constexpr int voigt[3][3] = {
        {0, 5, 4},
        {5, 1, 3},
        {4, 3, 2}
    };

    const Real *p = payload;
    auto write_vec = [&](const char *tag) {
        for(int idim = 0; idim < NDIM; idim ++) {
            std::string dset = name + ".BH" + comp[idim] + tag;
            write_seismogram_h5(fs,dset,p,npts,offset,nt_save);
            p += nt_save;
        }
    };
    if(save_d) write_vec(".semd");
    if(save_v) write_vec(".semv");
    if(save_a) write_vec(".sema");

    if(save_st) {
        const Real *st = p; // strain block, 6 voigt series
        for(int i = 0; i < NDIM; i ++) {
        for(int j = i; j < NDIM; j ++) {
            std::string dset = name + ".BH" + comp[i] + comp[j] + ".sem.strain";
            write_seismogram_h5(fs,dset,st + voigt[i][j] * nt_save,
                                npts,offset,nt_save);
        }}
    }
}

/**
 * @brief write one seismogram component into the flat binary file, by rank 0 only
 *
 * The binary file layout mirrors the h5 file: a small global header followed by
 * one record per dataset, each laid out as
 *   [namelen(int)][name(namelen bytes)][data(npts Real)]
 * On the first chunk the record header (namelen + name) is written and the full
 * data region is reserved; every chunk seeks into the data region and writes the
 * nt_save samples at [offset, offset + nt_save).
 *
 * @param fs           opened binary file (valid on rank 0)
 * @param pos          running byte offset of the current record (updated in place)
 * @param name         dataset name
 * @param data         seismogram chunk, shape(nt_save)
 * @param npts         total number of time steps in the dataset
 * @param offset       time index of the first sample of this chunk
 * @param nt_save      number of samples in this chunk
 * @param first_chunk  whether this is the first chunk (write the record header)
 */
static void write_seismogram_bin(std::fstream &fs,long &pos,
                                 const std::string &name,const Real *data,
                                 int npts,int offset,int nt_save,bool first_chunk)
{
    const long name_field = (long)sizeof(int) + (long)name.size();

    // write [namelen][name] and reserve the data region on the first chunk
    if(first_chunk) {
        fs.seekp(pos);
        int len = (int)name.size();
        fs.write((const char*)&len,sizeof(int));
        fs.write(name.data(),name.size());
    }

    // write the current chunk into the reserved data region
    const long data_start = pos + name_field;
    fs.seekp(data_start + (long)offset * (long)sizeof(Real));
    fs.write((const char*)data,(long)nt_save * (long)sizeof(Real));

    // advance to the next record
    pos = data_start + (long)npts * (long)sizeof(Real);
}

/**
 * @brief write all enabled datasets of one receiver into the binary file
 *
 * Same packed payload layout and dataset naming as write_receiver_h5.
 */
static void write_receiver_bin(std::fstream &fs,long &pos,const std::string &name,
                               const Real *payload,int npts,int offset,
                               int nt_save,bool save_d,bool save_v,
                               bool save_a,bool save_st,bool first_chunk)
{
    using constants::NDIM;
    constexpr char comp[NDIM] = {'X','Y','Z'};
    constexpr int voigt[3][3] = {
        {0, 5, 4},
        {5, 1, 3},
        {4, 3, 2}
    };

    const Real *p = payload;
    auto write_vec = [&](const char *tag) {
        for(int idim = 0; idim < NDIM; idim ++) {
            std::string dset = name + ".BH" + comp[idim] + tag;
            write_seismogram_bin(fs,pos,dset,p,npts,offset,nt_save,first_chunk);
            p += nt_save;
        }
    };
    if(save_d) write_vec(".semd");
    if(save_v) write_vec(".semv");
    if(save_a) write_vec(".sema");

    if(save_st) {
        const Real *st = p; // strain block, 6 voigt series
        for(int i = 0; i < NDIM; i ++) {
        for(int j = i; j < NDIM; j ++) {
            std::string dset = name + ".BH" + comp[i] + comp[j] + ".sem.strain";
            write_seismogram_bin(fs,pos,dset,st + voigt[i][j] * nt_save,
                                 npts,offset,nt_save,first_chunk);
        }}
    }
}


/**
 * @brief write seismograms in sac or txt format
 * 
 * @param it time step index
 */
void ElasticSolver::
write_seismograms(int it) const
{
    const bool use_h5 = param_->SEISMO_FORMAT_AS_H5;

    // get length and sanity check
    if((it + 1) % param_->NT_SEISMO != 0 && it != param_->nt-1) {
        return;
    }

    // chunk geometry: offset is the last NT_SEISMO boundary, nt_save the number
    // of samples since it. For a full chunk this is NT_SEISMO; for the final
    // partial chunk (nt not a multiple of NT_SEISMO) it is the remainder. Using
    // (nt - it) here would collapse the final partial chunk to a single sample.
    const int chunk_offset = (it / param_->NT_SEISMO) * param_->NT_SEISMO;
    int nt_save = (it + 1) - chunk_offset;

    using constants::NDIM;

    // scaling factors
    Real scale_displ = param_->SCALE_FORCE * std::pow(mesh_->SCALE_LENGTH,2) / (SCALE_MODULUS);
    Real scale_t = mesh_->SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
    Real scale_veloc = scale_displ / scale_t;
    Real scale_accel = scale_veloc / scale_t;

    // mpi info
    int myrank = mpi::rank();
    int nprocs = mpi::size();

    // total number of receivers across all ranks (for the header)
    int nrecvs_glob = 0;
    mpi::sum(&nrecvs,&nrecvs_glob,1,0);

    // which components are saved, and the packed payload size per receiver
    const bool sd = param_->SAVE_SEISMO_DISPL, sv = param_->SAVE_SEISMO_VELOC,
               sa = param_->SAVE_SEISMO_ACCEL, sst = param_->SAVE_SEISMO_STRAIN;
    const int nvec = (sd ? 1 : 0) + (sv ? 1 : 0) + (sa ? 1 : 0);
    const int per_recv = (nvec * NDIM + (sst ? 6 : 0)) * nt_save;

    // time index of the first sample of the current chunk
    const int offset = chunk_offset;
    const bool first_chunk = (chunk_offset == 0);

    // Stage each chunk once, not once per receiver. Dense boundary-trace
    // recordings otherwise repeat a full device-to-host transfer per station.
    if(sd) detail::deep_copy(h_seismo_d, seismo_d);
    if(sv) detail::deep_copy(h_seismo_v, seismo_v);
    if(sa) detail::deep_copy(h_seismo_a, seismo_a);
    if(sst) detail::deep_copy(h_seismo_st, seismo_st);

    // pack one local receiver into a scaled, contiguous payload buffer
    auto pack = [&](int ir,std::vector<Real> &out) {
        out.resize(per_recv);
        Real *p = out.data();
        #define PACK_VEC(seismo,scale) do { \
            for(int idim = 0; idim < NDIM; idim ++) { \
                for(int t = 0; t < nt_save; t ++) p[t] = h_##seismo(t,ir,idim) * (scale); \
                p += nt_save; } \
        } while(0)
        if(sd) PACK_VEC(seismo_d,scale_displ);
        if(sv) PACK_VEC(seismo_v,scale_veloc);
        if(sa) PACK_VEC(seismo_a,scale_accel);
        #undef PACK_VEC
        if(sst) {
            for(int istr = 0; istr < 6; istr ++) {
                for(int t = 0; t < nt_save; t ++) p[t] = h_seismo_st(t,ir,istr);
                p += nt_save;
            }
        }
    };

    // physical sample interval and time of this job's first sample: the config's dt,
    // and t0_ moved to global step it_begin, rescaled out of the solver's units
    const Real delta_phys = param_->dt;
    const Real t0_phys = (t0_ + param_->it_begin * dt_) * scale_t;

    // open the output file (h5 or flat binary)
    HDF5File fs;
    std::fstream fbin;
    int phyid = static_cast<int>(MaterialType::SOLID);
    // a later job of a split run (it_begin > 0) writes its own file, named by its
    // first global step, so it does not overwrite the files of the jobs before it
    const std::string stem = IO::OUTPUT_DIR + "/seismograms_" + IO::PHYSICS_SUFFIX[phyid]
        + (param_->it_begin > 0 ? fmt::format("_it{:0{}d}", param_->it_begin, IO::FORMATTED_SNAPSHOT_BASE) : "");
    const std::string h5name = stem + ".h5";
    const std::string binname = stem + ".bin";
    // running byte offset of the current binary record (after the global header)
    long pos = 2 * (long)sizeof(Real) + 3 * (long)sizeof(int);
    if(use_h5) {
        // HDF5File open/create_group/put_attr are collective: in serial HDF5 the
        // file ops run on rank 0, but every rank must enter the internal
        // MPI_Barrier, so ALL ranks must call them (not just rank 0), otherwise
        // rank 0 deadlocks at the barrier for np > 1.
        if(first_chunk) {
            fs.open(h5name,"w");

            // write some meta info
            fs.create_group("header");
            fs.put_attr("header/delta",&delta_phys,1);
            fs.put_attr("header/t0",&t0_phys,1);
            fs.put_attr("header/npts",&param_->nt,1);
            fs.put_attr("header/nrecvs",&nrecvs_glob,1);
            fs.put_attr("header/it_begin", &param_->it_begin, 1);
        }
        else {
            fs.open(h5name,"rw");
        }
    }
    else if(myrank == 0) {
        // the flat binary path is a plain rank-0 std::fstream (no MPI)
        if(first_chunk) {
            fbin.open(binname,
                      std::ios::out | std::ios::binary | std::ios::trunc);

            // global header: [dt, t0, npts, nrecvs, it_begin]
            fbin.write((const char*)&delta_phys,sizeof(Real));
            fbin.write((const char*)&t0_phys,sizeof(Real));
            fbin.write((const char*)&param_->nt,sizeof(int));
            fbin.write((const char*)&nrecvs_glob,sizeof(int));
            fbin.write((const char*)&param_->it_begin,sizeof(int));
        }
        else {
            fbin.open(binname,
                      std::ios::in | std::ios::out | std::ios::binary);
        }
    }

    // unified per-receiver writer (rank 0 only)
    auto write_receiver = [&](const std::string &name,const Real *payload) {
        if(use_h5) {
            write_receiver_h5(fs,name,payload,param_->nt,offset,nt_save,sd,sv,sa,sst);
        }
        else {
            write_receiver_bin(fbin,pos,name,payload,param_->nt,offset,nt_save,
                               sd,sv,sa,sst,first_chunk);
        }
    };

    // tags for point-to-point communication
    constexpr int TAG_N = 1000, TAG_LEN = 1001, TAG_NAME = 1002, TAG_DATA = 1003;

    if(myrank == 0) {
        std::vector<Real> payload;

        // write rank 0's own receivers
        for(int ir = 0; ir < nrecvs; ir ++) {
            pack(ir,payload);
            write_receiver(recv_names[ir],payload.data());
        }

        // receive the other ranks' chunks and write them
        for(int src = 1; src < nprocs; src ++) {
            int rn = 0;
            mpi::recv(&rn,1,src,TAG_N);
            for(int ir = 0; ir < rn; ir ++) {
                int len = 0;
                mpi::recv(&len,1,src,TAG_LEN);
                std::string name(len,'\0');
                mpi::recv(name.data(),len,src,TAG_NAME);
                payload.resize(per_recv);
                mpi::recv(payload.data(),per_recv,src,TAG_DATA);
                write_receiver(name,payload.data());
            }
        }
    }
    else {
        // send local receivers' chunks to rank 0
        std::vector<Real> payload;
        mpi::send(&nrecvs,1,0,TAG_N);
        for(int ir = 0; ir < nrecvs; ir ++) {
            int len = (int)recv_names[ir].size();
            mpi::send(&len,1,0,TAG_LEN);
            mpi::send(recv_names[ir].data(),len,0,TAG_NAME);
            pack(ir,payload);
            mpi::send(payload.data(),per_recv,0,TAG_DATA);
        }
    }

    // close file (HDF5File::close is collective, so all ranks call it;
    // the binary file is a rank-0-only stream)
    if(use_h5) {
        fs.close();
    }
    else if(myrank == 0) {
        fbin.close();
    }
}

/**
 * @brief compute seismograms of each station at current time
 *
 * @param it current time index
 * @param ibool connectivity matrix, shape(nelmnts,NGLLEM)
 */
void ElasticSolver::
compute_seismograms(int it)
{
    if(nrecvs == 0) return;
    int it1 = it % param_->NT_SEISMO; // index within the current chunk

    if(param_->SAVE_SEISMO_DISPL) {
        kernels::compute_seismogram_dof(it1, displ, conn, recv_elemnts, recv_terms, seismo_d, gpu::GPU_MODE);
    }
    if(param_->SAVE_SEISMO_VELOC) {
        kernels::compute_seismogram_dof(it1, veloc, conn, recv_elemnts, recv_terms, seismo_v, gpu::GPU_MODE);
    }
    if(param_->SAVE_SEISMO_ACCEL) {
        kernels::compute_seismogram_dof(it1, accel, conn, recv_elemnts, recv_terms, seismo_a, gpu::GPU_MODE);
    }

    // save strains if required
    if(param_->SAVE_SEISMO_STRAIN) {
        kernels::compute_seismogram_elemwise(it1, strain, recv_elemnts, recv_terms, seismo_st, gpu::GPU_MODE);
    }
}

} // namespace WaveSem3D