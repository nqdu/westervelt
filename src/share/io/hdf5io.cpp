#include "share/io/hdf5io.hpp"

#include <mpi.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <iostream>
#include <cstring>

// macros for hdf5 error handling
#define CHECK_HDF5_STATUS(status) { \
    if (status < 0) { \
        std::cerr << "HDF5 error at line " << __LINE__ << std::endl; \
        MPI_Abort(MPI_COMM_WORLD, status); \
    } \
}   


namespace WaveSem3D
{

namespace {

// send_large()/recv_large() serve only the serial-HDF5 fallbacks below
#ifndef H5_HAVE_PARALLEL

#if MPI_VERSION < 4
// largest piece send_large()/recv_large() put in one MPI call without MPI-4
constexpr int64_t kMaxChunkBytes = int64_t(1) << 30;   // 1 GiB, well inside INT_MAX

/** @brief elements of `type` per piece: kMaxChunkBytes worth, at least one */
int64_t chunk_elems(MPI_Datatype type)
{
    int type_size = 0;
    MPI_Type_size(type, &type_size);
    return std::max<int64_t>(1, kMaxChunkBytes / std::max(type_size, 1));
}
#endif

/**
 * @brief MPI_Send with a 64-bit element count, standing in for MPI-4's MPI_Send_c
 *
 * The count argument of MPI_Send is an int, so a single message cannot carry
 * more than INT_MAX elements. The serial-HDF5 paths below move one rank's whole
 * slab of a dataset in one message, and casting a count over INT_MAX to int
 * wraps it: negative, and MPI rejects the call; positive, and MPI silently
 * moves a fraction of the data (jacomat on 2 ranks of a 2.3M-element mesh came
 * through as zeros past the first 0.9 GB).
 *
 * With an MPI-4 library this is MPI_Send_c. Otherwise the message goes out as
 * consecutive pieces of at most kMaxChunkBytes, all with the same tag:
 * messages between one pair of ranks on one communicator and tag are
 * non-overtaking, so recv_large() receives them in order.
 */
int send_large(const void *buf, int64_t count, MPI_Datatype type,
               int dest, int tag, MPI_Comm comm)
{
#if MPI_VERSION >= 4
    return MPI_Send_c(buf, (MPI_Count)count, type, dest, tag, comm);
#else
    MPI_Aint lb, extent;
    MPI_Type_get_extent(type, &lb, &extent);
    const int64_t step = chunk_elems(type);
    const char *p = static_cast<const char *>(buf);
    int64_t sent = 0;
    do {   // at least one message, so a zero-length send still matches its receive
        const int n = (int)std::min(step, count - sent);
        const int err = MPI_Send(p + sent * extent, n, type, dest, tag, comm);
        if(err != MPI_SUCCESS) return err;
        sent += n;
    } while(sent < count);
    return MPI_SUCCESS;
#endif
}

/** @brief MPI_Recv counterpart of send_large(); same count, type and tag as the send */
int recv_large(void *buf, int64_t count, MPI_Datatype type,
               int source, int tag, MPI_Comm comm)
{
#if MPI_VERSION >= 4
    return MPI_Recv_c(buf, (MPI_Count)count, type, source, tag, comm, MPI_STATUS_IGNORE);
#else
    MPI_Aint lb, extent;
    MPI_Type_get_extent(type, &lb, &extent);
    const int64_t step = chunk_elems(type);
    char *p = static_cast<char *>(buf);
    int64_t received = 0;
    do {
        const int n = (int)std::min(step, count - received);
        const int err = MPI_Recv(p + received * extent, n, type, source, tag, comm,
                                 MPI_STATUS_IGNORE);
        if(err != MPI_SUCCESS) return err;
        received += n;
    } while(received < count);
    return MPI_SUCCESS;
#endif
}

#endif // !H5_HAVE_PARALLEL

} // namespace

/**
 * @brief Opens an existing dataset or creates a new one if it does not exist.
 *
 * This function checks if a dataset with the given name exists in the file.
 * If it exists, it opens and returns its identifier. Otherwise, it creates
 * a new dataset with the specified dimensions and datatype.
 *
 * @param file         HDF5 file identifier.
 * @param dset_name    Name of the dataset.
 * @param ndims        Number of dimensions.
 * @param h5type       HDF5 datatype identifier.
 * @param global_dims  Array specifying the size of each dimension.
 * @return hid_t       Dataset identifier on success, negative value on failure.
 */
hid_t HDF5File::create_or_open_dataset(
    const std::string &dname,
    int ndims, hid_t h5type, const hsize_t *global_dims)
{
    const char *dset_name = dname.c_str();
    if (H5Lexists(file_id, dset_name, H5P_DEFAULT) > 0)
        return H5Dopen2(file_id, dset_name, H5P_DEFAULT);

    hid_t space = H5Screate_simple(ndims, global_dims, NULL);
    CHECK_HDF5_STATUS(space);

    hid_t dcpl = H5P_DEFAULT;

    hid_t dset = H5Dcreate2(file_id, dset_name, h5type, space,
                            H5P_DEFAULT, dcpl, H5P_DEFAULT);
    CHECK_HDF5_STATUS(dset);
    H5Sclose(space);
    return dset;
}

/**
 * @brief Opens an existing group or creates a new one if it does not exist.
 * 
 * @param file HDF5 file id
 * @param group_name group name
 * @return hid_t group id
 */
void HDF5File::create_group(const std::string &group_name)
{
    // Track (and index) link creation order on every group. The VTKHDF
    // PartitionedDataSetCollection reader iterates the Assembly group's links in
    // HDF5 creation order (H5_INDEX_CRT_ORDER); without these flags the group has
    // no creation-order index and H5Literate fails ("no creation order index to
    // query"), which is what ParaView reports. Harmless for all other groups.
    hid_t gcpl = H5Pcreate(H5P_GROUP_CREATE);
    CHECK_HDF5_STATUS(H5Pset_link_creation_order(
        gcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED));

#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5: all ranks can create groups
    hid_t group = H5Gcreate2(file_id, group_name.c_str(), H5P_DEFAULT, gcpl, H5P_DEFAULT);
    CHECK_HDF5_STATUS(group);
    CHECK_HDF5_STATUS(H5Gclose(group));
#else
    // Serial HDF5: only rank 0 creates groups
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    if(myrank == 0) {
        hid_t group = H5Gcreate2(file_id, group_name.c_str(), H5P_DEFAULT, gcpl, H5P_DEFAULT);
        CHECK_HDF5_STATUS(group);
        CHECK_HDF5_STATUS(H5Gclose(group));
    }

    MPI_Barrier(MPI_COMM_WORLD);
#endif

    CHECK_HDF5_STATUS(H5Pclose(gcpl));
}

void HDF5File::delete_group(const std::string &group_name)
{
#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5: all ranks can delete groups
    CHECK_HDF5_STATUS(H5Ldelete(file_id, group_name.c_str(), H5P_DEFAULT));
#else
    // Serial HDF5: only rank 0 deletes groups
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    
    if(myrank == 0) {
        CHECK_HDF5_STATUS(H5Ldelete(file_id, group_name.c_str(), H5P_DEFAULT));
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

// Pretty-print all still-open HDF5 objects for a file.
static void 
display_open_objects(hid_t file_id, const char* tag,int myrank)
{

    // How many objects (incl. the file itself) are open?
    ssize_t total = H5Fget_obj_count(file_id, H5F_OBJ_ALL);
    if (total < 0) { perror("H5Fget_obj_count"); return; }

    if (total <= 1) return; // only the file is open
    if (myrank == 0) printf("[HDF5] %s: open object count = %zd\n", tag ? tag : "", total);

    // Fetch their IDs
    hid_t ids[1024];
    ssize_t n = H5Fget_obj_ids(file_id, H5F_OBJ_ALL, (int) (sizeof(ids)/sizeof(ids[0])), ids);
    if (n < 0) { perror("H5Fget_obj_ids"); return; }

    for (ssize_t i = 0; i < n; ++i) {
        H5I_type_t t = H5Iget_type(ids[i]);

        char name[512];
        ssize_t len = H5Iget_name(ids[i], name, (int)sizeof(name));
        if (len < 0) name[0] = '\0';

        const char* tname =
            t == H5I_FILE       ? "FILE" :
            t == H5I_GROUP      ? "GROUP" :
            t == H5I_DATASET    ? "DATASET" :
            t == H5I_DATATYPE   ? "DATATYPE" :
            t == H5I_DATASPACE  ? "DATASPACE" :
            t == H5I_ATTR       ? "ATTRIBUTE" :
            t == H5I_GENPROP_LST? "PLIST" :
#ifdef H5I_MAP
            t == H5I_MAP        ? "MAP" :
#endif
            "OTHER";

        // Ref count can hint at double-opens
        int refs = H5Iget_ref(ids[i]);
        if (myrank == 0) {
            printf("  OPEN: %-9s id=%ld refs=%d name='%s'\n",
                   tname, (long)ids[i], refs, (len > 0 ? name : ""));
        }
    }
}


/**
 * @brief release all resources for this HDF5 file
 * 
 */
void HDF5File::close()
{
#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5: all ranks close their file handles
    display_open_objects(file_id, "Before closing file", 0);
    CHECK_HDF5_STATUS(H5Fclose(file_id));
#else
    // Serial HDF5: only rank 0 closes the file
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    
    if(myrank == 0) {
        display_open_objects(file_id, "Before closing file", 0);
        CHECK_HDF5_STATUS(H5Fclose(file_id));
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

/**
 * @brief open a HDF5 file with serial fallback support
 * 
 * @param filename filename of this HDF5 file
 * @param mode open mode, "r": readonly, "w": create new one, "rw":read and write 
 */
void HDF5File::open(const std::string &filename,const std::string &mode)
{
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    
    // Check if mode is valid
    if(!(mode == "r" || mode == "w" || mode == "rw")) {
        if(myrank == 0) printf("HDF5 openning mode should be one of [r,w,rw]!\n");
        exit(1);
    }

    // Ensure all ranks are synchronized before opening file
    MPI_Barrier(MPI_COMM_WORLD);
    
    // Try to use parallel HDF5 if available, otherwise fall back to serial I/O
    hid_t plist_id = H5Pcreate(H5P_FILE_ACCESS);
    
#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5 is available
    H5Pset_fapl_mpio(plist_id, MPI_COMM_WORLD, MPI_INFO_NULL);
    
    if(mode == "w"){
        file_id = H5Fcreate(filename.data(), H5F_ACC_TRUNC, H5P_DEFAULT, plist_id);
    }
    else if(mode == "r"){
        file_id = H5Fopen(filename.data(), H5F_ACC_RDONLY, plist_id);
    }
    else{
        file_id = H5Fopen(filename.data(), H5F_ACC_RDWR, plist_id);
    }
#else
    // Serial HDF5 - only rank 0 opens the file initially
    file_id = H5I_INVALID_HID;  // Initialize for all ranks
    
    if(myrank == 0) {
        if(mode == "w"){
            file_id = H5Fcreate(filename.data(), H5F_ACC_TRUNC, H5P_DEFAULT, plist_id);
        }
        else if(mode == "r"){
            file_id = H5Fopen(filename.data(), H5F_ACC_RDONLY, plist_id);
        }
        else{
            file_id = H5Fopen(filename.data(), H5F_ACC_RDWR, plist_id);
        }
        
        if(file_id == H5I_INVALID_HID) {
            printf("cannot open file %s\n", filename.data());
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }
    
    // Broadcast whether open succeeded (don't broadcast hid_t itself,
    // it's only valid on rank 0 for serial HDF5)
    int open_ok = (myrank == 0) ? (file_id != H5I_INVALID_HID ? 1 : 0) : 0;
    MPI_Bcast(&open_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    if(!open_ok) {
        if(myrank == 0) printf("cannot open file %s\n", filename.data());
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
#endif

    H5Pclose(plist_id);
    MPI_Barrier(MPI_COMM_WORLD);
}

/**
 * @brief constructor with filename and mode
 * 
 * @param filename filename of this HDF5 file
 * @param mode open mode, "r": readonly, "w": create new one, "rw":read and write 
 */
HDF5File::HDF5File(const std::string &filename,const std::string &mode)
{
    this -> open(filename,mode);
}

/**
 * @brief inquire variable information from hdf5 file
 * 
 * @param dataname dataset name
 * @param dset dataset handle
 * @param dims dataset dimensions
 */
hid_t HDF5File::
inquire_var(const std::string &dataname,
            std::vector<hsize_t> &dims) const
{
#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5: all ranks can inquire
    auto dset = H5Dopen(this->file_id,dataname.c_str(),H5P_DEFAULT);
    if(dset < 0) {
        return dset;
    }

    // get dataspace
    hid_t space = H5Dget_space(dset);
    int ndims = H5Sget_simple_extent_ndims(space);
    dims.resize(ndims);
    H5Sget_simple_extent_dims(space,dims.data(),NULL);
    H5Sclose(space);

    return dset;
#else
    // Serial HDF5: only rank 0 inquires, then broadcasts
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    
    hid_t dset = H5I_INVALID_HID;
    int ndims = 0;
    
    if(myrank == 0) {
        dset = H5Dopen(this->file_id,dataname.c_str(),H5P_DEFAULT);
        if(dset >= 0) {
            // get dataspace
            hid_t space = H5Dget_space(dset);
            ndims = H5Sget_simple_extent_ndims(space);
            dims.resize(ndims);
            H5Sget_simple_extent_dims(space,dims.data(),NULL);
            H5Sclose(space);
        }
    }
    
    // Broadcast whether dataset was found and its dimensions
    int dset_ok = (myrank == 0 && dset >= 0) ? 1 : 0;
    MPI_Bcast(&dset_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&ndims, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    if(!dset_ok) {
        return H5I_INVALID_HID;
    }
    
    if(ndims > 0) {
        dims.resize(ndims);
        MPI_Bcast(dims.data(), ndims * (int)sizeof(hsize_t), MPI_BYTE, 0, MPI_COMM_WORLD);
    }
    
    return dset;
#endif
}

/**
 * @brief does `dataname` exist? fills `dims` if so, and closes the handle
 *
 * inquire_var hands back an OPEN dataset. A caller that only wants to know
 * whether the dataset is there would otherwise leak it, and an open object keeps
 * the whole file open -- so a later H5Fcreate on that path fails with "unable to
 * truncate a file which is already open".
 *
 * In the serial-HDF5 fallback inquire_var returns a valid hid on rank 0 only,
 * while `dims` is broadcast to everyone; both are handled here.
 */
bool HDF5File::
has_var(const std::string &dataname, std::vector<hsize_t> &dims) const
{
    dims.clear();
    hid_t dset = this->inquire_var(dataname, dims);
    if(dset >= 0) {
        H5Dclose(dset);
    }
    return !dims.empty();
}

/**
 * @brief inquire all object names in a group
 * 
 * @param groupname group name
 * @param obj_names output object names
 */
void HDF5File::
inquire_grp(const std::string &groupname,
            std::vector<std::string> &obj_names) const
{
    obj_names.clear();

#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5: all ranks can inquire
    if (H5Lexists(file_id, groupname.c_str(), H5P_DEFAULT) <= 0) return;

    auto grp = H5Gopen(this->file_id, groupname.c_str(), H5P_DEFAULT);
    if(grp < 0) return;

    hsize_t num_objs;
    H5Gget_num_objs(grp, &num_objs);

    for(hsize_t i = 0; i < num_objs; i++) {
        ssize_t name_len = H5Gget_objname_by_idx(grp, i, NULL, 0);
        if(name_len < 0) {
            obj_names.clear();
            H5Gclose(grp);
            return;
        }

        std::vector<char> buffer(name_len + 1);
        H5Gget_objname_by_idx(grp, i, buffer.data(), name_len + 1);
        obj_names.emplace_back(buffer.data(), name_len);
    }

    H5Gclose(grp);
#else
    // Serial HDF5: only rank 0 inquires, then broadcasts
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    int num_names = 0;

    if(myrank == 0) {
        if (H5Lexists(file_id, groupname.c_str(), H5P_DEFAULT) > 0) {
            auto grp = H5Gopen(this->file_id, groupname.c_str(), H5P_DEFAULT);
            if(grp >= 0) {
                hsize_t num_objs;
                H5Gget_num_objs(grp, &num_objs);

                for(hsize_t i = 0; i < num_objs; i++) {
                    ssize_t name_len = H5Gget_objname_by_idx(grp, i, NULL, 0);
                    if(name_len < 0) {
                        obj_names.clear();
                        break;
                    }

                    std::vector<char> buffer(name_len + 1);
                    H5Gget_objname_by_idx(grp, i, buffer.data(), name_len + 1);
                    obj_names.emplace_back(buffer.data(), name_len);
                }

                H5Gclose(grp);
            }
        }
        num_names = (int)obj_names.size();
    }

    // Broadcast number of names
    MPI_Bcast(&num_names, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if(myrank != 0) {
        obj_names.resize(num_names);
    }

    // Broadcast each name
    for(int i = 0; i < num_names; i++) {
        int name_len = (myrank == 0) ? (int)obj_names[i].length() : 0;
        MPI_Bcast(&name_len, 1, MPI_INT, 0, MPI_COMM_WORLD);

        std::vector<char> buffer(name_len);
        if(myrank == 0) {
            std::memcpy(buffer.data(), obj_names[i].data(), name_len);
        }
        MPI_Bcast(buffer.data(), name_len, MPI_CHAR, 0, MPI_COMM_WORLD);

        if(myrank != 0) {
            obj_names[i] = std::string(buffer.data(), name_len);
        }
    }
#endif
}

/**
 * @brief select the hyperslab [start, start + count) of fspace (mspace already
 * spans count). An empty slab, e.g. the non-writer ranks of a put_var with a
 * writer rank, selects nothing in both dataspaces instead: HDF5 2.x rejects a
 * zero-count hyperslab starting at the dataset extent ("selection + offset not
 * within extent").
 */
static void
select_slab(hid_t fspace, hid_t mspace, int ndims,
            const hsize_t *start, const hsize_t *count)
{
    hsize_t n = 1;
    for(int i = 0; i < ndims; i++) n *= count[i];
    if(n == 0) {
        CHECK_HDF5_STATUS(H5Sselect_none(fspace));
        CHECK_HDF5_STATUS(H5Sselect_none(mspace));
        return;
    }
    CHECK_HDF5_STATUS(H5Sselect_hyperslab(fspace, H5S_SELECT_SET, start, NULL, count, NULL));
}

/**
 * @brief get the start and count for each dimension of a distributed array, only the shape[0] can be different
 * 
 * @param ndims number of dimensions
 * @param local_shape shape of each dimension on this proc
 * @param dataset dataset name, for error message
 * @param out_rank only output shape by this rank, < 0 for all ranks
 * @param start output start for each dimension, shape (ndims)
 * @param count output count for each dimension, shape (ndims)
 * 
 * @return std::vector<hsize_t> global shape
 */
static std::vector<hsize_t>
get_slab_loc(
    int ndims,const hsize_t *local_shape,
    const std::string &dataset,int out_rank,
    hsize_t *start, hsize_t *count
)
{
    // mpi info 
    int nprocs,myrank;
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD,&myrank);

    // allocae space for shape at all procs
    std::vector<hsize_t> shape_all(nprocs*ndims); // shape(nprocs,ndims)

    // get shape of all procs
    const MPI_Datatype mysize_t = MPI_UINT64_T;
    MPI_Allgather(local_shape,ndims,mysize_t,shape_all.data(),
                    ndims,mysize_t,MPI_COMM_WORLD);
    
    // only keep first dimension of out_rank 
    if(out_rank >= 0 && out_rank < nprocs) {
        for(int i = 0; i < nprocs;i ++) {
            if(i == out_rank) continue;
            shape_all[i*ndims] = 0;
        }
    }

    // check shape[1:] are the same for all procs
    bool flag = true;
    for(int idim = 1; idim < ndims; idim ++) {
        for(int i = 0; i< nprocs;i++) {
            if(shape_all[i*ndims + idim] != shape_all[idim]) {
                flag = false;
                break;
            }
        }
    }
    if(!flag) {
        printf("the shape[1:] of dataset %s should be same for each proc!\n",dataset.data());
        printf("shape for each proc:\n");
        for(int idim = 1; idim < ndims; idim ++) {
            printf("shape [%d] :\n",idim);
            for(int i = 0; i< nprocs;i++) {
                printf("%llu ",(unsigned long long)shape_all[i*ndims + idim]);
            }
            printf("\n");
        }
        exit(-1);
    }

    // get global shape 
    std::vector<hsize_t> dim_all(ndims,0);
    dim_all[0] = 0;
    for(int i = 0; i < nprocs;i ++) dim_all[0] += shape_all[i*ndims];
    for(int i = 1; i < ndims; i ++) dim_all[i] = shape_all[i];

    hsize_t offset = 0;
    for(int i = 0;i < myrank;i++){
        offset += shape_all[i*ndims];
    }

    // count[0] from shape_all, i.e. 0 on the ranks out_rank excludes (their
    // local_shape[0] would select past the dataset extent)
    for (int i = 0; i < ndims; ++i) {
        start[i] = (i == 0 ? offset : 0);
        count[i] = (i == 0 ? shape_all[myrank*ndims] : dim_all[i]);
    }

    return dim_all;
}


/**
 * @brief write multi-dimensional data to hdf5 file with serial fallback for non-parallel HDF5
 * 
 * @param dataname dataset name
 * @param data output data
 * @param shape  shape of each dimension, int 
 * @param hdtype hdf5 datatype
 * @param writer_rank only write data by this rank, other ranks will skip writing. If < 0 all rank will participate
 */
void HDF5File::
put_var_impl(const std::string &dataname,const void *data,
         int ndims,const hsize_t *shape,hid_t hdtype,int writer_rank)
{
    // mpi info
    int nprocs,myrank;
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD,&myrank);

#ifdef WSEM_DEBUG
    if(myrank == 0) {
        printf("Writing dataset %s ...\n",dataname.data());
    }
#endif

    hsize_t start[H5S_MAX_RANK], count[H5S_MAX_RANK];
    auto glob_dims = get_slab_loc(ndims,shape,dataname,writer_rank,start,count);

#ifdef H5_HAVE_PARALLEL
    // Use parallel HDF5
    
    // open or create dataset to write
    hid_t dset = this->create_or_open_dataset(dataname, ndims, hdtype, glob_dims.data());
    CHECK_HDF5_STATUS(dset);

    // select hyperslabs 
    hid_t fspace = H5Dget_space(dset);
    hid_t mspace = H5Screate_simple(ndims, count, NULL);
    select_slab(fspace, mspace, ndims, start, count);

    hid_t dxpl = H5Pcreate(H5P_DATASET_XFER);
    H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_COLLECTIVE);
    herr_t st = H5Dwrite(dset, hdtype, mspace, fspace, dxpl, data);
    CHECK_HDF5_STATUS(st);

    // close space
    CHECK_HDF5_STATUS(H5Pclose(dxpl));
    CHECK_HDF5_STATUS(H5Sclose(mspace));
    CHECK_HDF5_STATUS(H5Sclose(fspace));
    CHECK_HDF5_STATUS(H5Dclose(dset));
    
#else
    // Serial HDF5 fallback: rank 0 writes everything, but without gathering the
    // whole array into rank 0's memory. Instead loop over each rank, receive its
    // slab, and write it directly to its hyperslab in the file.

    size_t elem_size = H5Tget_size(hdtype);

    // number of bytes this rank contributes (0 for ranks excluded by writer_rank)
    hsize_t local_nelems = 1;
    for(int i = 0; i < ndims; i++) {
        local_nelems *= count[i];
    }
    size_t local_bytes = local_nelems * elem_size;

    // rank 0 creates/opens the dataset
    hid_t dset = H5I_INVALID_HID;
    if(myrank == 0) {
        dset = this->create_or_open_dataset(dataname, ndims, hdtype, glob_dims.data());
        CHECK_HDF5_STATUS(dset);
    }

    // process each rank sequentially
    for(int irank = 0; irank < nprocs; irank++) {
        // skip ranks excluded by writer_rank
        if(writer_rank >= 0 && irank != writer_rank) continue;

        // rank irank (!=0) sends its slab (start/count from get_slab_loc, then data)
        if(myrank == irank && irank != 0) {
            MPI_Send(start, ndims, MPI_UINT64_T, 0, 2, MPI_COMM_WORLD);
            MPI_Send(count, ndims, MPI_UINT64_T, 0, 3, MPI_COMM_WORLD);
            send_large(data, (int64_t)local_bytes, MPI_BYTE, 0, 4, MPI_COMM_WORLD);
        }

        // rank 0 obtains this rank's slab and writes it
        if(myrank == 0) {
            hsize_t rank_start[H5S_MAX_RANK], rank_count[H5S_MAX_RANK];
            const void *src;
            std::vector<char> recv_buffer;

            if(irank == 0) {
                std::memcpy(rank_start, start, ndims * sizeof(hsize_t));
                std::memcpy(rank_count, count, ndims * sizeof(hsize_t));
                src = data;
            } else {
                MPI_Recv(rank_start, ndims, MPI_UINT64_T, irank, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Recv(rank_count, ndims, MPI_UINT64_T, irank, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                hsize_t rank_nelems = 1;
                for(int i = 0; i < ndims; i++) {
                    rank_nelems *= rank_count[i];
                }
                recv_buffer.resize(rank_nelems * elem_size);
                recv_large(recv_buffer.data(), (int64_t)(rank_nelems * elem_size), MPI_BYTE,
                           irank, 4, MPI_COMM_WORLD);
                src = recv_buffer.data();
            }

            // select this rank's hyperslab and write it directly
            hid_t fspace = H5Dget_space(dset);
            hid_t mspace = H5Screate_simple(ndims, rank_count, NULL);
            select_slab(fspace, mspace, ndims, rank_start, rank_count);

            herr_t st = H5Dwrite(dset, hdtype, mspace, fspace, H5P_DEFAULT, src);
            CHECK_HDF5_STATUS(st);

            H5Sclose(mspace);
            H5Sclose(fspace);
        }

        // synchronize before processing next rank
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // rank 0 closes the dataset
    if(myrank == 0) {
        CHECK_HDF5_STATUS(H5Dclose(dset));
    }

    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

/**
 * @brief read multi-dimensional data from hdf5 file with serial fallback for non-parallel HDF5
 * 
 * @param dataname dataset name
 * @param data output data
 * @param shape  shape of each dimension, int 
 * @param hdtype hdf5 datatype
 * @param in_rank only read data by this rank, other ranks will skip reading. If < 0 all rank will participate
 */
void HDF5File::
get_var_impl(const std::string &dataname,void *data,
         int ndims,const hsize_t *shape,hid_t hdtype,int in_rank) const
{
    // mpi info 
    int nprocs,myrank;
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD,&myrank);

#ifdef WSEM_DEBUG
    if(myrank == 0) {
        printf("Reading dataset %s ...\n", dataname.data());
    }
#endif

    // get global dims
    hsize_t start[H5S_MAX_RANK], count[H5S_MAX_RANK];
    auto glob_dims = get_slab_loc(ndims,shape,dataname,in_rank,start,count);

#ifdef H5_HAVE_PARALLEL
    // Use parallel HDF5
    
    // open dataset and check dimension
    std::vector<hsize_t> glob_dims_inq;
    hid_t dset = this -> inquire_var(dataname,glob_dims_inq);
    CHECK_HDF5_STATUS(dset);

    // check dimension
    if (glob_dims_inq != glob_dims) {
        if(myrank == 0)
            printf("Error when reading dataset %s: inconsistent global dimensions!\n", dataname.data());
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // select hyperslabs 
    hid_t fspace = H5Dget_space(dset);
    hid_t mspace = H5Screate_simple(ndims, count, NULL);
    select_slab(fspace, mspace, ndims, start, count);

    hid_t dxpl = H5Pcreate(H5P_DATASET_XFER);
    H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_COLLECTIVE);
    herr_t st = H5Dread(dset, hdtype, mspace, fspace, dxpl, data);
    CHECK_HDF5_STATUS(st);

    // close
    CHECK_HDF5_STATUS(H5Pclose(dxpl));
    CHECK_HDF5_STATUS(H5Sclose(mspace));
    CHECK_HDF5_STATUS(H5Sclose(fspace));
    CHECK_HDF5_STATUS(H5Dclose(dset));
    
#else
    // Serial HDF5 fallback: rank 0 reads and distributes data
    
    // inquire_var is collective (contains MPI_Bcast), so all ranks must call it
    std::vector<hsize_t> glob_dims_inq;
    hid_t dset = this -> inquire_var(dataname, glob_dims_inq);
    
    if(myrank == 0) {
        CHECK_HDF5_STATUS(dset);
        
        // check dimension
        if (glob_dims_inq != glob_dims) {
            printf("Error when reading dataset %s: inconsistent global dimensions!\n", dataname.data());
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }
    
    // Gather all first dimensions from all ranks (needed for offset calculation)
    std::vector<size_t> all_first_dims(nprocs);
    MPI_Gather(shape, 1, MPI_UINT64_T, all_first_dims.data(), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    
    // Calculate total data size in bytes
    hsize_t local_nelems = 1;
    for(int i = 0; i < ndims; i++) {
        local_nelems *= count[i];
    }
    size_t elem_size = H5Tget_size(hdtype);
    size_t local_bytes = local_nelems * elem_size;
    
    // Process each rank sequentially
    for(int irank = 0; irank < nprocs; irank++) {
        // Skip if this rank is excluded by in_rank
        if(in_rank >= 0 && irank != in_rank) continue;
        
        // Non-zero ranks send their shape to rank 0 first
        hsize_t rank_shape[H5S_MAX_RANK];
        if(myrank == irank && irank != 0) {
            MPI_Send(shape, ndims, MPI_UINT64_T, 0, 2, MPI_COMM_WORLD);
        }
        
        // Rank 0 receives shape and calculates buffer size
        size_t rank_bytes = local_bytes;  // Default to rank 0's size
        std::vector<char> send_buffer;
        
        // Rank 0 reads data for rank irank
        if(myrank == 0) {
            // Get shape info from target rank
            if(irank == 0) {
                std::memcpy(rank_shape, shape, ndims * sizeof(hsize_t));
            } else {
                MPI_Recv(rank_shape, ndims, MPI_UINT64_T, irank, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            
            // Calculate this rank's data size
            hsize_t rank_nelems = 1;
            for(int i = 0; i < ndims; i++) {
                rank_nelems *= (i == 0 ? rank_shape[0] : glob_dims[i]);
            }
            rank_bytes = rank_nelems * elem_size;
            send_buffer.resize(rank_bytes);
            
            // Get this rank's start and count info
            hsize_t rank_start[H5S_MAX_RANK], rank_count[H5S_MAX_RANK];
            
            // Calculate offset for this rank using pre-gathered dimensions
            hsize_t offset = 0;
            for(int i = 0; i < irank; i++) {
                offset += all_first_dims[i];
            }
            
            for(int i = 0; i < ndims; i++) {
                rank_start[i] = (i == 0 ? offset : 0);
                rank_count[i] = (i == 0 ? rank_shape[0] : glob_dims[i]);
            }
            
            // Select hyperslab and read
            hid_t fspace = H5Dget_space(dset);
            hid_t mspace = H5Screate_simple(ndims, rank_count, NULL);
            select_slab(fspace, mspace, ndims, rank_start, rank_count);
            
            herr_t st = H5Dread(dset, hdtype, mspace, fspace, H5P_DEFAULT, send_buffer.data());
            CHECK_HDF5_STATUS(st);
            
            H5Sclose(mspace);
            H5Sclose(fspace);
            
            // Send data to rank irank
            if(irank != 0) {
                send_large(send_buffer.data(), (int64_t)rank_bytes, MPI_BYTE, irank, 3, MPI_COMM_WORLD);
            } else {
                // Rank 0 copies data directly
                std::memcpy(data, send_buffer.data(), local_bytes);
            }
        } else if(myrank == irank && irank != 0) {
            // Non-zero rank receives data (shape already sent earlier)
            recv_large(data, (int64_t)local_bytes, MPI_BYTE, 0, 3, MPI_COMM_WORLD);
        }
        
        // Synchronize before processing next rank
        MPI_Barrier(MPI_COMM_WORLD);
    }
    
    // Rank 0 closes the dataset
    if(myrank == 0) {
        CHECK_HDF5_STATUS(H5Dclose(dset));
    }
    
    // Final barrier
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

static H5O_type_t
get_obj_type(hid_t loc_id, const std::string &name) {
    if (H5Lexists(loc_id, name.c_str(), H5P_DEFAULT) <= 0) {
        return H5O_TYPE_UNKNOWN;
    }

    hid_t obj_id = H5Oopen(loc_id, name.c_str(), H5P_DEFAULT);
    CHECK_HDF5_STATUS(obj_id);

    H5O_info_t obj_info;
    herr_t status;
#if H5_VERSION_GE(1, 12, 0)
    status = H5Oget_info(obj_id, &obj_info, H5O_INFO_BASIC);
#else
    status = H5Oget_info(obj_id, &obj_info);
#endif
    CHECK_HDF5_STATUS(status);

    H5O_type_t obj_type = obj_info.type;

    H5Oclose(obj_id);

    return obj_type;
}

/**
 * @brief write attribute into a group or a dataset
 * @tparam T typename numerical numbers
 * @param attrname name of this attribute
 * @param data data
 * @param n size of data
 * @param datatype hdf5 datatype
 * @param vname location of this attribute, could be a group or a dataset
 */
void HDF5File::
put_attr_impl(const std::string &attrname,const void *data,size_t n,
                hid_t datatype, const std::string &vname)
{
    // mpi info 
    int nprocs,myrank;
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD,&myrank);

#ifdef WSEM_DEBUG
    if(myrank == 0) {
        printf("Writing attribute %s ...\n", attrname.data());
    }
#endif

#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5: all ranks can write attributes
    
    H5O_type_t vname_type = get_obj_type(file_id, vname);
    bool is_group = (vname_type == H5O_TYPE_GROUP);
    bool is_dset  = (vname_type == H5O_TYPE_DATASET);
    if (!is_group && !is_dset) {
        if (myrank == 0)
            printf("Location %s is neither a group nor a dataset!\n", vname.c_str());
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    
    // open vname 
    hid_t vname_id;
    if(vname_type == H5O_TYPE_GROUP){
        vname_id =  H5Gopen2(file_id,vname.data(),H5P_DEFAULT);
    }
    else{
        vname_id = H5Dopen2(file_id,vname.data(),H5P_DEFAULT);
    }

    // write attribute
    hsize_t attr_dims[1] = {n};
    auto attr_dataspace = H5Screate_simple(1, attr_dims, NULL);
    auto attr_id = H5Acreate2(vname_id,attrname.data(),datatype,attr_dataspace, H5P_DEFAULT, H5P_DEFAULT);
    CHECK_HDF5_STATUS(H5Awrite(attr_id,datatype,data));

    // close
    CHECK_HDF5_STATUS(H5Aclose(attr_id));
    CHECK_HDF5_STATUS(H5Sclose(attr_dataspace));
    if(vname_type == H5O_TYPE_GROUP){
        CHECK_HDF5_STATUS(H5Gclose(vname_id));
    }
    else{
        CHECK_HDF5_STATUS(H5Dclose(vname_id));
    }
    
#else
    // Serial HDF5: only rank 0 writes attributes
    
    if(myrank == 0) {
        H5O_type_t vname_type = get_obj_type(file_id, vname);
        bool is_group = (vname_type == H5O_TYPE_GROUP);
        bool is_dset  = (vname_type == H5O_TYPE_DATASET);
        if (!is_group && !is_dset) {
            printf("Location %s is neither a group nor a dataset!\n", vname.c_str());
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
        
        // open vname 
        hid_t vname_id;
        if(vname_type == H5O_TYPE_GROUP){
            vname_id =  H5Gopen2(file_id,vname.data(),H5P_DEFAULT);
        }
        else{
            vname_id = H5Dopen2(file_id,vname.data(),H5P_DEFAULT);
        }

        // write attribute
        hsize_t attr_dims[1] = {n};
        auto attr_dataspace = H5Screate_simple(1, attr_dims, NULL);
        auto attr_id = H5Acreate2(vname_id,attrname.data(),datatype,attr_dataspace, H5P_DEFAULT, H5P_DEFAULT);
        CHECK_HDF5_STATUS(H5Awrite(attr_id,datatype,data));

        // close
        CHECK_HDF5_STATUS(H5Aclose(attr_id));
        CHECK_HDF5_STATUS(H5Sclose(attr_dataspace));
        if(vname_type == H5O_TYPE_GROUP){
            CHECK_HDF5_STATUS(H5Gclose(vname_id));
        }
        else{
            CHECK_HDF5_STATUS(H5Dclose(vname_id));
        }
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

namespace {

/**
 * @brief read numeric attribute `attrname` of `vname` into `data` (n values of `memtype`)
 *
 * HDF5 converts the stored type to `memtype`. Aborts if the location or the
 * attribute does not exist, or if the attribute does not hold exactly n values
 * (a scalar attribute holds one).
 */
void read_attr_local(hid_t file_id, const std::string &attrname, void *data,
                     size_t n, hid_t memtype, const std::string &vname)
{
    H5O_type_t vname_type = get_obj_type(file_id, vname);
    if (vname_type != H5O_TYPE_GROUP && vname_type != H5O_TYPE_DATASET) {
        printf("Location %s is neither a group nor a dataset!\n", vname.c_str());
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // open vname
    hid_t vname_id;
    if(vname_type == H5O_TYPE_GROUP){
        vname_id =  H5Gopen2(file_id,vname.data(),H5P_DEFAULT);
    }
    else{
        vname_id = H5Dopen2(file_id,vname.data(),H5P_DEFAULT);
    }
    CHECK_HDF5_STATUS(vname_id);

    if(H5Aexists(vname_id, attrname.data()) <= 0) {
        printf("Attribute %s not found at %s\n", attrname.c_str(), vname.c_str());
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // check the size, then read with conversion to memtype
    auto attr_id = H5Aopen(vname_id, attrname.data(), H5P_DEFAULT);
    CHECK_HDF5_STATUS(attr_id);
    auto attr_space = H5Aget_space(attr_id);
    CHECK_HDF5_STATUS(attr_space);
    const hssize_t npoints = H5Sget_simple_extent_npoints(attr_space);
    if(npoints < 0 || (size_t)npoints != n) {
        printf("Attribute %s at %s holds %lld values, expected %zu\n",
               attrname.c_str(), vname.c_str(), (long long)npoints, n);
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
    CHECK_HDF5_STATUS(H5Aread(attr_id,memtype,data));

    // close
    CHECK_HDF5_STATUS(H5Aclose(attr_id));
    CHECK_HDF5_STATUS(H5Sclose(attr_space));

    if(vname_type == H5O_TYPE_GROUP){
        CHECK_HDF5_STATUS(H5Gclose(vname_id));
    }
    else{
        CHECK_HDF5_STATUS(H5Dclose(vname_id));
    }
}

} // namespace

/**
 * @brief whether a group or dataset has an attribute
 *
 * @param attrname name of the attribute
 * @param vname location, a group or a dataset
 * @note collective; with a serial HDF5 only rank 0 has the file open
 */
bool HDF5File::
has_attr(const std::string &attrname, const std::string &vname) const
{
    int found = 0;
#ifndef H5_HAVE_PARALLEL
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD,&myrank);
    if(myrank == 0)
#endif
    {
        found = H5Aexists_by_name(file_id, vname.data(), attrname.data(), H5P_DEFAULT) > 0;
    }
#ifndef H5_HAVE_PARALLEL
    MPI_Bcast(&found, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    return found != 0;
}

/**
 * @brief read attribute from a group or a dataset
 * @param attrname name of this attribute
 * @param data output buffer, n values of memtype
 * @param n number of values; the attribute must hold exactly n
 * @param memtype hdf5 memory datatype; the stored type is converted to it
 * @param vname location of this attribute, could be a group or a dataset
 */
void HDF5File::
get_attr_impl(const std::string &attrname,void *data,size_t n,
              hid_t memtype, const std::string &vname) const
{
    // mpi info 
    int nprocs,myrank;
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD,&myrank);

#ifdef WSEM_DEBUG
    if(myrank == 0) {
        printf("Reading attribute %s ...\n", attrname.data());
    }
#endif

#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5: all ranks can read attributes
    read_attr_local(file_id, attrname, data, n, memtype, vname);
#else
    // Serial HDF5: only rank 0 reads, then sends the values to the other ranks
    if(myrank == 0) {
        read_attr_local(file_id, attrname, data, n, memtype, vname);
    }

    // every rank knows the size from n and memtype
    size_t total_bytes = n * H5Tget_size(memtype);

    // Check that total_bytes fits in an int for MPI
    if(total_bytes > INT_MAX) {
        if(myrank == 0) {
            printf("Error: attribute data size %zu exceeds MPI limit\n", total_bytes);
        }
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // Send/receive the actual data
    int count = (int)total_bytes;
    if(myrank == 0) {
        for(int i = 1; i < nprocs; i++) {
            MPI_Send(data, count, MPI_BYTE, i, 1000, MPI_COMM_WORLD);
        }
    } else {
        MPI_Recv(data, count, MPI_BYTE, 0, 1000, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

/**
 * @brief write string attribute into a group or a dataset
 * @param attrname name of this attribute
 * @param info data
 * @param vname location of this attribute, could be a group or a dataset
 */
void HDF5File::
put_attr(const std::string &attrname,const std::string &info,
               const std::string &vname) 
{
    // mpi info 
    int nprocs,myrank;
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD,&myrank);

#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5: all ranks can write attributes
    
    H5O_type_t vname_type = get_obj_type(file_id, vname);
    bool is_group = (vname_type == H5O_TYPE_GROUP);
    bool is_dset  = (vname_type == H5O_TYPE_DATASET);
    if (!is_group && !is_dset) {
        if (myrank == 0)
            printf("Location %s is neither a group nor a dataset!\n", vname.c_str());
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // open vname 
    hid_t vname_id;
    if(vname_type == H5O_TYPE_GROUP){
        vname_id =  H5Gopen2(file_id,vname.data(),H5P_DEFAULT);
    }
    else{
        vname_id = H5Dopen2(file_id,vname.data(),H5P_DEFAULT);
    }

    // write data type attributes
    auto attr_dataspace = H5Screate(H5S_SCALAR);
    auto attr_type = H5Tcopy(H5T_C_S1);
    H5Tset_size(attr_type, info.size());
    auto attr_id = H5Acreate2(vname_id, attrname.data(), attr_type, attr_dataspace, H5P_DEFAULT, H5P_DEFAULT);
    CHECK_HDF5_STATUS(H5Awrite(attr_id, attr_type, info.data()));


    // close 
    CHECK_HDF5_STATUS(H5Aclose(attr_id));
    CHECK_HDF5_STATUS(H5Tclose(attr_type));
    CHECK_HDF5_STATUS(H5Sclose(attr_dataspace));
    if(vname_type == H5O_TYPE_GROUP){
        CHECK_HDF5_STATUS(H5Gclose (vname_id));
    }
    else{
        CHECK_HDF5_STATUS(H5Dclose(vname_id));
    }
    
#else
    // Serial HDF5: only rank 0 writes attributes
    
    if(myrank == 0) {
        H5O_type_t vname_type = get_obj_type(file_id, vname);
        bool is_group = (vname_type == H5O_TYPE_GROUP);
        bool is_dset  = (vname_type == H5O_TYPE_DATASET);
        if (!is_group && !is_dset) {
            printf("Location %s is neither a group nor a dataset!\n", vname.c_str());
            MPI_Abort(MPI_COMM_WORLD, -1);
        }

        // open vname 
        hid_t vname_id;
        if(vname_type == H5O_TYPE_GROUP){
            vname_id =  H5Gopen2(file_id,vname.data(),H5P_DEFAULT);
        }
        else{
            vname_id = H5Dopen2(file_id,vname.data(),H5P_DEFAULT);
        }

        // write data type attributes
        auto attr_dataspace = H5Screate(H5S_SCALAR);
        auto attr_type = H5Tcopy(H5T_C_S1);
        H5Tset_size(attr_type, info.size());
        auto attr_id = H5Acreate2(vname_id, attrname.data(), attr_type, attr_dataspace, H5P_DEFAULT, H5P_DEFAULT);
        CHECK_HDF5_STATUS(H5Awrite(attr_id, attr_type, info.data()));


        // close 
        CHECK_HDF5_STATUS(H5Aclose(attr_id));
        CHECK_HDF5_STATUS(H5Tclose(attr_type));
        CHECK_HDF5_STATUS(H5Sclose(attr_dataspace));
        if(vname_type == H5O_TYPE_GROUP){
            CHECK_HDF5_STATUS(H5Gclose (vname_id));
        }
        else{
            CHECK_HDF5_STATUS(H5Dclose(vname_id));
        }
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

/**
 * @brief read string attribute from a group or a dataset
 * @param attrname name of this attribute
 * @param info output string
 * @param vname location of this attribute, could be a group or a dataset
 */
void HDF5File::
get_attr(const std::string &attrname,std::string &info,
               const std::string &vname) const
{
    // mpi info 
    int nprocs,myrank;
    MPI_Comm_size(MPI_COMM_WORLD,&nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD,&myrank);

#ifdef H5_HAVE_PARALLEL
    // Parallel HDF5: all ranks can read attributes
    
    H5O_type_t vname_type = get_obj_type(file_id, vname);
    bool is_group = (vname_type == H5O_TYPE_GROUP);
    bool is_dset  = (vname_type == H5O_TYPE_DATASET);
    if (!is_group && !is_dset) {
        if (myrank == 0)
            printf("Location %s is neither a group nor a dataset!\n", vname.c_str());
        MPI_Abort(MPI_COMM_WORLD, -1);
    }

    // open vname 
    hid_t vname_id;
    if(vname_type == H5O_TYPE_GROUP){
        vname_id =  H5Gopen2(file_id,vname.data(),H5P_DEFAULT);
    }
    else{
        vname_id = H5Dopen2(file_id,vname.data(),H5P_DEFAULT);
    }

    // read data type attributes
    auto attr_id = H5Aopen(vname_id, attrname.data(), H5P_DEFAULT);
    size_t sdim = H5Aget_storage_size(attr_id);
    sdim += 1;
    char *buffer = new char [sdim];
    auto attr_dataspace =  H5Aget_space(attr_id);
    auto attr_type = H5Aget_type(attr_id);
    CHECK_HDF5_STATUS(H5Aread(attr_id,attr_type,buffer));
    buffer[sdim-1] = '\0';
    info = std::string(buffer);

    // close 
    CHECK_HDF5_STATUS(H5Tclose(attr_type));
    CHECK_HDF5_STATUS(H5Sclose (attr_dataspace));
    CHECK_HDF5_STATUS(H5Aclose (attr_id));
    if(vname_type == H5O_TYPE_GROUP){
        CHECK_HDF5_STATUS(H5Gclose(vname_id));
    }
    else{
        CHECK_HDF5_STATUS(H5Dclose(vname_id));
    }

    delete[] buffer;
    
#else
    // Serial HDF5: only rank 0 reads, then broadcasts
    
    size_t str_len = 0;
    
    if(myrank == 0) {
        H5O_type_t vname_type = get_obj_type(file_id, vname);
        bool is_group = (vname_type == H5O_TYPE_GROUP);
        bool is_dset  = (vname_type == H5O_TYPE_DATASET);
        if (!is_group && !is_dset) {
            printf("Location %s is neither a group nor a dataset!\n", vname.c_str());
            MPI_Abort(MPI_COMM_WORLD, -1);
        }

        // open vname 
        hid_t vname_id;
        if(vname_type == H5O_TYPE_GROUP){
            vname_id =  H5Gopen2(file_id,vname.data(),H5P_DEFAULT);
        }
        else{
            vname_id = H5Dopen2(file_id,vname.data(),H5P_DEFAULT);
        }

        // read data type attributes
        auto attr_id = H5Aopen(vname_id, attrname.data(), H5P_DEFAULT);
        size_t sdim = H5Aget_storage_size(attr_id);
        sdim += 1;
        char *buffer = new char [sdim];
        auto attr_dataspace =  H5Aget_space(attr_id);
        auto attr_type = H5Aget_type(attr_id);
        CHECK_HDF5_STATUS(H5Aread(attr_id,attr_type,buffer));
        buffer[sdim-1] = '\0';
        info = std::string(buffer);
        str_len = info.length();

        // close 
        CHECK_HDF5_STATUS(H5Tclose(attr_type));
        CHECK_HDF5_STATUS(H5Sclose (attr_dataspace));
        CHECK_HDF5_STATUS(H5Aclose (attr_id));
        if(vname_type == H5O_TYPE_GROUP){
            CHECK_HDF5_STATUS(H5Gclose(vname_id));
        }
        else{
            CHECK_HDF5_STATUS(H5Dclose(vname_id));
        }

        delete[] buffer;
    }
    
    // Use Send/Recv for broadcasting string length and content
    uint64_t str_len_u64 = (uint64_t)str_len;
    
    if(myrank == 0) {
        for(int i = 1; i < nprocs; i++) {
            MPI_Send(&str_len_u64, 1, MPI_UINT64_T, i, 1001, MPI_COMM_WORLD);
        }
    } else {
        MPI_Recv(&str_len_u64, 1, MPI_UINT64_T, 0, 1001, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        info.resize((size_t)str_len_u64);
    }
    
    // Send/receive string content
    if(myrank == 0) {
        for(int i = 1; i < nprocs; i++) {
            MPI_Send(const_cast<char*>(info.data()), (int)str_len_u64, MPI_CHAR, i, 1002, MPI_COMM_WORLD);
        }
    } else {
        MPI_Recv(const_cast<char*>(info.data()), (int)str_len_u64, MPI_CHAR, 0, 1002, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

} // namespace WaveSem3D
