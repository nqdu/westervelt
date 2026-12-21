#ifndef _WSEM_HDFIO_H
#define _WSEM_HDFIO_H

#include <string>
#include <vector>
#include <type_traits>
#include <initializer_list>

#include <hdf5.h>

namespace WaveSem3D
{

/**
 * @class HDF5File
 * @brief A class for handling HDF5 file I/O operations, including reading and writing multi-dimensional datasets and attributes, with MPI support.
 *
 * This class provides a high-level interface for interacting with HDF5 files. It supports:
 * - Opening and closing HDF5 files.
 * - Writing and reading multi-dimensional datasets of various types (float, int, double, bool, int64_t, char, uint8_t).
 * - Writing and reading attributes (both numerical and string types) to groups or datasets.
 * - Inquiry functions for datasets and groups.
 * - MPI support for parallel I/O.
 *
 * Template methods are provided for type-safe operations, and internal helper functions handle the low-level HDF5 API calls.
 *
 * Usage example:
 * @code
 * WaveSem3D::HDF5File file("data.h5", "w");
 * std::vector<float> data = {...};
 * file.put_var("dataset", data.data(), {10, 10});
 * file.close();
 * @endcode
 */
class HDF5File {

    /**
     * @brief Get the datatype for HDF5 file
     * 
     * @return hid_t hdf5 native format
     */
    template<typename T>
    hid_t h5_datatype() const
    {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, int> ||
                     std::is_same_v<T, bool> || std::is_same_v<T, double> 
                     || std::is_same_v<T, int64_t> || std::is_same_v<T, char>||
                     std::is_same_v<T, uint8_t> || std::is_same_v<T, uint64_t>,
                     "Please check input type!");
        hid_t hdtype;
        if constexpr (std::is_same_v<T, float>){
            hdtype =  H5T_NATIVE_FLOAT;
        }
        else if constexpr (std::is_same_v<T, uint8_t>){
            hdtype =  H5T_NATIVE_UINT8;
        }
        else if constexpr (std::is_same_v<T, int>){
            hdtype =  H5T_NATIVE_INT32;
        }
        else if constexpr (std::is_same_v<T, uint64_t>){
            hdtype =  H5T_NATIVE_UINT64;
        }
        else if constexpr (std::is_same_v<T, int64_t>) {
            hdtype = H5T_NATIVE_INT64;
        }
        else if constexpr (std::is_same_v<T, double>){
            hdtype = H5T_NATIVE_DOUBLE;
        }
        else if constexpr (std::is_same_v<T, bool>){
            hdtype =  H5T_NATIVE_HBOOL;
        }
        else if constexpr (std::is_same_v<T, char>){
            hdtype = H5T_C_S1;
        }
        else {
            hdtype =  H5T_NATIVE_INT64;
        }

        return hdtype;
    }

public:
    // filename
    hid_t file_id;

    // init functions 
    HDF5File(){};
    HDF5File(const std::string &filename,const std::string &mode = "r");
    void open(const std::string &filename,const std::string &mode = "r");
    void close();

    /**
     * @brief write multi-dimensional data to hdf5 file, mpi support
     * 
     * @param dataname dataset name
     * @param data output data
     * @param shape  shape of each dimension, int 
     * @param out_rank only write data by this rank. If < 0 all rank will participate
     */
    template<typename T>
    void put_var(const std::string &dataname,const T *data,
                    std::initializer_list<int> shape, 
                    int writer_rank=-1) 
    {
        hid_t datatype = this -> h5_datatype<T>();
        int ndims = shape.size();
        auto shape_hsize = std::vector<hsize_t> (shape.begin(),shape.end());

        // write to file
        this -> put_var_impl(
            dataname,data,ndims,
            shape_hsize.data(),
            datatype,writer_rank
        );
    }

    /**
     * @brief read multi-dimensional data to hdf5 file, mpi support
     * 
     * @param dataname dataset name
     * @param data output data
     * @param shape  shape of each dimension, int 
     * @param out_rank only read data by this rank. If < 0 all rank will participate
     */
    template<typename T>
    void get_var(const std::string &dataname,T *data,
                  std::initializer_list<int> shape,
                  int in_rank = -1) const
    {
        hid_t datatype = this -> h5_datatype<T>();
        int ndims = shape.size();
        auto shape_hsize = std::vector<hsize_t> (shape.begin(),shape.end());

        // read from file
        this -> get_var_impl(
            dataname,data,ndims,
            shape_hsize.data(),
            datatype,in_rank
        );
    }

    /**
     * @brief write attribute into a group or a dataset
     * @tparam T typename numerical numbers
     * @param attrname name of this attribute
     * @param data data
     * @param n size of data
     * @param vname location of this attribute, could be a group or a dataset
     */
    template<typename T>
    void put_attr(const std::string &attrname,const T *data,size_t n,
                    const std::string &vname ="/")
    {
        static_assert(std::is_arithmetic_v<T> || std::is_same_v<T, bool>,
                     "Please check input type!");
        this -> put_attr_impl(attrname,data,n,this->h5_datatype<T>(),vname);
    }


    /**
     * @brief read attribute from a group or a dataset
     * @tparam T typename numerical numbers
     * @param attrname name of this attribute
     * @param data output, room for n values
     * @param n number of values; the attribute must hold exactly n
     * @param vname location of this attribute, could be a group or a dataset
     * @note HDF5 converts the stored type to T (an int64 attribute written by
     *       h5py reads fine into an int). A size other than n aborts.
     */
    template<typename T>
    void get_attr(const std::string &attrname,T *data,size_t n,
                    const std::string &vname ="/") const
    {
        static_assert(std::is_arithmetic_v<T> || std::is_same_v<T, bool>,
                     "Please check input type!");
        this -> get_attr_impl(attrname,data,n,this->h5_datatype<T>(),vname);
    }

    /// whether the group or dataset `vname` has the attribute (all ranks agree)
    bool has_attr(const std::string &attrname,const std::string &vname = "/") const;

    // for string attribute
    void put_attr(const std::string &attrname,const std::string &info,
                    const std::string &vname ="/");
    void get_attr(const std::string &attrname,std::string &info,
                    const std::string &vname ="/") const;
    

    // inquiry functions
    // NOTE: inquire_var RETURNS AN OPEN DATASET, which the caller must close.
    // get_var does; a caller that only wants to know whether a dataset exists
    // should use has_var below, which closes it. Leaking the handle keeps the
    // file open, and the next H5Fcreate on it fails with "unable to truncate a
    // file which is already open" -- which is what xcube2sph hit.
    hid_t inquire_var(const std::string &dataname,
                     std::vector<hsize_t> &dims) const;

    /// does this dataset exist? fills `dims` if it does, and closes the handle
    bool has_var(const std::string &dataname,
                 std::vector<hsize_t> &dims) const;
    void inquire_grp(const std::string &groupname,
                     std::vector<std::string> &obj_names) const;


    hid_t create_or_open_dataset(const std::string &dname,
                            int ndims, hid_t h5type,const hsize_t *global_dims);
    void create_group(const std::string &group_name);
    void delete_group(const std::string &group_name);

private:
    // implementation of write/read data
    void put_var_impl(const std::string &dataname,const void *data,
                    int ndims,const hsize_t *shape,
                    hid_t datatype,int out_rank=-1);

    void get_var_impl(const std::string &dataname,void *data,
                    int ndims,const hsize_t *shape,
                    hid_t datatype,int in_rank=-1) const;
    void put_attr_impl(const std::string &attrname,const void *data,size_t n,
                    hid_t datatype, const std::string &vname ="./");
    void get_attr_impl(const std::string &attrname,void *data,size_t n,
                    hid_t memtype, const std::string &vname) const;
};
    
} // namespace WaveSem3D


#endif // _WSEM_HDFIO_H