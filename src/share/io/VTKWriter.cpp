#include "share/io/VTKWriter.hpp"
#include "share/io/hdf5io.hpp"
#include <unordered_map>

namespace WaveSem3D
{

/**
 * @brief Write the standard VTKHDF group structure and required attributes
 *        (Version, Type="UnstructuredGrid") into an already-open HDF5 file.
 * @param fs open HDF5 file handle
 */
static void
write_vtkhdf_groups(HDF5File &fs)
{
    int myrank = mpi::rank();
    const std::string grp = "./VTKHDF";

    fs.create_group(grp);
    fs.create_group(grp + "/CellData");
    fs.create_group(grp + "/PointData");
    fs.create_group(grp + "/FieldData");

#ifndef H5_HAVE_PARALLEL
    if(myrank == 0) {
#endif

    auto grp_id = H5Gopen2(fs.file_id, grp.data(), H5P_DEFAULT);
    hsize_t attr_dims[1] = {2};
    int ver[2] = {1,0};
    auto attr_dataspace = H5Screate_simple(1, attr_dims, NULL);
    auto attr_type = H5T_NATIVE_INT;
    auto attr_id = H5Acreate2(grp_id, "Version", attr_type, attr_dataspace, H5P_DEFAULT, H5P_DEFAULT);
    herr_t status = H5Awrite(attr_id, attr_type, ver);
    if(status < 0 && myrank == 0) {
        printf("cannot write attribute\n");
        mpi::abort_rank(0);
    }
    status = H5Aclose(attr_id);
    status = H5Sclose(attr_dataspace);

    attr_dataspace = H5Screate(H5S_SCALAR);
    attr_type = H5Tcopy(H5T_C_S1);
    H5Tset_size(attr_type, 17);
    H5Tset_strpad(attr_type, H5T_STR_NULLPAD);
    attr_id = H5Acreate2(grp_id, "Type", attr_type, attr_dataspace, H5P_DEFAULT, H5P_DEFAULT);
    status = H5Awrite(attr_id, attr_type, "UnstructuredGrid");
    status = H5Aclose(attr_id);
    status = H5Sclose(attr_dataspace);
    status = H5Gclose(grp_id);

#ifndef H5_HAVE_PARALLEL
    }
#endif
}

/**
 * @brief Create a the connectivity matrix for skeleton matrix, ibool_skel[iel,:] = ibool[iel,indices] 
 * 
 * @param indices, shape(NCTRLEM)
 */
static void 
create_skel_index(int *indices)
{
    using namespace constants;

    #define SET_IBOOL(i,iz,iy,ix) indices[i] = (iz)*NGLLY*NGLLX + (iy)*NGLLX + (ix);
    SET_IBOOL(0,0,0,0);
    SET_IBOOL(1,0,0,NGLLX-1);
    SET_IBOOL(2,0,NGLLY-1,NGLLX-1);
    SET_IBOOL(3,0,NGLLY-1,0);
    SET_IBOOL(4,NGLLZ-1,0,0);
    SET_IBOOL(5,NGLLZ-1,0,NGLLX-1);
    SET_IBOOL(6,NGLLZ-1,NGLLY-1,NGLLX-1);
    SET_IBOOL(7,NGLLZ-1,NGLLY-1,0);
    if(NCTRL == 3) {
        // 8 - 11
        SET_IBOOL(8,0,0,NGLLX/2);
        SET_IBOOL(9,0,NGLLY/2,NGLLX-1);
        SET_IBOOL(10,0,NGLLY-1,NGLLX/2);
        SET_IBOOL(11,0,NGLLY/2,0);

        // 12 - 15
        SET_IBOOL(12,NGLLZ-1,0,NGLLX/2);
        SET_IBOOL(13,NGLLZ-1,NGLLY/2,NGLLX-1);
        SET_IBOOL(14,NGLLZ-1,NGLLY-1,NGLLX/2);
        SET_IBOOL(15,NGLLZ-1,NGLLY/2,0);

        // 16 -19
        SET_IBOOL(16,NGLLZ/2,0,0);
        SET_IBOOL(17,NGLLZ/2,0,NGLLX-1);
        SET_IBOOL(18,NGLLZ/2,NGLLY-1,NGLLX-1);
        SET_IBOOL(19,NGLLZ/2,NGLLY-1,0);

        // 20-23
        SET_IBOOL(20,NGLLZ/2,NGLLY/2,0);
        SET_IBOOL(21,NGLLZ/2,NGLLY/2,NGLLX-1);
        SET_IBOOL(22,NGLLZ/2,0,NGLLX/2);
        SET_IBOOL(23,NGLLZ/2,NGLLY-1,NGLLX/2);

        // 24 - 26
        SET_IBOOL(24,0,NGLLY/2,NGLLX/2);
        SET_IBOOL(25,NGLLZ-1,NGLLY/2,NGLLX/2);
        SET_IBOOL(26,NGLLZ/2,NGLLY/2,NGLLX/2);
    }

    #undef SET_IBOOL
}

/**
 * @brief get unique matrix for vtk saving
 * 
 * @param ibool connectivity matrix, shape (nelmtns, NGLLEM)
 * @param nptstot no. of unique points
 * @param vtk_expose_em set true for printed unique points, shape_like(ibool)
 * @param option one of [all,corner]
 * @return std::vector<int> 
 */
static int
get_vtk_unique_matrix(View<const int,2> ibool,int nptstot,
                        const int *glob2skel,
                        bool *vtk_expose_em,
                        const std::string option = "all")
{
    // check input args
    if(option != "all" && option != "corner") {
        printf("option should be one of [all,corner]");
        exit(1);
    }

    // allocate space for mask_ibool
    std::vector<uint8_t> mask_ibool(nptstot,0);

    // fill mask_ibool_em
    std::fill(vtk_expose_em,vtk_expose_em + ibool.size(),false);
    int nel = ibool.extent(0);
    int ngll3 = ibool.extent(1);

    // counter
    int npts_uniq = 0;

    if(option == "all") {
        for(int iel = 0; iel < nel; iel ++) {
        for(int igll = 0; igll < ngll3; igll ++) {
            int inode = ibool(iel,igll);
            if(! mask_ibool[inode]) {
                vtk_expose_em[iel*ngll3 + igll] = true;
                mask_ibool[inode] = 1;
                npts_uniq += 1;
            }
        }}
    }
    else {
        for(int iel = 0; iel < nel; iel ++) {
        for(int i = 0; i < 8; i ++ ) {
            int igll = glob2skel[i];
            int inode = ibool(iel,igll);
            if(! mask_ibool[inode]) {
                vtk_expose_em[iel*ngll3 + igll] = true;
                mask_ibool[inode] = 1;
                npts_uniq += 1;
            }
        }}
    }

    return npts_uniq;
}



/**
 * @brief convert cell-based data to grid-based data, low resolution version
 * 
 * @param param cell-based data, shape(nelem_ngll3)
 * @param data_pnts grid-based data, shape(npts)
 * @param ibool connectivity matrix, shape(nelem_ngll3)
 * @param nelem_ngll3 size of data_cell = nelemnts * NGLLEM
 * @param nptstot  unique points of all data
 * @param npts unique points of corner data
 * @param corner_matrix corner index, shape(npts)
 */
static void 
cell2grid(const Real *param,Real *data_pnts, 
          size_t nelem_ngll3, const int *ibool,
          const bool *corner_matrix,
          int nptstot,int npts)
{
    int ipt = 0;
    for(size_t i = 0; i < nelem_ngll3; i ++) {
        bool flag = true;
        if(npts != nptstot) {
            flag = corner_matrix[i];
        }
        if(flag) {
            data_pnts[ipt] = param[i];
            ipt += 1;
        }
    }

}

/**
 * @brief write VTK file header
 * @param vtkfile 
 * @param high_resolution 
 */
void VTKWriter ::write_header(
    const std::string &vtkfile,
    bool high_resolution) const
{
    using namespace constants;

    // open h5 file
    HDF5File fs(vtkfile,"w");
    std::string grp = "./VTKHDF";
    write_vtkhdf_groups(fs);

    // write elements info
    int nelmnts = mesh_.nelmnts;
    fs.put_var(grp + "/NumberOfCells",&nelmnts,{1});

    // connectivity matrix for corners
    std::vector<int> ibool_skel_vec(nelmnts * NCTRLEM, 0);
    auto ibool_skel = View<int, 2>(ibool_skel_vec.data(), nelmnts, NCTRLEM);
    auto h_conn = View(mesh_.conn.data_handle(), nelmnts, NGLLEM);
    int numdofid = nelmnts * ibool_skel.extent(1);
    fs.put_var(grp + "/NumberOfConnectivityIds",&numdofid,{1});

    // write get corner index
    std::array<int,NCTRLEM> glob2skel;
    create_skel_index(glob2skel.data());

   // write points
   int ndof = mesh_.ndof;
    if(high_resolution) {
        fs.put_var(grp + "/NumberOfPoints",&ndof,{1});
        fs.put_var(grp + "/Points",mesh_.globcoord.data_handle(),{ndof,NDIM});
        for(int ielem = 0; ielem < nelmnts; ielem ++){
            for(size_t i = 0; i < glob2skel.size(); i ++) {
                ibool_skel(ielem,i) = h_conn(ielem,glob2skel[i]);
            }
        }
    }
    else {
        // find unique coordinates for skeleton
        bool *corner_matrix = new bool[nelmnts * NGLLEM]{};
        int npt_uniq = 
        get_vtk_unique_matrix(
            h_conn,ndof,
            glob2skel.data(),
            corner_matrix,
            "corner"
        );

        std::vector<Real> xyz(npt_uniq * NDIM, 0.0);

        std::unordered_map<int,int> indexMap;
        int ipt = 0;
        for(int iel = 0; iel < nelmnts; iel ++) {
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
            if(corner_matrix[iel*NGLLEM + igll3]) {
                int inode = h_conn(iel,igll3);
                for(int j = 0; j < NDIM; j ++) {
                    xyz[ipt*NDIM + j] = mesh_.globcoord(inode,j) * mesh_.SCALE_LENGTH;
                }
                indexMap[inode] = ipt;
                ipt += 1;
            }
        }}
        
        // write
        fs.put_var(grp + "/NumberOfPoints",&npt_uniq,{1});
        fs.put_var(grp + "/Points",xyz.data(),{npt_uniq,NDIM});

        // get ibool_skel only for corner nodes
        for(int iel = 0; iel < nelmnts; iel ++) {
        for(int i = 0; i < 8; i ++) {
            int igll3 = glob2skel[i];
            int inode = h_conn(iel,igll3);
            ibool_skel(iel,i) = indexMap[inode];
        }}

        // delete corner_matrix
        delete[] corner_matrix;
    }

    // write connectivity matrix
    fs.put_var(grp + "/Connectivity",ibool_skel.data_handle(),{(int)ibool_skel.size()});

    // types
    std::vector<uint8_t> cell_types(nelmnts);
    for(auto &p : cell_types) p = (NCTRL == 2) ? 12 : 29;
    fs.put_var(grp + "/Types",cell_types.data(),{nelmnts});

    //offsets
    std::vector<int> mypoint1(nelmnts + 1, 0);
    for(int ielem = 1; ielem <= nelmnts; ielem ++){
        mypoint1[ielem] = mypoint1[ielem-1] + NCTRLEM;
    }
    fs.put_var(grp + "/Offsets",mypoint1.data(),{nelmnts+1});

    fs.close();
}

/**
 * @brief append element-wise data to vtk file, header is written before calling this function
 * @param data pointer to data array, shape(nelmnts,NGLLEM)
 * @param name name of the data
 * @param vtkfile filename
 * @param high_resolution whether to write high resolution data
 */
void VTKWriter ::write_elemwise_data(
    const Real *data,
    const std::string &name,
    const std::string &vtkfile,
    bool high_resolution) const
{
    using namespace constants;

    // open h5 file
    HDF5File fs(vtkfile,"rw");
    std::string grp = "./VTKHDF/PointData";

    auto h_conn = View(mesh_.conn.data_handle(), mesh_.nelmnts, NGLLEM);

    // get corners for low resolution
    int nelmnts = mesh_.nelmnts;
    std::array<int,NCTRLEM> glob2skel;
    create_skel_index(glob2skel.data());
    bool *vtk_expose = new bool[nelmnts * NGLLEM]();
    std::string option = "all";
    if(! high_resolution) option = "corner";
    int npts = get_vtk_unique_matrix(
        h_conn,mesh_.ndof,glob2skel.data(),
        vtk_expose,option
    );
    std::vector<Real> point_data(npts);

    // cell2grid
    cell2grid(
        data,point_data.data(),
        nelmnts * NGLLEM,
        h_conn.data_handle(),
        vtk_expose,
        mesh_.ndof,npts
    );

    // write to file
    fs.put_var(
        grp + "/" + name,
        point_data.data(),
        {npts}
    );

    fs.close();

    // delete vtk_expose
    delete[] vtk_expose;
}

/**
 * @brief write element-wise dataset to vtk file, header will be overwritten
 * @param data pointer to data array, shape(nelmnts,NGLLEM)
 * @param name name of the data
 * @param vtkfile output filename
 * @param high_resolution whether to write high resolution data, default false
 */
void VTKWriter ::write_elemwise_dataset(
    const Real *data,
    const std::string &name,
    const std::string &vtkfile,
    bool high_resolution) const
{
    this -> write_header(vtkfile,high_resolution);
    this -> write_elemwise_data(
        data,name,vtkfile,high_resolution
    );
}

} // namespace WaveSem3D
