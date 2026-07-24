#include "share/io/VTKWriter.hpp"
#include "share/mpi/mpi.hpp"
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

// no. of VTK cell points for the linear-hexahedron (corners only) and
// triquadratic-hexahedron (corners + edge midpoints + face/volume centers)
// representations. These describe how a spectral element is subdivided for
// VTK output and are independent of constants::NCTRL (the mesh geometry's
// curvature order) since they are derived directly from the GLL grid.
constexpr int VTK_HEX_NPTS = 8;
constexpr int VTK_TRIQUAD_HEX_NPTS = 27;

/**
 * @brief Create a the connectivity matrix for skeleton matrix, ibool_skel[iel,:] = ibool[iel,indices]
 *
 * @param indices, shape(VTK_TRIQUAD_HEX_NPTS)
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
void VTKWriter ::write_header_volume(
    const std::string &vtkfile,
    bool high_resolution) const
{
    using namespace constants;

    // open h5 file
    HDF5File fs(vtkfile,"w");
    std::string grp = "./VTKHDF";
    write_vtkhdf_groups(fs);

    // write elements info
    int nelmnts = nelmnts_;
    fs.put_var(grp + "/NumberOfCells",&nelmnts,{1});

    // no. of VTK cell points: high resolution emits a 27-point triquadratic
    // hexahedron (corners + edge/face/volume midpoints on the GLL grid),
    // others emit an 8-point linear hexahedron (corners only)
    const int nctrl_out = high_resolution ? VTK_TRIQUAD_HEX_NPTS : VTK_HEX_NPTS;

    // connectivity matrix for corners
    std::vector<int> ibool_skel_vec(nelmnts * nctrl_out, 0);
    auto ibool_skel = View<int, 2>(ibool_skel_vec.data(), nelmnts, nctrl_out);
    auto h_conn = View(conn_ptr_, nelmnts, NGLLEM);
    int numdofid = nelmnts * ibool_skel.extent(1);
    fs.put_var(grp + "/NumberOfConnectivityIds",&numdofid,{1});

    // write get corner index
    std::array<int,VTK_TRIQUAD_HEX_NPTS> glob2skel;
    create_skel_index(glob2skel.data());

   // write points
   int ndof = ndof_;
   auto globcoord = View(globcoords_ptr_, ndof, NDIM);
    if(high_resolution) {
        fs.put_var(grp + "/NumberOfPoints",&ndof,{1});
        fs.put_var(grp + "/Points",globcoords_ptr_,{ndof,NDIM});
        for(int ielem = 0; ielem < nelmnts; ielem ++){
            for(int i = 0; i < nctrl_out; i ++) {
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
                    xyz[ipt*NDIM + j] = globcoord(inode,j) * scale_length_;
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

    // types: VTK_HEXAHEDRON (12) for 8-point cells, VTK_TRIQUADRATIC_HEXAHEDRON
    // (29) for 27-point cells
    std::vector<uint8_t> cell_types(nelmnts);
    for(auto &p : cell_types) p = high_resolution ? 29 : 12;
    fs.put_var(grp + "/Types",cell_types.data(),{nelmnts});

    //offsets
    std::vector<int> mypoint1(nelmnts + 1, 0);
    for(int ielem = 1; ielem <= nelmnts; ielem ++){
        mypoint1[ielem] = mypoint1[ielem-1] + nctrl_out;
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
void VTKWriter ::write_data_volume(
    const Real *data,
    const std::string &name,
    const std::string &vtkfile,
    bool high_resolution) const
{
    using namespace constants;

    // open h5 file
    HDF5File fs(vtkfile,"rw");
    std::string grp = "./VTKHDF/PointData";

    auto h_conn = View(conn_ptr_, nelmnts_, NGLLEM);

    // get corners for low resolution
    int nelmnts = nelmnts_;
    std::array<int,VTK_TRIQUAD_HEX_NPTS> glob2skel;
    create_skel_index(glob2skel.data());
    bool *vtk_expose = new bool[nelmnts * NGLLEM]();
    std::string option = "all";
    if(! high_resolution) option = "corner";
    int npts = get_vtk_unique_matrix(
        h_conn,ndof_,glob2skel.data(),
        vtk_expose,option
    );
    std::vector<Real> point_data(npts);

    // cell2grid
    cell2grid(
        data,point_data.data(),
        nelmnts * NGLLEM,
        h_conn.data_handle(),
        vtk_expose,
        ndof_,npts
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
 * @brief Write the VTKHDF "Type" and "Version" attributes onto an existing
 *        group. Uses HDF5File::put_attr, which handles the MPI-rank guarding.
 * @param fs    open HDF5 file handle
 * @param group path of the group to attach the attributes to
 * @param type  value of the "Type" attribute (e.g. "UnstructuredGrid")
 * @param major major version number
 * @param minor minor version number
 */
static void
write_type_version_attrs(HDF5File &fs, const std::string &group,
                         const std::string &type, int major, int minor)
{
    int ver[2] = {major, minor};
    fs.put_attr("Version", ver, 2, group);
    fs.put_attr("Type", type, group);
}

/**
 * @brief Write a minimal VTKHDF group holding only the Type and Version
 *        attributes into an already-open HDF5 file. Unlike write_vtkhdf_groups
 *        (UnstructuredGrid), no CellData/PointData/FieldData subgroups are made;
 *        the caller writes the remaining datasets itself.
 * @param fs      open HDF5 file handle
 * @param type    value of the "Type" attribute (e.g. "PartitionedDataSetCollection")
 * @param major   major version number
 * @param minor   minor version number
 */
static void
write_vtkhdf_type_version(HDF5File &fs, const std::string &type,
                          int major, int minor)
{
    const std::string grp = "./VTKHDF";
    fs.create_group(grp);
    write_type_version_attrs(fs, grp, type, major, minor);
}

/**
 * @brief Write the header of a surface VTK file. The VTKHDF group is tagged as a
 *        PartitionedDataSetCollection carrying only the Type and Version
 *        attributes; the Points/Connectivity/Offsets/Types datasets are written
 *        separately by write_data_surface.
 * @param vtkfile output filename
 */
void VTKWriter ::write_header_surface(
    const std::string &vtkfile) const
{
    // PartitionedDataSetCollection requires VTKHDF version 2.0.
    HDF5File fs(vtkfile,"w");
    write_vtkhdf_type_version(fs, "PartitionedDataSetCollection", 2, 0);
    // Assembly holds the soft links added by write_data_surface. Create it once
    // here (collectively) so that routine never has to create it conditionally.
    fs.create_group("/VTKHDF/Assembly");
    fs.close();
}

/**
 * @brief Write one boundary surface as a named block of the
 *        PartitionedDataSetCollection created by write_header_surface. The block
 *        is a self-contained UnstructuredGrid (Points/Connectivity/Offsets/Types)
 *        and is registered under /VTKHDF/Assembly via a soft link.
 *
 * Each face contributes one quad cell (VTK_QUAD=9) built from its four corner
 * GLL nodes. In low resolution only the unique corner nodes become Points; in
 * high resolution every surface GLL node is emitted as a Point (so full-
 * resolution point data can be attached later) while the cells stay corner quads.
 *
 * @param nfaces         no. of faces on this surface
 * @param face_ielem     element index of each face, shape(nfaces)
 * @param gll_nodes      volume-local GLL index of each surface node, shape(nfaces,NGLLSF)
 * @param name           block name inside the collection (e.g. a boundary name)
 * @param vtkfile        output filename (header already written)
 * @param high_resolution whether to emit all surface GLL nodes as Points
 */
void VTKWriter ::write_data_surface(
    const int nfaces,
    const int *face_ielem,
    const int *gll_nodes,
    const std::string &name,
    const std::string &vtkfile,
    bool high_resolution) const
{
    using namespace constants;

    // views over the mesh and the surface info
    auto h_conn    = View(conn_ptr_, nelmnts_, NGLLEM);
    auto globcoord = View(globcoords_ptr_, ndof_, NDIM);
    auto faces_gll = View(gll_nodes, nfaces, NGLLSF);

    // surface-local indices of the 4 face corners, VTK_QUAD (ccw) ordering
    const int corner_sf[4] = {0, NGLL - 1, NGLLSF - 1, (NGLL - 1) * NGLL};

    // points emitted per face: all GLL nodes (high-res) or just the 4 corners
    const int npts_per_face = high_resolution ? NGLLSF : 4;

    // deduplicate global nodes -> compact point indices (first-seen order)
    std::unordered_map<int,int> indexMap;
    std::vector<Real> xyz;
    xyz.reserve((size_t)nfaces * npts_per_face * NDIM);
    for(int iface = 0; iface < nfaces; iface ++) {
        int ielem = face_ielem[iface];
        for(int p = 0; p < npts_per_face; p ++) {
            int igll2 = high_resolution ? p : corner_sf[p];
            int inode = h_conn(ielem, faces_gll(iface, igll2));
            if(indexMap.find(inode) == indexMap.end()) {
                indexMap[inode] = (int)indexMap.size();
                for(int j = 0; j < NDIM; j ++) {
                    xyz.push_back(globcoord(inode, j) * scale_length_);
                }
            }
        }
    }
    int npts = (int)indexMap.size();

    // connectivity: 4 corner points per face, mapped to compact indices
    std::vector<int> connectivity((size_t)nfaces * 4);
    for(int iface = 0; iface < nfaces; iface ++) {
        int ielem = face_ielem[iface];
        for(int c = 0; c < 4; c ++) {
            int inode = h_conn(ielem, faces_gll(iface, corner_sf[c]));
            connectivity[(size_t)iface * 4 + c] = indexMap.at(inode);
        }
    }

    // offsets (0,4,8,...) and cell types (all VTK_QUAD)
    std::vector<int> offsets(nfaces + 1);
    for(int i = 0; i <= nfaces; i ++) offsets[i] = i * 4;
    std::vector<uint8_t> types(nfaces, 9);
    int nconn = nfaces * 4;

    // ---- write the block into the collection ----
    // Every rank must reach the collective HDF5File calls below (create_group has
    // an MPI barrier; put_var gathers to rank 0), so this routine must be called
    // by all ranks for the same surface, in the same order. The block index is a
    // plain per-writer counter, identical on every rank because the call order is.
    const int block_index = surf_nblocks_++;

    HDF5File fs(vtkfile,"rw");

    const std::string blk = "/VTKHDF/" + name;
    fs.create_group(blk);

    // block attributes: Type / Version / Index (put_attr writes on rank 0)
    write_type_version_attrs(fs, blk, "UnstructuredGrid", 2, 0);
    fs.put_attr("Index", &block_index, 1, blk);

    // geometry datasets. put_var gathers each rank's partition (its rows may be
    // empty) into per-partition VTKHDF arrays, so the block spans all ranks.
    fs.put_var(blk + "/NumberOfPoints",          &npts,   {1});
    fs.put_var(blk + "/NumberOfCells",           &nfaces, {1});
    fs.put_var(blk + "/NumberOfConnectivityIds", &nconn,  {1});
    fs.put_var(blk + "/Points",       xyz.data(),          {npts, NDIM});
    fs.put_var(blk + "/Connectivity", connectivity.data(), {nconn});
    fs.put_var(blk + "/Offsets",      offsets.data(),      {nfaces + 1});
    fs.put_var(blk + "/Types",        types.data(),        {nfaces});

    // register the block in the assembly. An assembly node is a *group* under
    // /VTKHDF/Assembly whose name is the node label; it contains a soft link
    // (name -> block group). VTK's own writer emits
    //   /VTKHDF/Assembly/<name>/<name> -> /VTKHDF/<name>
    // A soft link placed directly in Assembly (no wrapping group) is ignored by
    // the reader, leaving the assembly tree empty in ParaView. create_group is
    // collective and tracks link creation order (required so the reader keeps the
    // nodes in block order); the soft link itself is written by rank 0 only in
    // serial HDF5, which owns the file handle.
    const std::string asm_node = "/VTKHDF/Assembly/" + name;
    fs.create_group(asm_node);
#ifndef H5_HAVE_PARALLEL
    if(mpi::rank() == 0) {
#endif
    H5Lcreate_soft(blk.c_str(), fs.file_id,
                   (asm_node + "/" + name).c_str(),
                   H5P_DEFAULT, H5P_DEFAULT);
#ifndef H5_HAVE_PARALLEL
    }
#endif

    fs.close();
}

} // namespace WaveSem3D
