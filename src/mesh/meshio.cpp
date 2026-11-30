#include "mesh/Mesh.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/VTKWriter.hpp"
#include "constants.hpp"
#include "mesh/MaterialType.hpp"

#include <cinttypes>
#include <stdexcept>
#include <iostream>
#include <fmt/base.h>


namespace WaveSem3D {

/**
 * @brief Get the elements flags 
 * 
 * @param nspec # of total elements
 * @param material_elements material_elements vector
 * @param ielem2material ielem_mat/-1 = ielem2material[ielem], from an element, return material index
 * @param is_material if this element is with this material = True
 * @return int # material elements
 */
int Mesh::
detect_elements(int nspec,std::vector<int>  &material_elements,
                std::vector<int>  &ielem2material,
                const uint8_t *is_material)
{
    int nspec_mat = 0;
    for(int ispec = 0;ispec < nspec;ispec++){
        if(is_material[ispec]) nspec_mat += 1;
    }

    // allocate space
    material_elements.resize(nspec_mat);
    ielem2material.resize(nspec);

    int n = 0;
    for(int ispec = 0;ispec < nspec;ispec++){
        if(is_material[ispec]) {
            material_elements[n] = ispec;
            ielem2material[ispec] = n;
            n += 1;
        }
        else {
            ielem2material[ispec] = -1;
        }
    }

    return nspec_mat;
}

/**
 * @brief write mesh to a hdf5 file mesh.h5
 * 
 */
void Mesh::
write() const
{
    using namespace constants;

    // get current rank
    int myrank = mpi::rank();
    int nprocs = mpi::size();
    if(myrank == 0) fmt::print("\nwriting HDF5 mesher file ...\n");

    // create a new hdf5 file
    const std::string filename = IO::MESH_FILE;
    HDF5File fs(filename,"w");

    // write common constants
    fs.put_attr("nprocs",&nprocs,1);;
    fs.put_attr("is_spherical",&is_spherical,1);
    fs.put_attr("SCALE_LENGTH",&SCALE_LENGTH,1);

    // write physics batches
    int nphys = (int) MaterialType::SIZE;
    std::vector<int> batches_vec(nphys * 5);
    auto batches = View(&batches_vec[0], nphys, 5);
    for(int i = 0; i < nphys; i ++) {
        batches(i,0) = material_batches[i].start_index;
        batches(i,1) = material_batches[i].cnt_reg_mpi;
        batches(i,2) = material_batches[i].cnt_pml_mpi;
        batches(i,3) = material_batches[i].cnt_reg_inner;
        batches(i,4) = material_batches[i].cnt_pml_inner;
    }
    fs.put_var("material_batches", batches.data_handle(), {nphys, 5});
    
    // flag if we have each material
    fs.put_attr("has_material", has_material.data(), nphys);

    // write constants for each proc
    fs.put_var("nelmnts", &nelmnts, {1});
    fs.put_var("ndof", &ndof, {1});
    fs.put_var("maxcolors", &maxcolors, {1}); // maximun colors

    // write material flag
    fs.put_var("is_abs", is_abs.data(), {nelmnts});
    fs.put_var("is_inf_elem", is_inf_elem.data(), {nelmnts});
    fs.put_attr("inf_inner_radius", &inf_inner_radius, 1);
    fs.put_var("elem_mat_type", elem_mat_type.data(), {nelmnts});
    fs.put_var("elem_mat_id", elem_mat_id.data(), {nelmnts});
    int nmat_ids = mat_id_list.size();
    fs.put_attr("nmat_ids",&nmat_ids,1);
    fs.put_attr("mat_id_list",mat_id_list.data(),nmat_ids);

    // write colors 
    fs.put_var("mesh_colors", colors.data(), {nelmnts});

    // coordinates
    // in mesh.h5 we save true physical coordinates
    std::vector<Real> globcoord1(ndof * NDIM);
    std::vector<double> skelcoord1(nelmnts * NCTRLEM * NDIM);
    for(size_t i = 0; i < globcoord1.size(); i++) {
        globcoord1[i] = globcoord.data_handle()[i] * (Real)SCALE_LENGTH;
    }
    for(size_t i = 0; i < skelcoord1.size(); i++) {
        skelcoord1[i] = skelcoord.data_handle()[i] * (double)SCALE_LENGTH;
    }
    fs.put_var("globcoord", globcoord1.data(), {ndof, NDIM});
    fs.put_var("skelcoord", skelcoord1.data(), {nelmnts, NCTRLEM,NDIM});

    // derivatives
    fs.put_var("connectivity", conn.data_handle(), {nelmnts, NGLLEM});
    fs.put_var("jacodet", jacodet.data_handle(), {nelmnts, NGLLEM});
    fs.put_var("jacomat", jacomat.data_handle(), {nelmnts, NDIM, NDIM, NGLLEM});

    // write coupling surfaces
    fs.create_group("coupling_surfaces");
    for(const auto &[surface_name, bdry]: coupling_surfaces) {
        int nf_all = bdry.nfaces, nfaces = bdry.nfaces;
        mpi::sum_all(&nfaces,&nf_all,1);
        if(nf_all > 0){
            std::string name = "coupling_surfaces/" + surface_name;
            fs.create_group(name);
            name = name + "/";
            fs.put_var(name + "nfaces", &nfaces, {1});
            fs.put_var(name + "gll_nodes1", bdry.gll_nodes1.data_handle(), {nfaces, NGLLSF});
            fs.put_var(name + "face_ielem1", bdry.face_ielem1.data_handle(), {nfaces});
            fs.put_var(name + "gll_nodes2", bdry.gll_nodes2.data_handle(), {nfaces, NGLLSF});
            fs.put_var(name + "face_ielem2", bdry.face_ielem2.data_handle(), {nfaces});
            fs.put_var(name + "jacoSFw", bdry.jacoSFw.data_handle(), {nfaces, NGLLSF});
            fs.put_var(name + "norm", bdry.norm.data_handle(), {nfaces, NGLLSF, NDIM});
        }
    }

    // abc
    fs.put_attr("ENABLE_PML",&ENABLE_PML,1);
    fs.put_attr("ENABLE_SPONGE",&ENABLE_SPONGE,1);
    if(ENABLE_PML || ENABLE_SPONGE) {
        fs.put_var("abs_damping_x", abs_damping_x.data_handle(), {nelmnts_abs, NGLLEM});
        fs.put_var("abs_damping_y", abs_damping_y.data_handle(), {nelmnts_abs, NGLLEM});
        fs.put_var("abs_damping_z", abs_damping_z.data_handle(), {nelmnts_abs, NGLLEM});
        fs.put_var("abs_thick", abs_thick.data_handle(), {nelmnts_abs, NDIM});
        fs.put_attr("abs_thickness_x",&abs_thickness_x,1);
        fs.put_attr("abs_thickness_y",&abs_thickness_y,1);
        fs.put_attr("abs_thickness_z",&abs_thickness_z,1);
    }

    // save all boundary surfaces, including pml boundary if pml is enabled
    fs.create_group("boundary_surfaces");
    for(const auto &[surface_name, bdry]: boundary_surfaces) {
        int nfaces = bdry.nfaces;
        std::string name = "boundary_surfaces/" + surface_name;
        fs.create_group(name);
        name += "/";
        fs.put_var(name + "nfaces", &nfaces, {1});
        fs.put_var(name + "gll_nodes", bdry.gll_nodes.data_handle(), {nfaces, NGLLSF});
        fs.put_var(name + "face_ielem", bdry.face_ielem.data_handle(), {nfaces});
        fs.put_var(name + "jacoSFw", bdry.jacoSFw.data_handle(), {nfaces, NGLLSF});
        fs.put_var(name + "norm", bdry.norm.data_handle(), {nfaces, NGLLSF, NDIM});

        // save face_ptr for each physics type
        fs.put_var(name + "face_ptr", bdry.face_ptr.data(), {nphys + 1});
    }

    // save all boundary nodes
    fs.create_group("boundary_nodes");
    for(const auto &[node_name, bdry]: boundary_nodes) {
        int npts = bdry.npts;
        std::string name = "boundary_nodes/" + node_name;
        fs.create_group(name);
        name += "/";
        fs.put_var(name + "npts", &npts, {1});
        fs.put_var(name + "nodes_id", bdry.nodes_id.data_handle(), {npts, 2});

        // save node_ptr for each physics type
        fs.put_var(name + "node_ptr", bdry.node_ptr.data(), {nphys + 1});
    }

    // write communication boundaries
    int comm_size = nbr_indices.size();
    fs.put_var("comm_size", &comm_size, {1});
    fs.put_var("num_nbrs", &num_nbrs, {1});
    fs.put_var("nbr_ptr", nbr_ptr.data(), {num_nbrs + 1});
    fs.put_var("nbr_ranks", nbr_ranks.data(), {num_nbrs});
    fs.put_var("nbr_indices", nbr_indices.data(), {comm_size});

    // close current hdf5 file
    fs.close();
}

/**
 * @brief read mesh from mesh.h5 file
 * 
 */
void Mesh::
read()
{
    using namespace constants;

    // get current rank
    int myrank = mpi::rank();
    int nprocs = mpi::size();
    if(myrank == 0) {
        fmt::print("\n====================================\n");
        fmt::print("reading WaveSem3D mesher ...\n");
    } 

    // open a hdf5 file
    const std::string filename = IO::MESH_FILE;
    HDF5File fs(filename,"r");

    // read common constants
    int nprocs_in;
    fs.get_attr("nprocs",&nprocs_in,1);
    if(nprocs != nprocs_in){
        if(myrank == 0){
            fmt::print("the current procs is incompatible with procs in h5 file\n");
            fmt::print("current procs : {}\n",nprocs);
            fmt::print("procs in h5 : {}\n",nprocs_in);
        }
        mpi::abort();
    }
    fs.get_attr("is_spherical",&is_spherical,1);
    fs.get_attr("SCALE_LENGTH",&SCALE_LENGTH,1);

    // read physics batches
    int nmats = (int) MaterialType::SIZE;
    std::vector<int> batches_vec(nmats * 5);
    auto batches = View(&batches_vec[0], nmats, 5);
    fs.get_var("material_batches", batches_vec.data(), {nmats, 5});
    std::vector<MaterialBatch> layout(nmats);
    for(int i = 0; i < nmats; i ++) {
        layout[i].start_index    = batches(i,0);
        layout[i].cnt_reg_mpi    = batches(i,1);
        layout[i].cnt_pml_mpi    = batches(i,2);
        layout[i].cnt_reg_inner  = batches(i,3);
        layout[i].cnt_pml_inner  = batches(i,4);
    }

    // read has_material
    has_material.resize(nmats);
    fs.get_attr("has_material", has_material.data(), nmats);
    
    // read constants for each proc
    fs.get_var("nelmnts", &nelmnts, {1});
    fs.get_var("ndof", &ndof, {1});
    fs.get_var("maxcolors", &maxcolors, {1});

    // initialize
    this -> initialize(nelmnts, layout);

    // count global elements and dof
    auto psum_glob = [](int local_val) {
        int64_t global_val = 0;
        int64_t local_val_ = local_val;
        mpi::sum_all(&local_val_, &global_val, 1);
        return global_val;
    };

    // print info
    int64_t nelmnts_glob = psum_glob(nelmnts);
    int64_t ndof_glob = psum_glob(ndof);
    const std::vector<std::string> &physics_names = IO::MATERIAL_TYPE_NAMES;
    std::vector<int64_t> physics_nelmnts(nmats);
    for(int im = 0; im < nmats; im ++) {
        int nelem_phy = elem_counts[im];
        physics_nelmnts[im] = psum_glob(nelem_phy);
    }

    if(myrank == 0){
        fmt::print("\nnelmnts = {} ndof = {} in rank 0\n", nelmnts, ndof);
        fmt::print("no. elemnts in total: {}\n", nelmnts_glob);
        fmt::print("total dof: NDof = {}\n", ndof_glob);

        fmt::print("\n");
        for(int im = 0; im < nmats; im ++) {
            fmt::print("no. of elements for material {} in rank 0 = {}\n",
                physics_names[im],
                elem_counts[im]);
        }
        fmt::print("\n");
        for(int im = 0; im < nmats; im ++) {
            fmt::print("no. of elements for material {} in total = {}\n",
                physics_names[im],
                physics_nelmnts[im]);
        }
    }

    // allocate space for coordinates
    globcoord = pool_.addHost<Real>("globcoord", ndof, NDIM);

    // read material flag
    fs.get_var("is_abs", is_abs.data(), {nelmnts});
    // infinite-element flag: optional, so meshes written before the feature
    // (or without it) still load with every element finite. Test on `dims`,
    // which inquire_var broadcasts on every rank; its return value is a valid
    // hid only on rank 0 in the serial-HDF5 fallback.
    {
        std::vector<hsize_t> dims;
        // has_var, not inquire_var: the latter hands back an OPEN dataset, and
        // dropping it on the floor here kept mesh.h5 open for the rest of the
        // run. Harmless in the usual pipeline, but xcube2sph reads the mesh and
        // then rewrites it, and H5Fcreate refuses to truncate an open file.
        if(fs.has_var("is_inf_elem", dims)) {
            fs.get_var("is_inf_elem", is_inf_elem.data(), {nelmnts});
            fs.get_attr("inf_inner_radius", &inf_inner_radius, 1);
        }
    }
    fs.get_var("elem_mat_type", elem_mat_type.data(), {nelmnts});
    fs.get_var("elem_mat_id", elem_mat_id.data(), {nelmnts});
    int nmat_ids;
    fs.get_attr("nmat_ids",&nmat_ids,1);
    mat_id_list.resize(nmat_ids);
    fs.get_attr("mat_id_list",mat_id_list.data(),nmat_ids);

    // read colors
    colors.resize(nelmnts);
    fs.get_var("mesh_colors", colors.data(), {nelmnts});

    // detect different regions
    this -> nelmnts_abs = detect_elements(nelmnts,abs_map,g2abs_map,is_abs.data());

    // coordinates
    if(myrank == 0) fmt::print("\nreading coordinates ...\n");
    fs.get_var("globcoord", globcoord.data_handle(), {ndof, NDIM});
    for(int inode = 0; inode < ndof; inode++) {
        for(int idim = 0; idim < NDIM; idim++) {
            globcoord(inode,idim) /= SCALE_LENGTH;
        }
    }
    Real coord[NDIM*2];
    for(int idim = 0; idim < NDIM; idim ++) {
        coord[idim] = globcoord(0,idim);
        coord[idim + NDIM] = globcoord(0,idim);
        for(int inode = 1; inode < ndof; inode++) {
            coord[idim] = std::min(coord[idim], globcoord(inode,idim));
            coord[idim + NDIM] = std::max(coord[idim + NDIM], globcoord(inode,idim));
        }
    }

    Real coord_glob[NDIM*2];
    mpi::allreduce(coord,coord_glob,NDIM,MPI_MIN);
    mpi::allreduce(coord+NDIM,coord_glob+NDIM,NDIM,MPI_MAX);
    for(int idim = 0; idim < NDIM; idim ++) {
        coord[idim] = coord_glob[idim] * SCALE_LENGTH;
        coord[idim + NDIM] = coord_glob[idim + NDIM] * SCALE_LENGTH;
    }
    if(myrank == 0){
        fmt::print("xmin xmax = {:g} {:g}\n",coord[0],coord[NDIM]);
        fmt::print("ymin ymax = {:g} {:g}\n",coord[1],coord[NDIM+1]);
        if(NDIM == 3){
            fmt::print("zmin zmax = {:g} {:g}\n",coord[2],coord[NDIM+2]);
        }
        fmt::print("Scale length = {:g}\n",SCALE_LENGTH);
    }

    // control points
    fs.get_var("skelcoord", skelcoord.data_handle(), {nelmnts, NCTRLEM,NDIM});
    for(size_t i = 0; i < skelcoord.size(); i++) {
        skelcoord.data_handle()[i] /= (double)SCALE_LENGTH;
    }

    // create KDTree
    this -> create_KDTree_();

    // derivatives
    fs.get_var("connectivity", conn.data_handle(), {nelmnts, NGLLEM});
    fs.get_var("jacodet", jacodet.data_handle(), {nelmnts, NGLLEM});
    fs.get_var("jacomat", jacomat.data_handle(), {nelmnts, NDIM, NDIM, NGLLEM});

    // read coupling surfaces
    std::vector<std::string> obj_names;
    fs.inquire_grp("/coupling_surfaces", obj_names);
    for(const auto &surface_name: obj_names) {  
        // named after the two materials, IO::coupling_surface_name; a mesh.h5
        // written before the material names were adopted (acoustic_elastic)
        // has to be meshed again
        const auto us = surface_name.find('_');
        if(us == std::string::npos ||
           IO::material_type(surface_name.substr(0, us)) < 0 ||
           IO::material_type(surface_name.substr(us + 1)) < 0) {
            throw std::runtime_error(
                "Mesh::read error: coupling surface '" + surface_name + "' is not "
                "named <material>_<material> (e.g. fluid_solid); this mesh.h5 was "
                "written by an older mesher, run it again");
        }
        int nfaces;
        coupling_surfaces.insert({surface_name, CouplingFaces()});
        if(myrank == 0) fmt::print("\nreading coupling surface {} ...\n",surface_name);
        auto &discon = coupling_surfaces[surface_name];
        std::string name = "coupling_surfaces/" + surface_name + "/";
        fs.get_var(name + "nfaces", &nfaces, {1});
        discon.initialize(nfaces);
        fs.get_var(name + "gll_nodes1", discon.gll_nodes1.data_handle(), {nfaces, NGLLSF});
        fs.get_var(name + "face_ielem1", discon.face_ielem1.data_handle(), {nfaces});
        fs.get_var(name + "gll_nodes2", discon.gll_nodes2.data_handle(), {nfaces, NGLLSF});
        fs.get_var(name + "face_ielem2", discon.face_ielem2.data_handle(), {nfaces});
        fs.get_var(name + "jacoSFw", discon.jacoSFw.data_handle(), {nfaces, NGLLSF});
        fs.get_var(name + "norm", discon.norm.data_handle(), {nfaces, NGLLSF, NDIM});
    }

    // read boundary surfaces
    fs.inquire_grp("/boundary_surfaces", obj_names);
    for(const auto &surface_name: obj_names) {
        int nfaces;
        boundary_surfaces.insert({surface_name, BoundaryFaces()});
        if(myrank == 0) fmt::print("\nreading boundary surface {} ...\n",surface_name);
        auto &bdry = boundary_surfaces[surface_name];
        std::string name = "boundary_surfaces/" + surface_name + "/";
        fs.get_var(name + "nfaces", &nfaces, {1});
        bdry.initialize(nfaces);
        fs.get_var(name + "gll_nodes", bdry.gll_nodes.data_handle(), {nfaces, NGLLSF});
        fs.get_var(name + "face_ielem", bdry.face_ielem.data_handle(), {nfaces});
        fs.get_var(name + "jacoSFw", bdry.jacoSFw.data_handle(), {nfaces, NGLLSF}); 
        fs.get_var(name + "norm", bdry.norm.data_handle(), {nfaces, NGLLSF, NDIM});

        // sort the boundary faces
        bdry.sort(elem_counts.data(),elem_offset.data(),nmats);
    }

    // read boundary nodes
    fs.inquire_grp("/boundary_nodes", obj_names);
    for(const auto &node_name: obj_names) {
        int npts;
        boundary_nodes.insert({node_name, BoundaryNodes()});
        if(myrank == 0) fmt::print("\nreading boundary nodes {} ...\n",node_name);
        auto &bdry = boundary_nodes[node_name];
        std::string name = "boundary_nodes/" + node_name + "/";
        fs.get_var(name + "npts", &npts, {1});
        bdry.initialize(npts);
        fs.get_var(name + "nodes_id", bdry.nodes_id.data_handle(), {npts, 2});

        // sort the boundary nodes
        bdry.sort(elem_counts.data(),elem_offset.data(),nmats);
    }

    int nelmnts_abs_glob = (int)psum_glob(nelmnts_abs);
    if(myrank == 0){
        if(nelmnts_abs_glob > 0)
        fmt::print("\ndetecting CPML/Sponge regions: nelmnts_abs = {}\n",nelmnts_abs_glob); 
    }
    fs.get_attr("ENABLE_PML",&ENABLE_PML,1);
    fs.get_attr("ENABLE_SPONGE",&ENABLE_SPONGE,1);
    this->initialize_abs(nelmnts_abs,ENABLE_PML,ENABLE_SPONGE);
    if(ENABLE_PML || ENABLE_SPONGE) {
        if(myrank == 0) fmt::print("\nreading abs profiles ...\n");
        fs.get_attr("abs_thickness_x",&abs_thickness_x,1);
        fs.get_attr("abs_thickness_y",&abs_thickness_y,1);
        fs.get_attr("abs_thickness_z",&abs_thickness_z,1);
        fs.get_var("abs_damping_x", abs_damping_x.data_handle(), {nelmnts_abs, NGLLEM});
        fs.get_var("abs_damping_y", abs_damping_y.data_handle(), {nelmnts_abs, NGLLEM});
        fs.get_var("abs_damping_z", abs_damping_z.data_handle(), {nelmnts_abs, NGLLEM});

        // per-side thickness: optional, so meshes written before it still load. has_var
        // broadcasts `dims`, so every rank takes the same branch.
        std::vector<hsize_t> dims;
        if(fs.has_var("abs_thick", dims)) {
            fs.get_var("abs_thick", abs_thick.data_handle(), {nelmnts_abs, NDIM});
        }
        else {
            // an old mesh: only the larger side's thickness is known, per direction.
            // Using it for every element reproduces the old normalization of d0.
            if(myrank == 0) {
                fmt::print("WARNING: mesh file has no \"abs_thick\" dataset (written by an "
                           "older xmesh3D); using the max layer thickness per direction "
                           "for both sides. Re-mesh if the absorbing layers are asymmetric.\n");
            }
            const Real thick[NDIM] = {abs_thickness_x, abs_thickness_y, abs_thickness_z};
            for(int ielem = 0; ielem < nelmnts_abs; ielem ++) {
                for(int d = 0; d < NDIM; d ++) {
                    abs_thick(ielem,d) = thick[d];
                }
            }
        }
    }

    if(ENABLE_SPONGE) {
    }

    // read communication boundaries
    if(myrank == 0) fmt::print("\nreading Communication layers ...\n");
    int comm_size = 0;
    fs.get_var("num_nbrs", &num_nbrs, {1});
    fs.get_var("comm_size", &comm_size, {1});

    // allocate space
    nbr_ranks.resize(num_nbrs);
    nbr_ptr.resize(num_nbrs + 1);
    nbr_indices.resize(comm_size);

    fs.get_var("nbr_ptr", nbr_ptr.data(), {num_nbrs + 1});
    fs.get_var("nbr_ranks", nbr_ranks.data(), {num_nbrs});
    fs.get_var("nbr_indices", nbr_indices.data(), {comm_size});
    
    // close current hdf5 file
    fs.close();

    // finish
    if(myrank == 0) {
        fmt::print("\nfinish reading mesh\n");
        fmt::print("====================================\n");
    }
}

/**
 * @brief Write every boundary surface and coupling surface of this mesh into a
 *        single VTKHDF PartitionedDataSetCollection file. Each surface becomes a
 *        named block (boundary surfaces by their map key, coupling surfaces by
 *        their coupling-type name). For coupling surfaces only the media-a side is
 *        written; the media-b side is geometrically coincident with it.
 * @param vtkfile output filename
 */
void Mesh::
write_surfaces_vtk(const std::string &vtkfile) const
{
    VTKWriter writer(nelmnts, ndof, conn.data_handle(),
                     globcoord.data_handle(), SCALE_LENGTH);

    // PartitionedDataSetCollection header (Type + Version only)
    writer.write_header_surface(vtkfile);

    // write_data_surface issues collective HDF5 calls (put_var gathers to rank 0),
    // so every rank must call it for the same surfaces in the same order. Ranks
    // whose partition has no faces for a surface simply contribute nothing. This
    // mirrors the discipline in Mesh::write(): iterate boundary_surfaces without
    // skipping on the local count, and gate coupling surfaces on the global count.

    // boundary surfaces, keyed by surface name (all ranks share the same keys)
    for(const auto &[name, bdry] : boundary_surfaces) {
        writer.write_data_surface(
            bdry.nfaces,
            bdry.face_ielem.data_handle(),
            bdry.gll_nodes.data_handle(),
            name, vtkfile
        );
    }

    // coupling surfaces, keyed by coupling-type name (media-a side)
    for(const auto &[surface_name, coup] : coupling_surfaces) {
        writer.write_data_surface(
            coup.nfaces,
            coup.face_ielem1.data_handle(),
            coup.gll_nodes1.data_handle(),
            surface_name, vtkfile
        );
    }
}

} // namespace WaveSem3D