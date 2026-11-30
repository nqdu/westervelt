#include "mesh/Mesh.hpp"

#include "constants.hpp"
#include "share/misc/KDTree.hpp"

#include <cstring>

namespace WaveSem3D {

/**
 * @brief allocate space for boundary faces only on host 
 * 
 * @param nfaces_in # of faces
 */
void BoundaryFaces::
initialize(int nfaces_in)
{
    using constants ::NGLLSF;

    dm_ptr = std::make_unique<detail::DataManager>(detail::MemorySpace::Host);

    nfaces = nfaces_in;
    gll_nodes = dm_ptr->add<int>("gll_nodes", nfaces,NGLLSF);
    face_ielem = dm_ptr->add<int>("face_ielem", nfaces);
    jacoSFw = dm_ptr->add<Real>("jacoSFw", nfaces,NGLLSF);
    norm = dm_ptr->add<Real>("norm", nfaces,NGLLSF,constants::NDIM);
}

/**
 * @brief sort by physics-based order: physics 1, physics 2, ..., physics n, and then by element index
 * @param elem_counts elem counts for each material type
 * @param elem_offset elem offset for each material type
 * @param nphysics # of physics types
 */
void BoundaryFaces::sort(const int *elem_counts, const int *elem_offset, int nphysics)
{
    // classify an element into its physics/material batch: material m owns the
    // contiguous range [elem_offset[m], elem_offset[m] + elem_counts[m]).
    // Elements that match no batch (shouldn't happen for valid mesh data) sort
    // last, after all real materials.
    auto material_of = [&](int ielem) {
        for(int m = 0; m < nphysics; ++m) {
            if(ielem >= elem_offset[m] && ielem < elem_offset[m] + elem_counts[m]) {
                return m;
            }
        }
        std::string info = "Element " + std::to_string(ielem) + " does not belong to any material batch";
        mpi::abort(info);
        return nphysics; // unreachable: mpi::abort terminates; keeps the lambda well-defined
    };

    // sort key per face: (physics order, element index, original face index)
    struct FaceKey { int imat, ielem, iface; };
    std::vector<FaceKey> keys(nfaces);
    for(int i = 0; i < nfaces; ++i) {
        const int ielem = face_ielem[i];
        keys[i] = FaceKey{material_of(ielem), ielem, i};
    }

    // sort by physics 1, physics 2, ..., physics n, and then by element index.
    // stable, because one element may carry several faces of the same surface (a
    // corner of a discontinuity box, say) and the key does not separate them: the
    // solver re-sorts what the mesher wrote, so ties must keep the incoming order
    // or the two would disagree on the face order the boundary field files use.
    std::stable_sort(keys.begin(), keys.end(), [](const FaceKey &a, const FaceKey &b) {
        if(a.imat != b.imat) return a.imat < b.imat;
        return a.ielem < b.ielem;
    });

    // create new arrays to hold sorted data
    std::vector<int> sorted_gll_nodes(nfaces * constants::NGLLSF);
    std::vector<int> sorted_face_ielem(nfaces);
    std::vector<Real> sorted_jacoSFw(nfaces * constants::NGLLSF);
    std::vector<Real> sorted_norm(nfaces * constants::NGLLSF * constants::NDIM);

    // fill the new arrays with sorted data
    using constants::NGLLSF;
    using constants::NDIM;
    for(int i = 0; i < nfaces; ++i) {
        const int original_index = keys[i].iface;
        sorted_face_ielem[i] = face_ielem[original_index];
        for(int j = 0; j < NGLLSF; ++j) {
            int idx = i * NGLLSF + j;
            sorted_gll_nodes[idx] = gll_nodes(original_index,j);
            sorted_jacoSFw[idx] = jacoSFw(original_index,j);
            for(int d = 0; d < NDIM; ++d) {
                sorted_norm[idx * NDIM + d] = norm(original_index,j,d);
            }
        }
    }

    // save face_ptr for each physics/material type, shape(nmaterials + 1), CSR
    // index: material m's faces are keys[face_ptr[m] .. face_ptr[m+1]). keys is
    // sorted by (imat, ielem), so each material occupies one contiguous block;
    // materials with zero faces get a zero-width range (face_ptr[m] == face_ptr[m+1]).
    face_ptr.assign(nphysics + 1, nfaces);
    face_ptr[0] = 0;
    int next_mat = 0;
    for(int i = 0; i < nfaces; ++i) {
        while(next_mat < keys[i].imat) {
            face_ptr[next_mat + 1] = i;
            ++next_mat;
        }
    }
    while(next_mat < nphysics) {
        face_ptr[next_mat + 1] = nfaces;
        ++next_mat;
    }

    // copy to the original arrays
    memcpy(gll_nodes.data_handle(), sorted_gll_nodes.data(), sizeof(int) * nfaces * NGLLSF);
    memcpy(face_ielem.data_handle(), sorted_face_ielem.data(), sizeof(int) * nfaces);
    memcpy(jacoSFw.data_handle(), sorted_jacoSFw.data(), sizeof(Real) * nfaces * NGLLSF);
    memcpy(norm.data_handle(), sorted_norm.data(), sizeof(Real) * nfaces * NGLLSF * NDIM);

}


/**
 * @brief allocate space for boundary nodes only on host
 *
 * @param npts_in # of nodes
 */
void BoundaryNodes::
initialize(int npts_in)
{
    dm_ptr = std::make_unique<detail::DataManager>(detail::MemorySpace::Host);

    npts = npts_in;
    nodes_id = dm_ptr->add<int>("nodes_id", npts, 2);
}

/**
 * @brief sort by physics-based order: physics 1, physics 2, ..., physics n, and then by element index
 * @param elem_counts elem counts for each material type
 * @param elem_offset elem offset for each material type
 * @param nphysics # of physics types
 */
void BoundaryNodes::sort(const int *elem_counts, const int *elem_offset, int nphysics)
{
    // classify an element into its physics/material batch: material m owns the
    // contiguous range [elem_offset[m], elem_offset[m] + elem_counts[m]).
    // Elements that match no batch (shouldn't happen for valid mesh data) sort
    // last, after all real materials.
    auto material_of = [&](int ielem) {
        for(int m = 0; m < nphysics; ++m) {
            if(ielem >= elem_offset[m] && ielem < elem_offset[m] + elem_counts[m]) {
                return m;
            }
        }
        std::string info = "Element " + std::to_string(ielem) + " does not belong to any material batch";
        mpi::abort(info);
        return nphysics; // unreachable: mpi::abort terminates; keeps the lambda well-defined
    };

    // sort key per node: (physics order, element index, original node index)
    struct NodeKey { int imat, ielem, ipt; };
    std::vector<NodeKey> keys(npts);
    for(int i = 0; i < npts; ++i) {
        const int ielem = nodes_id(i,0);
        keys[i] = NodeKey{material_of(ielem), ielem, i};
    }

    // sort by physics 1, physics 2, ..., physics n, and then by element index
    std::sort(keys.begin(), keys.end(), [](const NodeKey &a, const NodeKey &b) {
        if(a.imat != b.imat) return a.imat < b.imat;
        return a.ielem < b.ielem;
    });

    // create new array to hold sorted data
    std::vector<int> sorted_nodes_id(npts * 2);
    for(int i = 0; i < npts; ++i) {
        const int original_index = keys[i].ipt;
        sorted_nodes_id[i * 2 + 0] = nodes_id(original_index,0);
        sorted_nodes_id[i * 2 + 1] = nodes_id(original_index,1);
    }

    // save node_ptr for each physics/material type, shape(nmaterials + 1), CSR
    // index: material m's nodes are keys[node_ptr[m] .. node_ptr[m+1]). keys is
    // sorted by (imat, ielem), so each material occupies one contiguous block;
    // materials with zero nodes get a zero-width range (node_ptr[m] == node_ptr[m+1]).
    node_ptr.assign(nphysics + 1, npts);
    node_ptr[0] = 0;
    int next_mat = 0;
    for(int i = 0; i < npts; ++i) {
        while(next_mat < keys[i].imat) {
            node_ptr[next_mat + 1] = i;
            ++next_mat;
        }
    }
    while(next_mat < nphysics) {
        node_ptr[next_mat + 1] = npts;
        ++next_mat;
    }

    // copy to the original array
    memcpy(nodes_id.data_handle(), sorted_nodes_id.data(), sizeof(int) * npts * 2);
}


/**
 * @brief allocate space for Coupling faces only on host
 *
 * @param nfaces_in # of faces
 */
void CouplingFaces::
initialize(int nfaces_in)
{
    using constants ::NGLLSF;
    nfaces = nfaces_in;

    dm_ptr = std::make_unique<detail::DataManager>(detail::MemorySpace::Host);

    gll_nodes1 = dm_ptr->add<int>("gll_nodes1", nfaces,NGLLSF);
    face_ielem1 = dm_ptr->add<int>("face_ielem1", nfaces);
    gll_nodes2 = dm_ptr->add<int>("gll_nodes2", nfaces,NGLLSF);
    face_ielem2 = dm_ptr->add<int>("face_ielem2", nfaces);
    jacoSFw = dm_ptr->add<Real>("jacoSFw", nfaces,NGLLSF);
    norm = dm_ptr->add<Real>("norm", nfaces,NGLLSF,constants::NDIM);
}



/**
 * @brief initialize mesh by allocating memories on host 
 * 
 * @param nelmnts_in # of elements 
 */
void Mesh:: 
initialize(int nelmnts_in, const std::vector<MaterialBatch> &layout)
{
    using namespace constants;

    // copy input variables
    nelmnts = nelmnts_in; 
    material_batches = layout;

    // resize connectivity matrix and jacobian
    conn = this->add<int>("conn", nelmnts, NGLLEM);
    jacomat = this->add<Real>("jacomat", nelmnts, NDIM, NDIM, NGLLEM);
    jacodet = this->add<Real>("jacodet", nelmnts, NGLLEM);

    // element material type
    elem_mat_type.resize(nelmnts);
    elem_mat_id.resize(nelmnts);

    // resize flags
    is_abs.resize(nelmnts);
    g2abs_map.resize(nelmnts);
    is_inf_elem.assign(nelmnts, 0);
    inf_inner_radius = 0.0;

    // colors
    colors.resize(nelmnts);

    // coordinates
    skelcoord = this->add<double>("skelcoord", nelmnts, NCTRLEM, NDIM);

    // check if has material
    int nmats = layout.size();
    elem_offset.resize(nmats);
    has_material.resize(nmats);
    elem_counts.resize(nmats);
    for(int imat = 0; imat < nmats; imat ++) {
        elem_offset[imat] = layout[imat].start_index;

        // get locally no. of special elements
        int nspec_mat = layout[imat].cnt_reg_mpi + layout[imat].cnt_reg_inner +
                           layout[imat].cnt_pml_mpi + layout[imat].cnt_pml_inner;
        
        // check globally if has this material
        int nspec_mat_glob = 0;
        mpi::allreduce(&nspec_mat,&nspec_mat_glob,1,MPI_SUM);
        has_material[imat] = (nspec_mat_glob > 0);

        // store element counts
        elem_counts[imat] = nspec_mat;
    }
}

/**
 * @brief allocating PML arrays
 * 
 * @param nelmnts_abs_in # of PML elements
 */
void Mesh::
initialize_abs(int nelmnts_abs_in,bool enable_pml,bool enable_taper)
{
    using constants::NGLLEM;
    nelmnts_abs = nelmnts_abs_in;
    this -> ENABLE_PML = enable_pml;
    this -> ENABLE_SPONGE = enable_taper;

    if(ENABLE_PML || ENABLE_SPONGE) {
        abs_damping_x = this->add<Real>("abs_damping_x", nelmnts_abs, NGLLEM);
        abs_damping_y = this->add<Real>("abs_damping_y", nelmnts_abs, NGLLEM);
        abs_damping_z = this->add<Real>("abs_damping_z", nelmnts_abs, NGLLEM);
        abs_thick = this->add<Real>("abs_thick", nelmnts_abs, constants::NDIM);
    }
    
    if(ENABLE_SPONGE) {
    }
}

/**
 * @brief create kdtree by using the md-points 
 */
void Mesh:: 
create_KDTree_()
{
    using namespace constants; 

    // create kdtree by using the mid-point coordinates
    std::vector<std::array<double,3>> md_pts(nelmnts);

    for(int iel = 0; iel < nelmnts; iel ++){
    for(int idim = 0; idim < NDIM; idim ++) {
        double s = 0.;
        for(int ic = 0; ic < NCTRLEM; ic ++){
            s += skelcoord(iel,ic,idim);
        }
        md_pts[iel][idim] = s / NCTRLEM;
    }}
    kdtree_.build(md_pts);
}

/**
 * @brief build global to local dof mapping for this material
 * 
 * @param mat_type material type index
 * @param global_id_lookup lookup table for global to local dof mapping, shape(mesh.ndof)
 * @return int number of dof for this material
 */
int Mesh::
build_material_dof_table(
    int mat_type,
    int *global_id_lookup
) const 
{   
    // set -1 to all
    std::fill(global_id_lookup, global_id_lookup + ndof, -1);

    // now loop each elemnt in this material
    int ndof_mat = 0;
    int start_elem = elem_offset[mat_type];
    int nelem_mat = elem_counts[mat_type];
    for(int ielem = start_elem; ielem < start_elem + nelem_mat; ielem ++){
        for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
            int gid = conn(ielem,igll3);
            if(global_id_lookup[gid] == -1) {
                global_id_lookup[gid] = ndof_mat;
                ndof_mat += 1;
            }
        }
    }

    return ndof_mat;
}

/**
 * @brief Build material-specific connectivity array from global connectivity
 * 
 * @param mat_type Material type index
 * @param global_id_lookup Lookup table mapping global DOF IDs to material-local IDs
 * @param conn_mat Output connectivity array for this material
 */
void Mesh::
build_material_connectivity(
    int mat_type,
    const int *global_id_lookup,
    std::vector<int> &conn_mat
) const
{
    using namespace constants;
    conn_mat.resize(elem_counts[mat_type] * NGLLEM);
    int start_elem = elem_offset[mat_type];
    int nelem_mat = elem_counts[mat_type];
    for(int ielem = 0; ielem < nelem_mat; ielem ++){
        int glob_ielem = ielem + start_elem;
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int gid = conn(glob_ielem,igll3);
            conn_mat[ielem * NGLLEM + igll3] = global_id_lookup[gid];
        }
    }
}

/**
 * @brief Build global connectivity arrays, ndofs = sum of dofs for all materials, and global id = local id + offset for this material
 * @param conn_global Output global connectivity array, shape (nelmnts, NGLLEM), with global DOF IDs
 * @return int total number of DOFs across all materials
 */
int Mesh::
build_global_connectivity(
   View<int,2> conn_glob
) const
{
    using namespace constants;

    std::vector<int> global_id_lookup(ndof);

    // loop each material and fill in the global connectivity
    const int nmaterials = material_batches.size();
    std::vector<int> dof_per_mat(nmaterials + 1, 0);
    for(int im = 0; im < nmaterials; im ++) {
        int ndof_mat = this -> build_material_dof_table(im, global_id_lookup.data()); 
        dof_per_mat[im + 1] = ndof_mat + dof_per_mat[im];

        // build material connectivity for this material, which will be used to fill in the global connectivity
        int start_elem = elem_offset[im];
        int nelem_mat = elem_counts[im];
        std::vector<int> conn_mat(nelem_mat * NGLLEM);
        this -> build_material_connectivity(im, global_id_lookup.data(), conn_mat);

        for(int ielem = 0; ielem < nelem_mat; ielem ++){
            int glob_ielem = ielem + start_elem;
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
                int id = conn_mat[ielem * NGLLEM + igll3];
                conn_glob(glob_ielem, igll3) = id + dof_per_mat[im]; // global id = local id + offset for this material
            }
        }
    }

    // get all dofs dof_all = ndof_el + ndof_ac + ndof_poror + ...
    int ndof_all = dof_per_mat[nmaterials];

    return ndof_all;
}

/**
 * @brief create global neighbor info for MPI communication, which will be used to create PETSc VecScatter for vector communication
 * @param g_nbr_ptr Output neighbor pointer array for global DOF indices, shape(num_nbrs + 1), g_nbr_ptr[i] is the starting index of neighbor i in g_nbr_indices
 * @param g_nbr_indices Output neighbor indices for global DOF indices, shape(g_nbr_ptr[num_nbrs]), global DOF indices of the neighboring points to communicate
 */
void Mesh::create_global_neighbor_info(
    std::vector<int> &g_nbr_ptr,
    std::vector<int> &g_nbr_indices
) const
{
    g_nbr_ptr.resize(num_nbrs + 1);
    g_nbr_ptr[0] = 0;

    // loop each material and fill in the global connectivity
    const int nmaterials = material_batches.size();
    std::vector<int> dof_per_mat(nmaterials + 1, 0);
    std::vector<int> global_id_lookup(ndof);

    // node id
    std::vector<int> filtered_id; filtered_id.reserve(ndof * 2); // 
    std::vector<int> npts_nbr(num_nbrs, 0);
    for(int im = 0; im < nmaterials; im ++) {
        int ndof_mat = this -> build_material_dof_table(im, global_id_lookup.data()); 
        dof_per_mat[im + 1] = ndof_mat + dof_per_mat[im];

        // loop each neighbor and fill in the global neighbor indices
        for(int ineigh = 0; ineigh < num_nbrs; ineigh ++) {
            int start = nbr_ptr[ineigh];
            int end = nbr_ptr[ineigh + 1];
            for(int ipt = start; ipt < end; ipt ++) {
                int ig = nbr_indices[ipt];
                int inode = global_id_lookup[ig];
                if(inode >= 0) { // if this dof is in this material
                    filtered_id.push_back(inode + dof_per_mat[im]); // global id = local id + offset for this material
                    npts_nbr[ineigh] ++;
                }
            }
        }
    }

    // fill in g_nbr_ptr
    for(int ineigh = 0; ineigh < num_nbrs; ineigh ++) {
        g_nbr_ptr[ineigh + 1] = g_nbr_ptr[ineigh] + npts_nbr[ineigh];
    }

    // loop each neighbor and fill in the global neighbor indices
    g_nbr_indices.resize(filtered_id.size());
    for(size_t i = 0; i < filtered_id.size(); i ++) {
        g_nbr_indices[i] = filtered_id[i];
    }
}

} // end namespace WaveSem3D