#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"
#include "share/quadrature/libgll.hpp"

#include "mesh/PhysicsType.hpp"

#include "generate_mesh/MeshParams.hpp"
#include "generate_mesh/metis_interface.hpp"
#include "mesh/mesh_utils.hpp"


#include <fmt/format.h>
#include <iostream>

namespace WaveSem3D {

/**
 * @brief partitioning by metis
 * 
 */
void MeshParams::
partition(){    
    // mpi rank and size
    int myrank = mpi::rank();
    int nprocs = mpi::size();
    using namespace constants;

    // partition
    if(myrank == 0) {
        // get discons 
        int ntypes = domain_phy_type.size();
        std::vector<std::vector<std::tuple<int,int>>> dis_elm;
        auto ibool_skel_view = View<const int, 2>(ibool_skel.data(), nelmnts, NCTRLEM);
        find_media_discon(ibool_skel_view,elem_mat_id.data(),ntypes,dis_elm);
        int ns = 0;
        for(int it = 0; it < ntypes * (ntypes-1)/2; it ++){
            ns += dis_elm[it].size();
        }
        discon_elems_2d.resize(ns*2);
        auto discon_elems = View(discon_elems_2d.data(), ns, 2);
        ns = 0;
        for(int it = 0; it < ntypes * (ntypes-1)/2; it ++){
        for(auto &p : dis_elm[it]) {
            std::tie(discon_elems(ns,0),discon_elems(ns,1)) = p;
            ns += 1;
        }}

        // partition by metis 
        std::vector<uint8_t> is_pml(nelmnts, 0);
        for(int ielem = 0; ielem < nelmnts; ielem ++) {
            // only add weights to abs for PML
            is_pml[ielem] = is_abs[ielem] && (ABS_TYPE == 2);
        }

        auto contact_points = View<int, 2>(contact_points_2d.data(), contact_points_2d.size()/8, 8);
        auto ibool_skel_view = View<const int, 2>(ibool_skel.data(), nelmnts, NCTRLEM);
        partition_metis(ibool_skel_view,is_pml.data(),
                        elem_phy_type.data(),
                        nprocs,discon_elems,
                        eparts.data(),contact_points_2d);

        // get inner elements flag
        std::fill(is_inner_elemnts.begin(), is_inner_elemnts.end(), true);
        for(size_t im = 0; im < contact_points.extent(0); im++){
            is_inner_elemnts[contact_points(im,2)] = false;
        }
    }
    mpi::barrier_all();

    // bcast to other procs if required
    int ncount = static_cast<int>(contact_points_2d.size() / 8);
    mpi::bcast_from_root(mpi::GLOB_COMM,ncount);
    if(myrank !=0){
        contact_points_2d.resize(ncount * 8);
    }
    mpi::bcast(eparts.data(),eparts.size(),0); 
    mpi::bcast(contact_points_2d.data(),static_cast<int>(contact_points_2d.size()),0);
    mpi::bcast(is_inner_elemnts.data(),static_cast<int>(is_inner_elemnts.size()),0);

    mpi::barrier_all();
}
/**
 * @brief Create mesh coloring for time stepping
 * 
 * @param ibool skeleton connectivity matrix, shape(nelems,8), start from 1
 * @param colors output color for each element, shape(nelems)
 * @return int # of colors used
 */
int create_mesh_coloring(View<const int, 2> ibool, int *colors);

/**
 * @brief Get the node map for a specific material
 * @param node_map global node map, shape(nelmnts,NGLLEM)
 * @param mat_elemnts element list for this material
 * @param node_map_mat global node map for this material, shape(nelmnts_mat,NGLLEM)
 */
// static void 
// get_node_map_material(
//     const imat2 &node_map,
//     const int *mat_elemnts,
//     imat2 &node_map_mat
// )
// {
//     using constants::NGLLEM;
//     int nelmnts = node_map.rows();
//     int nelmnts_mat = node_map_mat.rows();

//     // temp variables
//     int ndof = node_map.maxCoeff() + 1;
//     ivec mask_node(ndof); mask_node.setConstant(-1);

//     // fill in
//     int idx = 0;
//     for(int ielem_mat = 0; ielem_mat < nelmnts_mat; ++ ielem_mat){
//         int ielem = mat_elemnts[ielem_mat];
//         for(int ipt = 0; ipt < NGLLEM; ipt++){
//             if(mask_node[node_map(ielem,ipt)] == -1){
//                 mask_node[node_map(ielem,ipt)] = idx;
//                 node_map_mat(ielem_mat,ipt) = idx;
//                 idx += 1;
//             }
//             else{
//                 node_map_mat(ielem_mat,ipt) = mask_node[node_map(ielem,ipt)];
//             }
//         }
//     }
// }

/**
 * @brief Sort global element index based on material type and element type
 * 
 * @param is_abs absorption flag for each element
 * @param ENABLE_PML whether PML is enabled
 * @param is_inner inner element flag for each element
 * @param mat_type material type for each element
 * @param nmaterials # of material types
 * @param ielem_index_global global element index to be sorted
 * @return std::vector<std::array<int,5>> layout info for each material, = (start_index, cnt_reg_mpi, cnt_reg_inner, cnt_pml_mpi, cnt_pml_inner)
 */
static std::vector<PhysicsBatch>
sort_global_index(
    const uint8_t *is_abs,
    bool ENABLE_PML,
    const uint8_t *is_inner,
    const int *mat_type,
    int nmaterials,
    std::vector<int> &ielem_index_global
)
{   
    // layout info
    std::vector<PhysicsBatch>  layouts(nmaterials);
    for(auto &lt : layouts){
        lt = {0,0,0,0,0};
    } 

    // get type score
    auto get_type_score = [&](int ielem){
        int score = 0;
        bool pml = is_abs[ielem] && ENABLE_PML;
        bool mpi = !is_inner[ielem];
        if(!pml && mpi) {
            score = 0; // reg mpi 
        }
        else if(pml && mpi) {
            score = 1; // pml mpi
        }
        else if(!pml && !mpi) {
            score = 2; // reg inner
        }

        else {
            score = 3; // pml inner
        }

        return score;
    };

    // perform sort 
    int nelmnts = ielem_index_global.size();
    std::stable_sort(ielem_index_global.data(),ielem_index_global.data()+nelmnts,
    [&](int ielem1, int ielem2){
        int type1 = mat_type[ielem1];
        int type2 = mat_type[ielem2];
        if(type1 != type2){
            return type1 < type2;
        }
        else{
            return get_type_score(ielem1) < get_type_score(ielem2);
        }
    });

    // now calculate the start index cumulatively
    layouts.resize(nmaterials);
    for(int i = 0; i < nelmnts; i ++) {
        int iel_g = ielem_index_global[i];
        int id = mat_type[iel_g];
        PhysicsBatch &lt = layouts[id];

        // increatement
        int score = get_type_score(iel_g);
        switch (score)
        {
        case 0:
            lt.cnt_reg_mpi += 1;
            break;
        case 1:
            lt.cnt_pml_mpi += 1;
            break;
        case 2:
            lt.cnt_reg_inner += 1;
            break;
        case 3:
            lt.cnt_pml_inner += 1;
            break;
        default:
            break;
        }
    }

    // compute start index;
    int total = 0;
    for(int i = 0; i < nmaterials; i ++){
        auto &lt = layouts[i];
        lt.start_index = total;
        total += lt.cnt_reg_mpi + lt.cnt_reg_inner + lt.cnt_pml_mpi + lt.cnt_pml_inner;
    }
    
    return layouts;
}

/**
 * @brief Get the mesh structrue, including coordinates, jacobian and connectivity
 * 
 * @param mesh Mesh class
 */
void MeshParams::
get_mesh_structrue(Mesh &mesh)
{
    using namespace constants;
    int myrank = mpi::rank();
    if(myrank == 0){
        fmt::print("\ncomputing jacobians ...\n");
    }

    // get how many local elements
    for(int ielem = 0; ielem < nelmnts; ielem ++){
        if(eparts[ielem] == myrank) {
            ielem_index_global.push_back(ielem);
        }
    }
    int nelmnts_loc = ielem_index_global.size();

    // sort elements for better memory access
    auto layout = sort_global_index(
        is_abs.data(),
        ABS_TYPE == 2,
        is_inner_elemnts.data(),
        elem_phy_type.data(),
        (int) PhysicsType::SIZE,
        ielem_index_global
    );

    // resize mesh 
    mesh.initialize(nelmnts_loc,layout);

    // set flags
    int nelmnts_abs_loc = 0;
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        int ielemg = ielem_index_global[ielem];
        mesh.is_abs[ielem] = is_abs[ielemg];
        mesh.elem_phy_type[ielem] = elem_phy_type[ielemg];
        mesh.elem_mat_id[ielem] = elem_mat_id[ielemg];
        if(mesh.is_abs[ielem]) nelmnts_abs_loc += 1;
    }

    // set material id list
    int idx = 0;
    int nmat_ids = domain_phy_type.size();
    mesh.mat_id_list.resize(nmat_ids);
    for(auto &item: domain_phy_type){
        int mat_id = item.first;
        mesh.mat_id_list[idx] = mat_id;
        idx += 1;
    }
    
    // sort material id list
    std::sort(mesh.mat_id_list.begin(),mesh.mat_id_list.end());

    // set scale length
    mesh.SCALE_LENGTH = SCALE_LENGTH;

    // allocate pml arrays
    mesh.initialize_abs(nelmnts_abs_loc,ABS_TYPE == 2,ABS_TYPE == 1);

    // set flags
    Mesh::detect_elements(mesh.nelmnts,mesh.abs_map,mesh.g2abs_map,mesh.is_abs.data());

    // copy coordinates of anchor points to mesh's skeleton
    auto skelcoord = View(mesh.skelcoord.data(), mesh.nelmnts, NCTRLEM, NDIM);
    auto xmesh = View(xmesh0.data(), nelmnts, NCTRLEM);
    auto ymesh = View(ymesh0.data(), nelmnts, NCTRLEM);
    auto zmesh = View(zmesh0.data(), nelmnts, NCTRLEM);
    using libgll::h_knots;
    for(int ielem = 0; ielem < mesh.nelmnts; ielem++){
        int ielemg = ielem_index_global[ielem];
        for(int ipt = 0; ipt < NCTRLEM; ipt++){
            skelcoord(ielem,ipt,0) = xmesh(ielemg,ipt);
            skelcoord(ielem,ipt,1) = ymesh(ielemg,ipt);
            skelcoord(ielem,ipt,2) = zmesh(ielemg,ipt);
        }
    }

    // compute jacobian/coordinates
    std::vector<double> xnodes(mesh.nelmnts * NGLLEM);
    std::vector<double> ynodes(mesh.nelmnts * NGLLEM);
    std::vector<double> znodes(mesh.nelmnts * NGLLEM);
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
    for(int iz = 0; iz < NGLLZ; iz ++) {
    for(int iy = 0; iy < NGLLY; iy ++) {
    for(int ix = 0; ix < NGLLX; ix++) {
        int igll3 = iz * NGLLX * NGLLY + iy * NGLLX + ix;
        std::array<double,NDIM> locs;
        std::array<double,NDIM*NDIM> deriv;
        std::array<double,NDIM> gll_locs{h_knots[ix],h_knots[iy],h_knots[iz]};
        double jacol;
        mesh.compute_jacobian(
            ielem,gll_locs.data(),
            locs.data(),deriv.data(),
            jacol
        );

        // set values
        size_t idx = ielem * NGLLEM + igll3;
        mesh.jacodet[idx] = jacol;
        for(int i = 0; i < NDIM; i++){
            for(int j = 0; j < NDIM; j++){
                size_t idx2 = ielem * NDIM * NDIM * NGLLEM + i * NDIM * NGLLEM + j * NGLLEM + igll3;
                mesh.jacomat[idx2] = deriv[i*NDIM+j];
            }
        }

        // get coordinates
        xnodes[idx] = locs[0];
        ynodes[idx] = locs[1];
        znodes[idx] = locs[2];
    }}}}

    // get local numbering
    int nptstot = get_unique(xnodes.data(),ynodes.data(),znodes.data(),
                            mesh.conn.data(),mesh.nelmnts * NGLLEM);
    get_indirect_connectivity(mesh.conn.data(),mesh.nelmnts,NGLLEM);
    mesh.ndof = nptstot;
    mesh.globcoord.resize(nptstot * NDIM);

    // copy coordinates to mesh.globcoord
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
    for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
        size_t idx = ielem * NGLLEM + igll3;
        int inode = mesh.conn[idx];
        mesh.globcoord[inode * NDIM + 0] = xnodes[idx];
        mesh.globcoord[inode * NDIM + 1] = ynodes[idx];
        mesh.globcoord[inode * NDIM + 2] = znodes[idx];
    }}

    // get coloring
    if(myrank == 0){
        fmt::print("\ncreate mesh coloring ...\n");
    }
    mesh.maxcolors = create_mesh_coloring(
        View<const int, 2>(mesh.conn.data(), mesh.nelmnts, NGLLEM),
        mesh.colors.data());
    
    // syncrhonize 
    mpi::barrier_all();
}

} // namespace WaveSem3D