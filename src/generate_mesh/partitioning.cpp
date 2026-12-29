#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"

#include "mesh/MaterialType.hpp"

#include "generate_mesh/MeshParams.hpp"

#include <algorithm>
#include "generate_mesh/metis_interface.hpp"
#include "mesh/mesh_utils.hpp"


#include <fmt/format.h>
#include <iostream>

namespace WaveSem3D {

/**
 * @brief find discontinuous elements, if the two elements share a surface, and they have different material id, then they are discontinuous
 * @param ibool_skel mesh connectivity, shape(nelmnts,NCTRLEM)
 * @param elem_mat_id material id for each element, shape(nelmnts)
 * @param nmat_ids # of material ids
 * @param discon_elem arrays to cache  elements on each discon, shape(nmat_ids*(nmat_ids-1)/2), each element is a vector of (ielem1,ielem2)
 */
static void find_discon(
    View<const int,2> ibool_skel,
    const int *elem_mat_id,
    int nmat_ids,
    std::vector<std::vector<std::tuple<int,int>>> &discon_elem
)
{
    using namespace constants;

    // create csr matrix for mesh, contacting points are surfaces
    std::vector<int> xadj, adjncy;
    create_mesh_csr(ibool_skel,xadj,adjncy,NCTRLSF);

    // loop around all elements to find discon elements, and how many types around it
    int nelems = static_cast<int>(ibool_skel.extent(0));
    discon_elem.resize(nmat_ids * (nmat_ids-1) / 2);
    for(int it1 = 0; it1 < nmat_ids; it1 ++ ){
    for(int ielem = 0; ielem < nelems; ielem ++){
        if(it1 != elem_mat_id[ielem]) continue;
        for(int it2 = it1 + 1; it2 < nmat_ids; it2 ++) {
            int idx = ((2 * nmat_ids - it1 - 1) * it1 / 2) + (it2 - it1 - 1);
            int istart =  xadj[ielem];
            int iend = xadj[ielem + 1];
            auto &d = discon_elem[idx];
            for(int ii = istart; ii < iend; ii ++){ // loop neighbour element
                int ielem_n = adjncy[ii];
                if(elem_mat_id[ielem_n] != it2) continue;

                // cache the two element index 
                d.push_back(std::make_tuple(ielem,ielem_n));
            }
        }
    }}

}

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
        int nmat_ids = material_types.size();
        std::vector<std::vector<std::tuple<int,int>>> dis_elm;
        find_discon(ibool_skel,elem_mat_id.data(),nmat_ids,dis_elm);
        int ns = 0;
        for(int it = 0; it < nmat_ids * (nmat_ids-1)/2; it ++){
            ns += dis_elm[it].size();
        }
        discon_elems_store_.resize(ns * 2);
        discon_elems = View(discon_elems_store_.data(), ns, 2);
        ns = 0;
        for(int it = 0; it < nmat_ids * (nmat_ids-1)/2; it ++){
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

        // element weights. The file of an imported mesh is only read here, by the one
        // rank that needs it
        const std::string weight_file = IO::EXTERNAL_MESH_DIR + "external_weights.dat";
        std::vector<int64_t> weights;
        try {
            if(partition_weights.use_external) {
                fmt::print("\npartition weights: from {}, the weights of mesh.yaml are not used\n",
                           weight_file);
                weights = integer_weights(read_external_weights(weight_file,nelmnts));
            }
            else {
                fmt::print("\npartition weights: {}\n",partition_weights.summary());
                if(is_external && IO::sys_inquire(weight_file)) {
                    fmt::print("{} is ignored: partition.use_external_weights is not set\n",weight_file);
                }
                weights = integer_weights(
                    partition_weights.compute(elem_mat_type,is_pml,discon_elems));
            }
        }
        catch(const std::exception &e) {
            mpi::abort(std::string(e.what()) + "\n");
        }

        partition_metis(ibool_skel,weights,
                        nprocs,discon_elems,
                        eparts.data(),contact_points_2d);

        auto contact_points = View<int, 2>(contact_points_2d.data(), contact_points_2d.size()/8, 8);
        
        // get inner elements flag
        std::fill(is_inner_elemnts.begin(), is_inner_elemnts.end(), true);
        for(size_t im = 0; im < (size_t)contact_points.extent(0); im++){
            is_inner_elemnts[contact_points(im,2)] = false;
        }
    }
    mpi::barrier_all();

    // bcast to other procs if required
    int ncount = static_cast<int>(contact_points_2d.size() / 8);
    int ns = (int) discon_elems.extent(0);
    mpi::bcast_from_root(mpi::GLOB_COMM,ncount);
    mpi::bcast_from_root(mpi::GLOB_COMM,ns);
    if(myrank !=0){
        contact_points_2d.resize(ncount * 8);
        discon_elems_store_.resize(ns * 2);
        discon_elems = View(discon_elems_store_.data(), ns, 2);
    }
    mpi::bcast(eparts.data(),eparts.size(),0); 
    mpi::bcast(contact_points_2d.data(),static_cast<int>(contact_points_2d.size()),0);
    mpi::bcast(is_inner_elemnts.data(),static_cast<int>(is_inner_elemnts.size()),0);
    mpi::bcast(discon_elems.data_handle(),static_cast<int>(discon_elems.size()),0);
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
static std::vector<MaterialBatch>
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
    std::vector<MaterialBatch>  layouts(nmaterials);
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
        MaterialBatch &lt = layouts[id];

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
        elem_mat_type.data(),
        (int) MaterialType::SIZE,
        ielem_index_global
    );

    // resize mesh 
    mesh.initialize(nelmnts_loc,layout);

    // set flags
    int nelmnts_abs_loc = 0;
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        int ielemg = ielem_index_global[ielem];
        mesh.is_abs[ielem] = is_abs[ielemg];
        mesh.is_inf_elem[ielem] = is_inf_elem[ielemg];
        mesh.elem_mat_type[ielem] = elem_mat_type[ielemg];
        mesh.elem_mat_id[ielem] = elem_mat_id[ielemg];
        if(mesh.is_abs[ielem]) nelmnts_abs_loc += 1;
    }

    // the buffer-zone radius is a global property of the mesh, not a partition
    mesh.inf_inner_radius = inf_inner_radius;

    // set material id list
    int nmat_ids = material_types.size();
    mesh.mat_id_list.resize(nmat_ids);
    for(int imat = 0; imat < nmat_ids; imat ++) {
        mesh.mat_id_list[imat] = imat;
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
    using libgll::knots;
    for(int ielem = 0; ielem < mesh.nelmnts; ielem++){
        int ielemg = ielem_index_global[ielem];
        for(int ipt = 0; ipt < NCTRLEM; ipt++){
            mesh.skelcoord(ielem,ipt,0) = xmesh(ielemg,ipt);
            mesh.skelcoord(ielem,ipt,1) = ymesh(ielemg,ipt);
            mesh.skelcoord(ielem,ipt,2) = zmesh(ielemg,ipt);
        }
    }

    // compute jacobian/coordinates
    std::vector<double> xnodes(mesh.nelmnts * NGLLEM);
    std::vector<double> ynodes(mesh.nelmnts * NGLLEM);
    std::vector<double> znodes(mesh.nelmnts * NGLLEM);
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
        // the radial knots of an infinite element are the GRL ones: its map has a
        // pole at zeta = 1, which is exactly where the GLL table ends
        const double *kz = mesh.is_inf_elem[ielem] ? libgrl::knots.data()
                                                   : libgll::knots.data();
        for(int iz = 0; iz < NGLLZ; iz ++) {
        for(int iy = 0; iy < NGLLY; iy ++) {
        for(int ix = 0; ix < NGLLX; ix++) {
            int igll3 = iz * NGLLX * NGLLY + iy * NGLLX + ix;
            std::array<double,NDIM> locs;
            std::array<double,NDIM*NDIM> deriv;
            std::array<double,NDIM> gll_locs{knots[ix],knots[iy],kz[iz]};
            double jacol = 0.0;
            mesh.compute_jacobian(
                ielem,gll_locs.data(),
                locs.data(),deriv.data(),
                jacol
            );

            // set values
    
            mesh.jacodet(ielem,igll3) = jacol;
            for(int i = 0; i < NDIM; i++){
                for(int j = 0; j < NDIM; j++){
                    mesh.jacomat(ielem,i,j,igll3) = deriv[i*NDIM+j];
                }
            }

            // get coordinates
            xnodes[ielem * NGLLEM + igll3] = locs[0];
            ynodes[ielem * NGLLEM + igll3] = locs[1];
            znodes[ielem * NGLLEM + igll3] = locs[2];
        }}}
    }

    // Get local numbering. The merge tolerance is derived from the GLOBAL
    // skeleton bounding box, not from this rank's points: it must be identical
    // on every rank and independent of the partition, or two ranks can merge the
    // same neighbourhood differently and leave a crack that no halo check can
    // see. Taking it from the skeleton also keeps the infinite elements out of
    // it -- their outermost GLL nodes reach ~40x the skeleton radius and would
    // otherwise dictate the tolerance for the fine interior nodes.
    const double skel_extent = std::max({XMAX - XMIN, YMAX - YMIN, ZMAX - ZMIN});
    const double merge_tol = 1.0e-9 * ((skel_extent > 0.0) ? skel_extent : 1.0);
    int nptstot = get_unique(xnodes.data(),ynodes.data(),znodes.data(),
                            mesh.conn.data_handle(),mesh.nelmnts * NGLLEM,
                            merge_tol);
    get_indirect_connectivity(mesh.conn.data_handle(),mesh.nelmnts,NGLLEM);
    mesh.ndof = nptstot;
    mesh.globcoord = mesh.add<Real>("globcoord",nptstot,NDIM);

    // copy coordinates to mesh.globcoord
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
    for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
        int inode = mesh.conn(ielem,igll3);
        size_t idx = ielem * NGLLEM + igll3;
        mesh.globcoord(inode,0) = xnodes[idx];
        mesh.globcoord(inode,1) = ynodes[idx];
        mesh.globcoord(inode,2) = znodes[idx];
    }}

    // get coloring
    if(myrank == 0){
        fmt::print("\ncreate mesh coloring ...\n");
    }
    mesh.maxcolors = create_mesh_coloring(
        View<const int, 2>(mesh.conn.data_handle(), mesh.nelmnts, NGLLEM),
        mesh.colors.data());
    
    // syncrhonize 
    mpi::barrier_all();
}

} // namespace WaveSem3D