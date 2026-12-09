#include <metis.h>
#include <vector>

#include <fmt/format.h>

#include "tensor.hpp"
#include "constants.hpp"
#include "mesh/MaterialType.hpp"
#include "share/mpi/mpi.hpp"

#include <tuple>
#include <algorithm>
#include <cmath>

namespace WaveSem3D {

static idx_t max_host_value(View<const int, 2> view) {
    idx_t max_value = 0;
    int nelmnts = view.extent(0);
    int nctrlcube = view.extent(1);
    for(int row = 0; row < nelmnts; ++row) {
        for(int col = 0; col < nctrlcube; ++col) {
            max_value = std::max<idx_t>(max_value, view(row, col));
        }
    }
    return max_value;
}

/**
 * @brief get max contact edges for each partition
 * 
 * @param[in] nelems # of elements
 * @param[in] xadj, adjncy csr structure for the element index of each neighbor
 * @param[in] eptr,eind csr structure for the neighbors for each node
 * @param[in] eparts partition index for each element, shape()
 * @param[in] npart # of partitions
 * @param[out] max_contact_planes for each partition, shape(nparts)
 */
static void 
contact_info(idx_t nelems,const idx_t *xadj,const idx_t *adjncy,
            const idx_t *eptr,const idx_t *eind,
            const idx_t *eparts,idx_t nparts, idx_t *max_contact_planes)
{
    using constants::NCTRL;
    memset(max_contact_planes,0,nparts*sizeof(idx_t));

    // control-point indices of the 8 corners of the hexahedron (only corners are considered as
    // contacts, so this count matches the corner-based fill loop below)
    int corner_ids[8];
    {
        int nc = 0;
        for(int iz : {0, NCTRL - 1})
        for(int iy : {0, NCTRL - 1})
        for(int ix : {0, NCTRL - 1})
            corner_ids[nc++] = iz * NCTRL * NCTRL + iy * NCTRL + ix;
    }

    for(idx_t ielem = 0; ielem < nelems;ielem++){ // loop every element
        idx_t start = xadj[ielem], end = xadj[ielem + 1];
        for(idx_t ineig = start; ineig < end; ineig ++){ // loop neighbour element
            idx_t neigh = adjncy[ineig]; // get neighbor element index
            if(eparts[ielem] == eparts[neigh]) continue; // make sure two elements are in different partition

            idx_t nb_conn = 0;
            for(int ic = 0; ic < 8; ic ++){ // only corner nodes
                idx_t inode = eind[eptr[ielem] + corner_ids[ic]];
                for(idx_t inode_n = eptr[neigh];inode_n < eptr[neigh+1];inode_n++){
                    if(inode == eind[inode_n]){ // these two elements share this corner
                        nb_conn ++;
                        break;
                    }
                }
            }

            if(nb_conn > 0) {
                max_contact_planes[eparts[ielem]] += 1;
            }
        }
    }
}

/**
 * @brief partition hexahedral mesh by using metis
 * 
 * @param ibool skeleton connectivity matrix, shape(nelems,8), start from 1
 * @param is_abs if =1 is PML  else = 0
 * @param imaterial_type material type for each element, shape(nelems)
 * @param discon_elems elements on discontinuities. shape(ne,2), each pair should be in the same rank
 * @param npart # of parts the mesh is divided into
 * @param[out] eparts the partition index for each element, shape(nelems)
 * @param[out] contact_points, shape(num_contacts,8) = (irank,neighbor_rank,ielem,ielem_neighbor,c0,c1,c2,c3).
 *             ielem/ielem_neighbor are global element ids; c0-c3 are the local control-point indices of the
 *             shared *corner* anchor nodes (-1 padded). The number of valid corner slots gives the contact
 *             type: ==1 corner shared, ==2 edge shared, ==4 surface shared.
 */
void 
partition_metis(View<const int, 2> ibool,const uint8_t *is_abs,
                const int *imaterial_type,
                 int npart,View<const int, 2> discon_elems,
                 int* __restrict eparts,std::vector<int> &contact_points0)
{
    // load control points 
    using constants::NCTRL;
    using constants::NCTRLEM, constants::NCTRLSF;

    // get # of elements and # of nodes
    idx_t nelems = static_cast<idx_t>(ibool.extent(0));
    idx_t npointot = max_host_value(ibool) + 1;
    
    // store mesh in the csr data structure
    idx_t *eptr = new idx_t [nelems + 1]();
    idx_t *eind = new idx_t [nelems * NCTRLEM]();
    for(idx_t ielem = 0; ielem < nelems; ielem++){
        idx_t istart = eptr[ielem];
        eptr[ielem + 1] = istart + NCTRLEM;
        for(idx_t ipt = 0; ipt < NCTRLEM; ipt++) {
            eind[istart + ipt] = ibool(ielem,ipt);
        }
    }

    // convert mesh to dual graph
    idx_t *xadj,*adjncy;
    idx_t ncomm = 1; // structural  if not set to 1
    idx_t numflags = 0;
    int status = METIS_MeshToDual(&nelems,&npointot,eptr,eind,&ncomm,
                                   &numflags,&xadj,&adjncy);

    // vertex weights: the cost of one element per time step, acoustic = 10.
    // Measured and validated for the explicit CPU solvers on Trillium (2 x 96-core
    // EPYC 9655), see benchmarks/partition_weights/README.md:
    //   elastic : a solid element costs 1.6-2.2 fluid elements; partitioned runs
    //             are fastest at 12-18
    //   PML     : multiplies the element's weight; the curvilinear PML kernels
    //             (WSEM_USE_CURVSYS) cost about twice the Cartesian ones
    //   discon  : the fluid-solid coupling, ~2% of an ASI step, multiplies both
    //             elements of a fluid-solid pair. Pairs of the same physics
    //             (solid-solid, fluid-fluid) do no extra work in a time step.
    // GRAVITY, POROUS and the default were not measured.
    // Kept x10 as integers, so that fractional products (16 x 1.2) survive.
    constexpr double W_FLUID = 10, W_SOLID = 16, W_POROUS = 30, W_GRAVITY = 5, W_DEFAULT = 10;
#ifdef WSEM_USE_CURVSYS
    constexpr double F_PML = 5.5;
#else
    constexpr double F_PML = 3.0;
#endif
    constexpr double F_DISCON = 1.2;
    std::vector<double> welem(nelems);
    for(idx_t ielem = 0; ielem < nelems; ielem++){
        switch (imaterial_type[ielem])
        {
        case (int) MaterialType::FLUID :
            welem[ielem] = W_FLUID;
            break;
        case (int) MaterialType::SOLID :
            welem[ielem] = W_SOLID;
            break;
        case (int) MaterialType::POROUS :
            welem[ielem] = W_POROUS;
            break;
        case (int) MaterialType::GRAVITY :
            // vacuum exterior: carries only the Poisson operator, no mechanical
            // work, so it is deliberately cheap for the partitioner
            welem[ielem] = W_GRAVITY;
            break;
        default:
            welem[ielem] = W_DEFAULT;
            break;
        }
        if(is_abs[ielem]){
            welem[ielem] *= F_PML;
        }
    }

    // multiphysics boundary: the coupling terms cost extra on both sides
    int ns = static_cast<int>(discon_elems.extent(0));
    for(int i = 0; i < ns; i ++){
        int ielem1 = discon_elems(i,0), ielem2 = discon_elems(i,1);
        if(imaterial_type[ielem1] != imaterial_type[ielem2]) {
            welem[ielem1] *= F_DISCON;
            welem[ielem2] *= F_DISCON;
        }
    }
    idx_t *vwgt = new idx_t [nelems]();
    for(idx_t ielem = 0; ielem < nelems; ielem++){
        vwgt[ielem] = std::max<idx_t>(1, (idx_t) std::lround(10.0 * welem[ielem]));
    }

    // get edge weights
    idx_t total_edges = xadj[nelems];
    idx_t *adjwgt = new idx_t [total_edges]();    
    for(idx_t i = 0; i < total_edges; i ++){
        adjwgt[i] = 1;
    }
    // keep every discon pair on one rank (get_coupling_surfaces requires it,
    // whatever the two physics are)
    for(int i = 0; i < ns; i ++) {
        int ielem1 = discon_elems(i,0), ielem2 = discon_elems(i,1);

        // find the edge index
        for(idx_t j = xadj[ielem1]; j < xadj[ielem1 + 1]; j ++){
            if(adjncy[j] == ielem2){
                adjwgt[j] = 5000;
                break;
            }
        }

        for(idx_t j = xadj[ielem2]; j < xadj[ielem2 + 1]; j ++){
            if(adjncy[j] == ielem1){
                adjwgt[j] = 5000;
                break;
            }
        }
    }

    // set metis partition options
    idx_t metisOptions[METIS_NOPTIONS];
    METIS_SetDefaultOptions(metisOptions);
    metisOptions[METIS_OPTION_NUMBERING] = 0;
    metisOptions[METIS_OPTION_PTYPE]   = METIS_PTYPE_KWAY;   // k-way (see PartGraphKway below)
    metisOptions[METIS_OPTION_OBJTYPE] = METIS_OBJTYPE_CUT;  // minimise edge-cut (communication)
    metisOptions[METIS_OPTION_CTYPE]   = METIS_CTYPE_SHEM;   // sorted heavy-edge matching
    metisOptions[METIS_OPTION_SEED]    = 42;                 // fixed => reproducible partition

    // partition graph. Use the k-way partitioner (matches PTYPE_KWAY above):
    // METIS_PartGraphRecursive ignores PTYPE and is only preferable for nparts <= 8,
    // whereas Kway gives lower edge-cut and scales better for many ranks.
    idx_t ncon = 1,edgecut = 0,npart_temp = npart;
    idx_t *eparts_temp = new idx_t [nelems];
    // load-imbalance tolerance: 1.05 = allow at most 5% weight imbalance between
    // ranks. Tighter than METIS' loose defaults because straggler ranks cost wall
    // time directly here; raise it if edge-cut (communication) grows too much.
    real_t ubvec[1];
    ubvec[0] = 1.05;
    // METIS_PartGraphKway (like PartGraphRecursive) requires nparts >= 2 and errors
    // for a single partition, so short-circuit that case: everything goes to rank 0.
    if(npart >= 2) {
        status = METIS_PartGraphKway(&nelems,&ncon,xadj,adjncy,vwgt,NULL,adjwgt,
                                    &npart_temp,NULL,ubvec,metisOptions,&edgecut,eparts_temp);
        if (status != METIS_OK) {
            fmt::print("\n***METIS returned with an error.\n");
            exit(1);
        }
        else{
            fmt::print("\nMETIS partitioning successed!\n");
        }
    }
    else {
        fmt::print("\nnpart <= 1: assigning all elements to partition 0 (METIS skipped).\n");
    }

    // fill eparts to 0 if not partitioned
    for(idx_t ielem = 0; ielem < nelems; ielem++) {
        if(npart <=1){
            eparts_temp[ielem] = 0;
        }
        eparts[ielem] = eparts_temp[ielem];
    }

    // make sure the boundary elements are in the same partition
    int ncuts_found = 0;
    for(int i = 0; i < ns; i ++){
        int ielem1 = discon_elems(i,0), ielem2 = discon_elems(i,1);
        idx_t rank1 = eparts[ielem1], rank2 = eparts[ielem2];
        if(rank1 != rank2){
            eparts[ielem2] = rank1;
            ncuts_found ++;
        }
    }
    if(ncuts_found > 0){
        fmt::print("\n[ALERT] Manually forced {} elements to align ranks.\n", ncuts_found);
        fmt::print("        Load balance may be degraded.\n");
    }

    // sync eparts_temp with the final (aligned) partition so contact_info below
    // derives contacts from the same partition the fill loop uses
    for(idx_t ielem = 0; ielem < nelems; ielem++) eparts_temp[ielem] = eparts[ielem];

    // check load balance
    double *part_weights = new double [npart]();
    idx_t *part_counts = new idx_t [npart]();
    double total_weight_all = 0;
    for(idx_t ielem = 0; ielem < nelems; ielem++) {
        idx_t p = eparts[ielem]; // The partition METIS assigned
        double w = (double)vwgt[ielem] / 100.;       // The weight of this element
        part_weights[p] += w;
        part_counts[p]++;
        total_weight_all += w;
    }

    // 3. Calculate statistics
    double ideal_weight = total_weight_all / npart;
    double max_imbalance = 0.0;
    fmt::print("\n=== METIS Load Balance Report ===\n");
    fmt::print("Ideal Weight per Rank: {:.2f}\n", ideal_weight);
    fmt::print("{:<6} {:<12} {:<12} {:<10}\n", "Rank", "# Elements", "Total_Weight", "Ratio");
    fmt::print("---------------------------------------------\n");

    for(idx_t i = 0; i < npart; i++) {
        double ratio = part_weights[i] / ideal_weight;
        
        // Track the worst imbalance
        if (ratio > max_imbalance) max_imbalance = ratio;

        fmt::print("{:<6} {:<12} {:<12.4f} {:.4f}\n", 
               i, part_counts[i], part_weights[i], ratio);
    }
    fmt::print("---------------------------------------------\n");
    fmt::print("Max Imbalance Ratio: {:.4f} (Target was usually <= 1.05)\n", max_imbalance);

    // find all contact surfaces
    idx_t *max_planes_rank = new idx_t [npart];
    contact_info(nelems,xadj,adjncy,eptr,eind,eparts_temp,npart,max_planes_rank);
    int num_contacts = 0;
    for (int ipart = 0; ipart < npart;ipart++) num_contacts += max_planes_rank[ipart];
    // contact_points layout (8 columns, hardcoded):
    // (irank, neighbor_rank, ielem, ielem_neighbor, c0,c1,c2,c3), where ielem/ielem_neighbor are
    // global element ids and c0-c3 are the local control-point indices of the shared *corner* anchor
    // nodes (-1 padded). A shared face/edge/corner has at most 4 shared corners.
    constexpr int NCONTACT_COL = 8;
    contact_points0.resize(num_contacts * NCONTACT_COL);
    auto contact_points = View<int, 2>(contact_points0.data(), num_contacts, NCONTACT_COL);
    for(int irow = 0; irow < num_contacts; ++irow) {
        for(int icol = 0; icol < NCONTACT_COL; ++icol) {
            contact_points(irow, icol) = -1;
        }
    }

    // control-point indices of the 8 corners of the hexahedron (same set used in contact_info)
    int corner_ids[8];
    {
        int nc = 0;
        for(int iz : {0, NCTRL - 1})
        for(int iy : {0, NCTRL - 1})
        for(int ix : {0, NCTRL - 1})
            corner_ids[nc++] = iz * NCTRL * NCTRL + iy * NCTRL + ix;
    }

    // get all contact points
    int ncount = 0;
    int local_index_buffer[8];
    for(int ielem = 0; ielem < nelems;ielem++){ // loop every element
        int ipart = eparts[ielem];
        for(idx_t j = xadj[ielem]; j < xadj[ielem + 1]; j ++){ // loop neighbour element
            int ielem_ng = adjncy[j];
            if(ipart == eparts[ielem_ng]) continue; // make sure 2 elements are in the different partition

            // find matching corner nodes and their local control-point indices
            int nb_count = 0;
            for(int ic = 0; ic < 8; ic ++) {
                int k = corner_ids[ic];
                int inode = ibool(ielem,k);

                // check against neighbor element
                for(idx_t inode_n = eptr[ielem_ng];inode_n < eptr[ielem_ng+1];inode_n++){
                    if(inode == eind[inode_n]){ // these two elements share this corner
                        local_index_buffer[nb_count] = k;
                        nb_count ++;
                        break;
                    }
                }
            }

            if(nb_count > 0) { // there is at least a contact point
                // Columns 4..7 hold at most 4 corners. Two conforming hexes share
                // a corner, an edge or a face, i.e. 1, 2 or 4 anchors; anything
                // else means the pair touches on more than one entity, which this
                // record cannot represent. Writing it anyway would run past
                // column 7 into the NEXT contact record and corrupt it silently.
                if(nb_count > 4) {
                    mpi::abort(fmt::format(
                        "partition_metis: elements {} and {} share {} corner "
                        "nodes; a contact record holds at most 4. The mesh is "
                        "non-conforming or wrapped onto itself.\n",
                        ielem, ielem_ng, nb_count));
                }
                if(ncount >= num_contacts) {
                    mpi::abort(fmt::format(
                        "partition_metis: more contacts than the {} estimated "
                        "from max_planes_rank\n", num_contacts));
                }
                contact_points(ncount,0) = ipart;            // this partition
                contact_points(ncount,1) = eparts[ielem_ng]; // neighbor partition
                contact_points(ncount,2) = ielem;            // this (global) element id
                contact_points(ncount,3) = ielem_ng;         // neighbor (global) element id

                for(int i = 0; i < nb_count; i++){
                    contact_points(ncount, 4 + i) = local_index_buffer[i]; // shared corner control-point index
                }
                ncount ++ ;
            }
        }
    }

    //free 
    delete[] eptr; delete[] eind;
    delete[] vwgt; delete[] eparts_temp;
    delete[] max_planes_rank;
    delete[] adjwgt;
    delete[] part_weights;
    delete[] part_counts;
    METIS_Free(xadj); METIS_Free(adjncy);
}

void create_mesh_csr(View<const int, 2> ibool, 
                     std::vector<int> &xadj_ptr, 
                     std::vector<int> &adj_indices,
                     int minsharedPoints)
{
    // load control points 
    using constants::NCTRL;
    const idx_t nctrlcube = NCTRL * NCTRL * NCTRL;
    // const idx_t nctrlsq = NCTRL * NCTRL;

    // get # of elements and # of nodes
    idx_t nelems = static_cast<idx_t>(ibool.extent(0));
    idx_t npointot = max_host_value(ibool) + 1;
    
    // store mesh in the csr data structure
    idx_t *eptr = new idx_t [nelems + 1]();
    idx_t *eind = new idx_t [nelems * nctrlcube]();
    for(idx_t ielem = 0; ielem < nelems; ielem++){
        idx_t istart = eptr[ielem];
        eptr[ielem + 1] = istart + nctrlcube;
        for(idx_t ipt = 0; ipt < nctrlcube; ipt++) {
            eind[istart + ipt] = ibool(ielem,ipt);
        }
    }

    // convert mesh to dual graph
    idx_t *xadj,*adjncy;
    idx_t ncomm = minsharedPoints; // two neighbor elements must share a surface
    idx_t numflags = 0;
    int status = METIS_MeshToDual(&nelems,&npointot,eptr,eind,&ncomm,
                                   &numflags,&xadj,&adjncy);
    if (status != METIS_OK) {
        fmt::print("\n***METIS returned with an error.\n");
        exit(1);
    }

    // copy to vector
    xadj_ptr.resize(nelems + 1);
    adj_indices.resize(xadj[nelems]);
    for(int i = 0; i < nelems + 1; i ++) xadj_ptr[i] = xadj[i];
    for(int i = 0; i < xadj[nelems]; i ++) adj_indices[i] = adjncy[i];

    // free space
    delete[] eptr; delete[] eind;
    METIS_Free(xadj); METIS_Free(adjncy);
}

} // namespace WaveSem3D
