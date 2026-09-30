#include "generate_mesh/MeshParams.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"


#include <fmt/format.h>
#include <iostream>
#include <algorithm>
#include <array>
#include <utility>

#include <unordered_map>
#include <unordered_set>

namespace WaveSem3D {

#ifdef WSEM_USE_COORD_COMM_SORT
//================================================================================================
// Legacy coordinate-based path. DEAD CODE -- do not reach for it as a cross-check.
//
// It does NOT compile: it reads mesh.h_conn, and Mesh has no such member. Even if that were
// repaired it would be unsafe on the current meshes: its tolerances are 1e-6 of the *skeleton*
// bounding box while the coordinates it compares are globcoord, whose infinite-element nodes now
// reach ~40x the skeleton radius, and it silently leaves index[j] = 0 for any point it fails to
// match. It also compares Real, which is float in the default build.
//
// Kept only for reference. The coordinate-free path below is the one that builds, and it is
// partition-independent by construction (keys come from global skeleton node ids, never geometry).
//================================================================================================

/**
 * @brief return index map
 *
 * @param idx : anchor points index, 0-nctrl**3-1
 * @param nctrl # of control points
 * @return std::tuple<int,int,int>  iz,iy,ix
 */
static std::tuple<int,int,int>
index_map(int idx,const int nctrl)
{
    using namespace constants;
    const int nctrlsq = nctrl * nctrl;
    int iz = idx / nctrlsq;
    int ir = idx % nctrlsq;
    int iy = ir / nctrl, ix = ir % nctrl;

    // map to the minimum and maximum index
    iz = iz == nctrl-1 ? 1 : 0;
    ix = ix == nctrl-1 ? 1 : 0;
    iy = iy == nctrl-1 ? 1 : 0;

    // convert to GLL
    iz *= NGLLZ - 1;
    iy *= NGLLY - 1;
    ix *= NGLLX - 1;

    return std::make_tuple(iz,iy,ix);
}

/**
 * @brief Get the all contact points for one hexahedra element
 *
 * @param ielem element index in local
 * @param nodes anchor points index, shape (nctrl*nctrl)
 * @param ibool connectivity matrix for the local mesh shape(nelmnts,NGLLEM)
 * @return std::vector<int>
 */
static std::vector<int>
get_contact_planes(int ielem,const int* nodes,const HostArray<int, 2> &ibool)
{
    using namespace constants;
    const int nctrlsq = NCTRLSF;
    std::vector<int> points; points.reserve(nctrlsq);

    // find how many contact points in nodes
    int num = 0;
    for(int ipt = 0; ipt < nctrlsq; ipt++){
        if(nodes[ipt] != -1) {
            num ++;
        }
        else{
            break;
        }
    }

    // find the minimum and maximum index
    int iz1 = constants::NGLLZ - 1;
    int iy1 = constants::NGLLY - 1;
    int ix1 = constants::NGLLX - 1;
    int iz2 = 0;
    int iy2 = 0;
    int ix2 = 0;
    for(int i = 0; i < num; i++){
        int iz;
        int iy;
        int ix;
        std::tie(iz,iy,ix) = index_map(nodes[i],NCTRL);
        iz1 = std::min(iz1, iz);
        iy1 = std::min(iy1, iy);
        ix1 = std::min(ix1, ix);
        iz2 = std::max(iz2, iz);
        iy2 = std::max(iy2, iy);
        ix2 = std::max(ix2, ix);
    }

    // add all points on this plane to the points vector
    for(int iz = iz1; iz <= iz2; iz++){
    for(int iy = iy1; iy <= iy2; iy++){
    for(int ix = ix1; ix <= ix2; ix++){
        int igll3 = iz * NGLLX * NGLLY + iy * NGLLX + ix;
        int idx = ibool(ielem,igll3);
        points.push_back(idx);
    }}}

    return points;
}

/**
 * @brief resort and make unique inode_list according to coordinates
 *
 * @param[inout] inode_list local index for comm nodes
 * @param[in] neighbor_ranks ranks for neighbor nodes
 * @param[in] mesh Mesh class
 * @param[in] xmesh,ymesh,zmesh mesh skeleton coordinates
 */
static void
sort_commlist(
    std::vector<std::vector<int>> &inode_list,
    std::vector<int> &neighbor_ranks,
    const Mesh &mesh,
    const HostArray<double, 2> &xmesh,const HostArray<double, 2> &ymesh,const HostArray<double, 2> &zmesh
)
{
    // mpi info
    int irank0 = mpi::rank();

    // compute tolarence
    auto minmax = [](const HostArray<double, 2> &view) {
        double vmin = view(0,0);
        double vmax = view(0,0);
        for(size_t i = 0; i < view.extent(0); ++i) {
            for(size_t j = 0; j < view.extent(1); ++j) {
                vmin = std::min(vmin, view(i,j));
                vmax = std::max(vmax, view(i,j));
            }
        }
        return std::make_pair(vmin, vmax);
    };
    const auto [xmin, xmax] = minmax(xmesh);
    const auto [ymin, ymax] = minmax(ymesh);
    const auto [zmin, zmax] = minmax(zmesh);
    const double xtol = 1.0e-6 * (xmax - xmin);
    const double ytol = 1.0e-6 * (ymax - ymin);
    const double ztol = 1.0e-6 * (zmax - zmin);

    // now loop every neighbor
    using constants::NDIM;
    int num_neighs = neighbor_ranks.size();
    for(int ineigh = 0; ineigh < num_neighs; ineigh ++) {
        auto &pvec = inode_list[ineigh];
        int irank1 = neighbor_ranks[ineigh];
        int npts = pvec.size();

        // get coordinates
        HostArray<Real, 2> cords("generate_mesh/comm_coords", npts, NDIM);
        HostArray<Real, 2> buf("generate_mesh/comm_coords_buf", npts, NDIM);
        for(int ipt = 0; ipt < npts; ipt ++) {
            int inode = pvec[ipt];
            for(int idim = 0; idim < NDIM; ++idim) {
                cords(ipt,idim) = mesh.globcoord(inode,idim);
            }
        }

        // send to neighbor rank
        if(irank0 < irank1) {
            mpi::send(cords.data(),static_cast<int>(cords.size()),irank1,1254);
            //mpi::recv(buf.data(),static_cast<int>(buf.size()),irank1,1254);
            memcpy(buf.data(), cords.data(), sizeof(Real) * npts * NDIM);
        }
        else {
            mpi::recv(buf.data(),static_cast<int>(buf.size()),irank1,1254);
            //mpi::send(cords.data(),static_cast<int>(cords.size()),irank1,1254);
        }

        // now find the loc in buf
        std::vector<int> index(pvec.size());
        for(int i = 0; i < npts; i ++) {
            for(int j = 0; j < npts; j ++) {
                if(std::abs(cords(i,0) - buf(j,0)) < xtol &&
                   std::abs(cords(i,1) - buf(j,1)) < ytol &&
                   std::abs(cords(i,2) - buf(j,2)) < ztol)
                {
                    index[j] = pvec[i];
                    break;
                }
            }
        }

        // copy index to pvec
        pvec = index;

    }
}

#else
//================================================================================================
// Default coordinate-free path.
//
// Every shared GLL point is given a *canonical key* built only from global skeleton node ids
// (ibool_skel, broadcast to all ranks) plus the fixed reference GLL layout. Because the key is
// identical on the two ranks that own the two sides of a contact, sorting each per-neighbor list
// by the key produces matching orderings on both ranks without any coordinate exchange. The local
// assembled point id (which differs per rank) is carried alongside the key.
//================================================================================================

// canonical key of a shared GLL point: the sorted global node ids of the shared entity (corner,
// edge or face), plus the canonical position (a,b) within that entity. Globally unique per physical
// point and identical on every rank.
struct CommKey {
    std::array<long long,4> ent {-1,-1,-1,-1}; // sorted global node ids of the shared entity
    int a = 0, b = 0;                          // canonical position within the entity (u,v)/(t,0)

    bool operator<(const CommKey &o) const {
        if(ent != o.ent) return ent < o.ent;
        if(a != o.a) return a < o.a;
        return b < o.b;
    }
    bool operator==(const CommKey &o) const {
        return ent == o.ent && a == o.a && b == o.b;
    }
};

// cube position (0/1 on each axis) of a corner control-point index
static std::array<int,3> corner_cube_pos(int k)
{
    using namespace constants;
    int iz = k / (NCTRL * NCTRL);
    int ir = k % (NCTRL * NCTRL);
    int iy = ir / NCTRL, ix = ir % NCTRL;
    return { ix == NCTRL - 1 ? 1 : 0,
             iy == NCTRL - 1 ? 1 : 0,
             iz == NCTRL - 1 ? 1 : 0 };
}

// number of GLL points along one axis
static int ngll_axis(int axis)
{
    using namespace constants;
    return axis == 0 ? NGLLX : (axis == 1 ? NGLLY : NGLLZ);
}

// GLL index along one axis: parameter s in [0,NGLL-1] measured from the cube origin position `o`
static int axis_gll(int axis,int o,int s)
{
    int n = ngll_axis(axis);
    return o == 0 ? s : (n - 1 - s);
}

// turn (ix,iy,iz) GLL indices into the flat igll3 index
static int gll3(int ix,int iy,int iz)
{
    using namespace constants;
    return iz * NGLLX * NGLLY + iy * NGLLX + ix;
}

/**
 * @brief enumerate the shared GLL points of one contact in canonical order
 *
 * @param ielem      local element id (in this rank)
 * @param ielemg     global element id of ielem
 * @param corners    shared corner control-point indices (cols 4..7 of contact_points)
 * @param ncorner    number of shared corners: 1 corner / 2 edge / 4 face
 * @param ibool_skel global skeleton connectivity (global node id of each control point)
 * @param h_conn     local GLL connectivity, shape(nelmnts,NGLLEM)
 * @param[out] out   appended (canonical key, local assembled point id) pairs
 */
static void
enumerate_contact(int ielem,int ielemg,const int *corners,int ncorner,
                  View<const int, 2> ibool_skel,
                  View<const int, 2> h_conn,
                  std::vector<std::pair<CommKey,int>> &out)
{
    using namespace constants;

    // global node id and cube position of each shared corner
    long long gid[4];
    std::array<int,3> pos[4];
    for(int i = 0; i < ncorner; i++) {
        gid[i] = ibool_skel(ielemg, corners[i]);
        pos[i] = corner_cube_pos(corners[i]);
    }

    if(ncorner == 1) {
        // single shared corner -> one point
        CommKey key;
        key.ent = {gid[0], -1, -1, -1};
        int ix = pos[0][0] * (NGLLX - 1);
        int iy = pos[0][1] * (NGLLY - 1);
        int iz = pos[0][2] * (NGLLZ - 1);
        out.emplace_back(key, h_conn(ielem, gll3(ix,iy,iz)));
    }
    else if(ncorner == 2) {
        // shared edge: origin = corner with the smaller global id
        int io = (gid[0] <= gid[1]) ? 0 : 1;
        const auto &po = pos[io], &pe = pos[1 - io];
        int axis = (po[0] != pe[0]) ? 0 : ((po[1] != pe[1]) ? 1 : 2); // varying axis
        long long gmin = std::min(gid[0], gid[1]);
        long long gmax = std::max(gid[0], gid[1]);

        for(int t = 0; t < ngll_axis(axis); t++) {
            int idx[3] = { po[0] * (NGLLX - 1), po[1] * (NGLLY - 1), po[2] * (NGLLZ - 1) };
            idx[axis] = axis_gll(axis, po[axis], t);
            CommKey key;
            key.ent = {gmin, gmax, -1, -1};
            key.a = t;
            out.emplace_back(key, h_conn(ielem, gll3(idx[0],idx[1],idx[2])));
        }
    }
    else { // ncorner == 4, shared face
        // Only 1 (corner), 2 (edge) and 4 (face) are possible for conforming
        // hexes. 3 would fall through to here and read gid[3]/pos[3], which were
        // never written -- so reject it rather than key the point off garbage.
        if(ncorner != 4) {
            mpi::abort(fmt::format(
                "enumerate_contact: element {} shares {} corners with its "
                "neighbour; expected 1, 2 or 4\n", ielemg, ncorner));
        }
        // origin = corner with the minimum global id
        int io = 0;
        for(int i = 1; i < 4; i++) if(gid[i] < gid[io]) io = i;
        const auto &po = pos[io];

        // normal axis = the one constant across all four face corners; the other two are in-plane
        int normal = -1;
        for(int ax = 0; ax < 3; ax++) {
            bool allsame = true;
            for(int i = 0; i < 4; i++) if(pos[i][ax] != po[ax]) { allsame = false; break; }
            if(allsame) { normal = ax; break; }
        }
        int ax1 = (normal == 0) ? 1 : 0;
        int ax2 = (normal == 2) ? 1 : 2;

        // the two in-plane neighbors of the origin (flip one in-plane axis, keep the other)
        int n1 = -1, n2 = -1;
        for(int i = 0; i < 4; i++) {
            if(i == io) continue;
            if(pos[i][ax2] == po[ax2] && pos[i][ax1] != po[ax1]) n1 = i;
            if(pos[i][ax1] == po[ax1] && pos[i][ax2] != po[ax2]) n2 = i;
        }

        // u-axis points toward the neighbor with the smaller global id, v-axis is the other
        int u_axis, v_axis;
        if(gid[n1] <= gid[n2]) { u_axis = ax1; v_axis = ax2; }
        else                   { u_axis = ax2; v_axis = ax1; }

        // sorted global node ids identify the face
        std::array<long long,4> ent = {gid[0], gid[1], gid[2], gid[3]};
        std::sort(ent.begin(), ent.end());

        for(int iu = 0; iu < ngll_axis(u_axis); iu++) {
        for(int iv = 0; iv < ngll_axis(v_axis); iv++) {
            int idx[3] = { po[0] * (NGLLX - 1), po[1] * (NGLLY - 1), po[2] * (NGLLZ - 1) };
            idx[u_axis] = axis_gll(u_axis, po[u_axis], iu);
            idx[v_axis] = axis_gll(v_axis, po[v_axis], iv);
            CommKey key;
            key.ent = ent;
            key.a = iu;
            key.b = iv;
            out.emplace_back(key, h_conn(ielem, gll3(idx[0],idx[1],idx[2])));
        }}
    }
}

#endif // WSEM_USE_COORD_COMM_SORT

/**
 * @brief Get the communication boundaries for each proc
 *
 * @param mesh Mesh class
 */
void MeshParams::
get_MPI_boundaries(Mesh &mesh)
{

    using constants::NCTRL;
    int myrank = mpi::rank();
    int ncounts = static_cast<int>(contact_points_2d.size() / 8);
    mpi::barrier_all();
    if(myrank == 0){
        fmt::print("\ngetting communication boundaries ...\n");
    }
    auto contact_points = View<const int, 2>(contact_points_2d.data(), ncounts, 8);

    // loop around each contact points to find which neighbors of this rank
    std::vector<int> neighbor_ranks,npts_neighbor;
    for(int ic = 0; ic < ncounts; ic ++){
        if(contact_points(ic,0) != myrank) continue;
        int irank_neigh = contact_points(ic,1);
        neighbor_ranks.push_back(irank_neigh);
    }
    std::sort(neighbor_ranks.begin(),neighbor_ranks.end());
    auto it = std::unique(neighbor_ranks.begin(),neighbor_ranks.end());
    neighbor_ranks.resize(std::distance(neighbor_ranks.begin(),it));
    int num_neighs = neighbor_ranks.size();
    npts_neighbor.resize(num_neighs);
    mpi::barrier_all();

    // per-neighbor list of local communication points
    std::vector<std::vector<int>> contact_pnts;
    contact_pnts.resize(num_neighs);

#ifdef WSEM_USE_COORD_COMM_SORT
    // loop to find # of all contact points for each neighbor
    for(int ic = 0; ic < ncounts; ic ++){
        if(contact_points(ic,0) != myrank) continue;
        int irank_neigh = contact_points(ic,1);
        int ielemg = contact_points(ic,2);

        // local element id
        int ielem = std::find(ielem_index_global.begin(),ielem_index_global.end(),
                              ielemg) - ielem_index_global.begin();

        // get loc in contac_pnts
        int loc = std::find(neighbor_ranks.begin(),neighbor_ranks.end(),irank_neigh)
                 - neighbor_ranks.begin();

        // now get all contact points for this neighbor
        auto pvec = get_contact_planes(ielem,&contact_points(ic,4),mesh.h_conn);
        contact_pnts[loc].insert(contact_pnts[loc].end(),pvec.begin(),pvec.end());
    }

    // find unique points for each neighbor
    for(int ineigh = 0; ineigh < num_neighs; ineigh ++){
        auto &p = contact_pnts[ineigh];
        std::sort(p.begin(),p.end());
        auto itu = std::unique(p.begin(),p.end());
        p.resize(std::distance(p.begin(),itu));
    }

    // reconcile the ordering between the two ranks using coordinates
    sort_commlist(contact_pnts,neighbor_ranks,mesh,xmesh,ymesh,zmesh);

#else
    // coordinate-free path: gather (canonical key, local point id) pairs for each neighbor
    std::vector<std::vector<std::pair<CommKey,int>>> keyed(num_neighs);
    for(int ic = 0; ic < ncounts; ic ++){
        if(contact_points(ic,0) != myrank) continue;
        int irank_neigh = contact_points(ic,1);
        int ielemg = contact_points(ic,2);

        // local element id (ielem_index_global has been sorted to match mesh element ordering)
        const auto it_e = std::find(ielem_index_global.begin(),ielem_index_global.end(),ielemg);
        if(it_e == ielem_index_global.end()) {
            // contact_points is the GLOBAL list, so a record whose column 0 is
            // this rank must name an element this rank owns. If it does not, the
            // list and the partition disagree; indexing conn() with the
            // past-the-end position would read out of bounds.
            mpi::abort(fmt::format(
                "get_MPI_boundaries: contact record names global element {} as "
                "belonging to rank {}, which does not own it\n", ielemg, myrank));
        }
        const int ielem = static_cast<int>(it_e - ielem_index_global.begin());

        // shared corner control-point indices (cols 4..7, -1 padded)
        int corners[4]; int ncorner = 0;
        for(int i = 0; i < 4; i++){
            int c = contact_points(ic, 4 + i);
            if(c >= 0) corners[ncorner++] = c;
        }

        // location of this neighbor in neighbor_ranks
        int loc = std::find(neighbor_ranks.begin(),neighbor_ranks.end(),irank_neigh)
                 - neighbor_ranks.begin();

        enumerate_contact(
            ielem,ielemg,corners,ncorner,
            ibool_skel,
            mesh.conn,
            keyed[loc]
        );
    }

    // Sort by canonical key (identical key sequence on both sides of every contact), then keep one
    // entry per local point. A physical point reached through several contacts (e.g. as a face point
    // and as an edge point of an adjacent pair) carries different keys but the same local id, so we
    // dedup by local id while walking in key order: both ranks keep the smallest-key occurrence and
    // therefore agree on the surviving order.
    for(int ineigh = 0; ineigh < num_neighs; ineigh ++){
        auto &v = keyed[ineigh];
        std::sort(v.begin(),v.end(),
                  [](const std::pair<CommKey,int> &A,const std::pair<CommKey,int> &B){
                      return A.first < B.first;
                  });
        auto &out = contact_pnts[ineigh];
        out.reserve(v.size());
        std::unordered_set<int> seen;
        for(size_t i = 0; i < v.size(); i++){
            if(seen.insert(v[i].second).second) {
                out.push_back(v[i].second);
            }
        }
    }

#endif // WSEM_USE_COORD_COMM_SORT

    // get max_contact_pnts
    int total_contact_pnts = 0;
    for(int ineigh = 0; ineigh < num_neighs; ineigh ++){
        npts_neighbor[ineigh] = contact_pnts[ineigh].size();
        total_contact_pnts += npts_neighbor[ineigh];
    }
    mesh.num_nbrs = num_neighs;
    mesh.nbr_ranks.resize(num_neighs);
    mesh.nbr_ptr.resize(num_neighs + 1);
    mesh.nbr_indices.resize(total_contact_pnts);
    mesh.nbr_ptr[0] = 0;
    for(int i = 0; i < num_neighs; i ++) {
        mesh.nbr_ranks[i] = neighbor_ranks[i];
        mesh.nbr_ptr[i + 1] = mesh.nbr_ptr[i] + npts_neighbor[i];
    }

    // copy contact points to mesh
    for(int ineigh = 0; ineigh < num_neighs; ineigh ++){
        int offset = mesh.nbr_ptr[ineigh];
        for(int ipt = 0; ipt < npts_neighbor[ineigh]; ++ipt) {
            mesh.nbr_indices[offset + ipt] = contact_pnts[ineigh][ipt];
        }
    }

    // check if arbitary two procs have the same communication points
    int nprocs = mpi::size();
    std::vector<int> npts_per_proc(nprocs, 0);
    std::vector<int> npts_allprocs;
    if(myrank == 0) {
        npts_allprocs.resize(nprocs * nprocs);
    }
    for(int ineigh = 0; ineigh < num_neighs; ineigh ++){
        int npts = npts_neighbor[ineigh];
        int ineigh_rk = neighbor_ranks[ineigh];
        npts_per_proc[ineigh_rk] = npts;
    }
    mpi::gather(npts_per_proc.data(),npts_allprocs.data(),nprocs,0);
    if(myrank == 0){
        for(int irank0 = 0; irank0 < nprocs; irank0 ++){
        for(int irank1 = 0; irank1 < nprocs; irank1 ++){
            if(irank0 == irank1) continue;
            if(npts_allprocs[irank0 * nprocs + irank1] != npts_allprocs[irank1 * nprocs + irank0]){
                std::string info = "please check the partitioning "
                            "and global numbering module\n";
                mpi::abort(info);
            }
        }}
    }

    // syncrhonize
    mpi::barrier_all();
}

} // end namespace WaveSem3D
