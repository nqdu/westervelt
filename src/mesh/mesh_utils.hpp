#ifndef _WAVESEM_GEN_MESH_UTILS_H_
#define _WAVESEM_GEN_MESH_UTILS_H_

#include <algorithm>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace WaveSem3D {
/**
 * @brief Get the unique points of a mesh (element by element) by returning its index
 *
 * @param[in] x,y,z flattened mesh coordinates
 * @param[out] index indexes for unique points
 * @param[in] n size(x)
 * @param[in] tol_in merge tolerance, or <= 0 to derive one from the bounding box
 *                   of this call's own points (see below)
 * @return  # of unique points
 *
 * @note Pass `tol_in` explicitly whenever the caller is given a *subset* of a
 *       mesh, e.g. one MPI rank's elements. The derived tolerance scales with
 *       the bounding box of whatever array it is handed, so a per-rank call
 *       gives every rank a different tolerance, and the spread changes with the
 *       partition -- two ranks can then make different merge decisions about the
 *       same neighbourhood. A domain with a large dynamic range makes it worse:
 *       the outermost infinite-element nodes sit ~40x farther out than anything
 *       they could merge with, and they alone set the tolerance that the fine
 *       interior nodes are judged by.
 */
template<typename T=int>
T get_unique(const double* x, const double *y,
           const double *z, T* __restrict index, T n,
           double tol_in = -1.0)
{
    static_assert(std::is_integral_v<T>,"index type is not integer!");
    if(n <= 0) return 0;
    double xmin = x[0],xmax = x[0],ymin = y[0],ymax = y[0];
    double zmin = z[0],zmax = z[0];
    for(T i = 1 ; i < n; i++) {
        xmin = std::min(xmin,x[i]); xmax = std::max(xmax,x[i]);
        ymin = std::min(ymin,y[i]); ymax = std::max(ymax,y[i]);
        zmin = std::min(zmin,z[i]); zmax = std::max(zmax,z[i]);
    }

    // tolerance. Coincident GLL points are computed from the same control
    // points by two elements and agree to round-off (~1e-13 relative); distinct
    // nodes on a cubed-sphere mesh can compress to a few units near seams and
    // cube corners, so a loose relative tolerance (1e-6) wrongly merges them.
    // 1e-9 * extent merges only round-off-level coincidences. A degenerate axis
    // (range 0, e.g. a planar mesh) falls back to 1e-9 * the global extent so
    // the tolerance stays positive and coordinate-scaled rather than 0.
    const double gscale = std::max({xmax - xmin, ymax - ymin, zmax - zmin});
    const double base = (gscale > 0.0) ? gscale : 1.0;
    double xtol, ytol, ztol;
    if(tol_in > 0.0) {
        // caller-supplied, identical on every rank and independent of the
        // partition and of the coordinate dynamic range
        xtol = ytol = ztol = tol_in;
    }
    else {
        xtol = 1.0e-9 * (xmax - xmin); if(!(xtol > 0.0)) xtol = 1.0e-9 * base;
        ytol = 1.0e-9 * (ymax - ymin); if(!(ytol > 0.0)) ytol = 1.0e-9 * base;
        ztol = 1.0e-9 * (zmax - zmin); if(!(ztol > 0.0)) ztol = 1.0e-9 * base;
    }

    // Merge coincident points with a spatial hash rather than a sorted scan.
    // Two points are the same iff |dx|<=xtol && |dy|<=ytol && |dz|<=ztol.
    // A sort-based merge is not robust here: coincident points are not always
    // bit-identical (a shared face computed from two differently oriented
    // elements differs in the last bits), and any point sharing an x within
    // tolerance but far in y/z can be sorted between them, so a linear scan
    // over the sorted array can miss the duplicates and leave a crack.
    // Hashing into cells of the tolerance size and checking the 27 neighbours
    // finds every coincident pair regardless of ordering.
    //
    // The cell index is taken relative to the axis minimum, so it is bounded by
    // extent/tol (~1e9) and cannot overflow long long for a large coordinate
    // offset or a near-degenerate axis (using the absolute coordinate would).
    auto cell = [](double d, double t) { return static_cast<long long>(std::floor(d / t)); };
    typedef std::tuple<long long,long long,long long> CellKey;
    struct CellHash {
        std::size_t operator()(const CellKey &k) const {
            std::size_t h = std::hash<long long>()(std::get<0>(k));
            h = h * 1000003ULL ^ std::hash<long long>()(std::get<1>(k));
            h = h * 1000003ULL ^ std::hash<long long>()(std::get<2>(k));
            return h;
        }
    };
    std::unordered_map<CellKey, std::vector<T>, CellHash> grid;
    grid.reserve(static_cast<size_t>(n));

    T nc = 0;
    for(T i = 0; i < n; i++) {
        const long long cx = cell(x[i] - xmin, xtol);
        const long long cy = cell(y[i] - ymin, ytol);
        const long long cz = cell(z[i] - zmin, ztol);
        bool merged = false;
        for(long long dx = -1; dx <= 1 && !merged; dx++) {
        for(long long dy = -1; dy <= 1 && !merged; dy++) {
        for(long long dz = -1; dz <= 1 && !merged; dz++) {
            auto it = grid.find(CellKey(cx + dx, cy + dy, cz + dz));
            if(it == grid.end()) continue;
            for(T j : it->second) {
                if(std::abs(x[i] - x[j]) <= xtol &&
                   std::abs(y[i] - y[j]) <= ytol &&
                   std::abs(z[i] - z[j]) <= ztol) {
                    index[i] = index[j];
                    merged = true;
                    break;
                }
            }
        }}}
        if(!merged) {
            index[i] = nc;
            grid[CellKey(cx, cy, cz)].push_back(i);
            nc += 1;
        }
    }

    return nc;
}

/**
 * @brief Get the optimal global numbering to reduce cache miss
 * 
 * @param ibool connectivity matrix, shape(nelmnts,npts)
 */
template<typename T=int>
void
get_indirect_connectivity(T* __restrict ibool_in,T rows,T cols)
{
    static_assert(std::is_integral<T>::value,"ibool type is not integer!");
    const T nelmnts = rows;
    const T npts = cols;
    const T total = nelmnts * npts;
    T nglob = 0;
    for(T idx = 0; idx < total; ++idx) {
        nglob = std::max<T>(nglob, ibool_in[idx]);
    }
    std::vector<T> mask_ibool(static_cast<size_t>(nglob + 1), static_cast<T>(-1));
    std::vector<T> ibool_copy(ibool_in, ibool_in + total);

    // access each node to reduce cache miss
    T inum = 0;
    for(T ielem = 0; ielem < nelmnts; ielem ++){
    for(T ipt = 0; ipt < npts; ipt ++){
        const T idx = ielem * npts + ipt;
        const T old_id = ibool_copy[idx];
        if (mask_ibool[old_id] == -1){
            ibool_in[idx] = inum;
            mask_ibool[old_id] = inum;
            inum += 1;
        }
        else{
            ibool_in[idx] = mask_ibool[old_id];
        }
    }}
}

namespace detail {
void find_surface_index_ranges(
    int iside,int* xid,int* yid,int *zid,
    bool skeleton);

int find_surface_iside(int igll3_cent);

// Outer bound of the radial search inside a mapped infinite element, given the
// outermost GRL knot `g_last` (the edge of the element's nodal support). The
// result is strictly below 1, the pole of the infinite radial map, for every
// input. See mesh/locate_in_mesh.cpp.
double infinite_gamma_max(double g_last);

} // namespace detail


} // namespace WaveSem3D

#endif