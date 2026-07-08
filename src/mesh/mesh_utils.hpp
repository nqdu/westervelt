#ifndef _WAVESEM_GEN_MESH_UTILS_H_
#define _WAVESEM_GEN_MESH_UTILS_H_

#include <algorithm>
#include <tuple>
#include <type_traits>
#include <vector>

namespace WaveSem3D {
/**
 * @brief Get the unique points of a mesh (element by element) by returning its index
 * 
 * @param[in] x,y,z flattened mesh coordinates
 * @param[out] index indexes for unique points 
 * @param[in] n size(x)
 * @return  # of unique points
 */
template<typename T=int>
T get_unique(const double* x, const double *y, 
           const double *z, T* __restrict index, T n)
{
    static_assert(std::is_integral_v<T>,"index type is not integer!");
    double xmin = x[0],xmax = x[0],ymin = y[0],ymax = y[0];
    double zmin = z[0],zmax = z[0];
    for(T i = 1 ; i < n; i++) {
        xmin = std::min(xmin,x[i]); xmax = std::max(xmax,x[i]);
        ymin = std::min(ymin,y[i]); ymax = std::max(ymax,y[i]);
        zmin = std::min(zmin,z[i]); zmax = std::max(zmax,z[i]);
    }

    // tolerance
    double xtol = 1.0e-6 * (xmax - xmin);
    double ytol = 1.0e-6 * (ymax - ymin);
    double ztol = 1.0e-6 * (zmax - zmin);

    // define auxiliary array
    typedef std::tuple<double,double,double,T> dpair;
    std::vector<dpair> cords(n);
    for(T i = 0 ; i < n; i++){
        cords[i] = std::make_tuple(x[i],y[i],z[i],i);
    }

    // define lexsort compare function
    using std::get;
    std::sort(cords.begin(), cords.end(),[xtol,ytol,ztol](dpair & r1, dpair& r2){
        if(std::abs(get<0>(r1) -get<0>(r2)) <= xtol){
            if(std::abs(get<1>(r1) - get<1>(r2)) <= ytol){
                return get<2>(r1) < get<2>(r2) - ztol;
            }
            else{
                return get<1>(r1) < get<1>(r2) - ytol;
            }   
        }
        else{
            return get<0>(r1) < get<0>(r2) - xtol;
        }
    });

    T prev = 0,nc = 0;
    index[get<3>(cords[0])] = nc;
    for(T i = 1; i < n; i++){
        if ( (std::abs(get<0>(cords[i]) - get<0>(cords[prev])) > xtol) ||
             (std::abs(get<1>(cords[i]) - get<1>(cords[prev])) > ytol) ||
            (std::abs(get<2>(cords[i]) - get<2>(cords[prev])) > ztol) ) {
            prev = i;
            nc += 1; 
        }
        index[get<3>(cords[i])] = nc;
    }

    return nc + 1;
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

} // namespace detail


} // namespace WaveSem3D

#endif