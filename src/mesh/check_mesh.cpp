#include "mesh/Mesh.hpp"

#include "constants.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/base.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace WaveSem3D {

/**
 * @brief Get the aspect ratio for one element
 * 
 * @param skel_elem skeleton matrix for one element, shape(8,3)
 * @return double 
 */
static double 
get_aspect_ratio(const double *skel_elem,double &max_len,double &min_len)
{
    double length[12];
    
    auto dist_sq = [](const double *p1, const double *p2) {
        double dx = p1[0] - p2[0];
        double dy = p1[1] - p2[1];
        double dz = p1[2] - p2[2];
        return std::sqrt(dx*dx + dy*dy + dz*dz);
    };
    
    length[0] = dist_sq(&skel_elem[0*3], &skel_elem[1*3]);
    length[1] = dist_sq(&skel_elem[0*3], &skel_elem[2*3]);
    length[2] = dist_sq(&skel_elem[0*3], &skel_elem[4*3]);
    length[3] = dist_sq(&skel_elem[1*3], &skel_elem[3*3]);
    length[4] = dist_sq(&skel_elem[1*3], &skel_elem[5*3]);
    length[5] = dist_sq(&skel_elem[3*3], &skel_elem[7*3]);
    length[6] = dist_sq(&skel_elem[3*3], &skel_elem[2*3]);
    length[7] = dist_sq(&skel_elem[4*3], &skel_elem[5*3]);
    length[8] = dist_sq(&skel_elem[5*3], &skel_elem[7*3]);
    length[9] = dist_sq(&skel_elem[7*3], &skel_elem[6*3]);
    length[10] = dist_sq(&skel_elem[4*3], &skel_elem[6*3]);
    length[11] = dist_sq(&skel_elem[2*3], &skel_elem[6*3]);

    // get min and max length
    max_len = *std::max_element(length, length + 12);
    min_len = *std::min_element(length, length + 12);

    return max_len / min_len;
}

/**
 * @brief compute dihedral angle between two planes
 * 
 * @param n1 normal vector for plane 1
 * @param n2 normal vector for plane 2
 * @return theta dihedral angle
 */
static double
compute_dihedral_angle(const double n1[constants::NDIM],const double n2[constants::NDIM])
{
    double d1 = std::sqrt(n1[0]*n1[0] + n1[1]*n1[1] + n1[2]*n1[2]);
    double d2 = std::sqrt(n2[0]*n2[0] + n2[1]*n2[1] + n2[2]*n2[2]);
    double dot = n1[0]*n2[0] + n1[1]*n2[1] + n1[2]*n2[2];
    double theta = std::acos(dot / (d1 * d2)) * 180. / M_PI;
    if(theta < 0) theta = 180. + theta;
    //std::cout << n1.transpose() << " " << n2.transpose() << "\n";

    return theta;
}

static void
cross3(const double *a,const double *b,double* __restrict out)
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

/**
 * @brief Get the sknewness for one element
 * 
 * @param skel_elem skeleton matrix for one element, shape(8,3)
 * @return double 
 */
static double 
get_sknewness(const double *skel_elem)
{
    std::array<double,8> theta{};
    double normal[6][3]{};

    auto node = [skel_elem](int inode, int idim) {
        return skel_elem[inode * 3 + idim];
    };

    // auxiliary vector
    double n1[3], n2[3];
    n1[0] = node(1,0) - node(0,0); n1[1] = node(1,1) - node(0,1); n1[2] = node(1,2) - node(0,2);
    n2[0] = node(2,0) - node(0,0); n2[1] = node(2,1) - node(0,1); n2[2] = node(2,2) - node(0,2);
    cross3(n1,n2,normal[0]);
    n1[0] = node(1,0) - node(5,0); n1[1] = node(1,1) - node(5,1); n1[2] = node(1,2) - node(5,2);
    n2[0] = node(3,0) - node(1,0); n2[1] = node(3,1) - node(1,1); n2[2] = node(3,2) - node(1,2);
    cross3(n1,n2,normal[1]);
    n1[0] = node(4,0) - node(0,0); n1[1] = node(4,1) - node(0,1); n1[2] = node(4,2) - node(0,2);
    n2[0] = node(2,0) - node(0,0); n2[1] = node(2,1) - node(0,1); n2[2] = node(2,2) - node(0,2);
    cross3(n1,n2,normal[2]);
    n1[0] = node(1,0) - node(0,0); n1[1] = node(1,1) - node(0,1); n1[2] = node(1,2) - node(0,2);
    n2[0] = node(0,0) - node(4,0); n2[1] = node(0,1) - node(4,1); n2[2] = node(0,2) - node(4,2);
    cross3(n1,n2,normal[3]); 
    n1[0] = node(3,0) - node(2,0); n1[1] = node(3,1) - node(2,1); n1[2] = node(3,2) - node(2,2);
    n2[0] = node(6,0) - node(2,0); n2[1] = node(6,1) - node(2,1); n2[2] = node(6,2) - node(2,2);
    cross3(n1,n2,normal[4]);
    n1[0] = node(5,0) - node(4,0); n1[1] = node(5,1) - node(4,1); n1[2] = node(5,2) - node(4,2);
    n2[0] = node(4,0) - node(6,0); n2[1] = node(4,1) - node(6,1); n2[2] = node(4,2) - node(6,2);
    cross3(n1,n2,normal[5]);
    // normal(0,all) = (skel(1,all) - skel(0,all)).cross(skel(2,all) - skel(0,all));
    // normal(1,all) = (skel(1,all) - skel(5,all)).cross(skel(3,all) - skel(1,all));
    // normal(2,all) = (skel(4,all) - skel(0,all)).cross(skel(2,all) - skel(0,all));
    // normal(3,all) = (skel(1,all) - skel(0,all)).cross(skel(0,all) - skel(4,all));
    // normal(4,all) = (skel(3,all) - skel(2,all)).cross(skel(6,all) - skel(2,all));
    // normal(5,all) = (skel(5,all) - skel(4,all)).cross(skel(4,all) - skel(6,all));
    for(int i = 0; i < 4; i++){
        n2[0] = normal[i+1][0]; n2[1] = normal[i+1][1]; n2[2] = normal[i+1][2];
        n1[0] = normal[0][0]; n1[1] = normal[0][1]; n1[2] = normal[0][2];
        theta[i] = compute_dihedral_angle(n1,n2);
        n1[0] = normal[5][0]; n1[1] = normal[5][1]; n1[2] = normal[5][2];
        theta[i+4] = compute_dihedral_angle(n1,n2);
    }

    double theta_max = *std::max_element(theta.begin(), theta.end());
    double theta_min = *std::min_element(theta.begin(), theta.end());
    double sknew = std::max((theta_max - 90.) / 90.,(90. - theta_min) / 90.);

    return sknew;
}

/**
 * @brief check mesh quality, including aspect ratio and sknewness
 * 
 */
void Mesh:: 
check_quality(bool include_inf_elem) const 
{
    using namespace constants;
    int myrank = mpi::rank();
    std::vector<double> aspect(nelmnts),skew(nelmnts);

    auto skip_inf = [&](int ielem) {
        return !include_inf_elem &&
               ielem < static_cast<int>(is_inf_elem.size()) && is_inf_elem[ielem] != 0;
    };

    // now loop to find the aspect ratio. get_aspect_ratio() only returns the
    // last element's min/max edge, so reduce over this rank's elements as we go
    // and then MPI-reduce across ranks (otherwise the printed side lengths
    // depend on which element each rank happens to process last, i.e. on the
    // partitioning).
    double cords[8][NDIM];
    double max_len,min_len;
    double max_len_loc = 0.0;
    double min_len_loc = std::numeric_limits<double>::max();
    for(int ielem = 0; ielem < nelmnts; ielem ++){
        if(skip_inf(ielem)) continue;
        // copy skeleton coordinates for this element
        if(NCTRLEM == 8) {
            std::memcpy(&cords[0][0], &skelcoord(ielem,0,0), sizeof(double) * 8 * NDIM);
        }
        else{
            // now we're using 27 control points, we need to get the 8 corner points
            for(int iz = 0; iz < NCTRL; iz+= NCTRL-1){
            for(int iy = 0; iy < NCTRL; iy+= NCTRL-1){
            for(int ix = 0; ix < NCTRL; ix+= NCTRL-1){
                int ictr = iz * NCTRLSF + iy * NCTRL + ix;
                int icor = (iz/(NCTRL-1)) * 4 + (iy/(NCTRL-1)) * 2 + (ix/(NCTRL-1));
                for(int idim = 0; idim < NDIM; idim++){
                    cords[icor][idim] = skelcoord(ielem,ictr,idim);
                }
            }}}
        }


        aspect[ielem] = get_aspect_ratio(&cords[0][0],max_len,min_len);
        skew[ielem] = get_sknewness(&cords[0][0]);

        max_len_loc = std::max(max_len_loc,max_len);
        min_len_loc = std::min(min_len_loc,min_len);
    }

    // get max aspec ratio
    double max_asp = *std::max_element(aspect.begin(), aspect.end());
    double max_asp_all,max_len_all,min_len_all;
    mpi::allreduce(&max_asp,&max_asp_all,1,MPI_MAX);
    mpi::allreduce(&max_len_loc,&max_len_all,1,MPI_MAX);
    mpi::allreduce(&min_len_loc,&min_len_all,1,MPI_MIN);
    max_asp = max_asp_all; max_len = max_len_all;
    min_len = min_len_all;

    // compute histogram of skewness
    std::array<double,20> hist{};
    int ne = 0;
    for(int ispec = 0;ispec < nelmnts; ispec ++){
        if(skip_inf(ispec)) continue;
        ne += 1;
        for(int i = 0; i < 20;i++){
            double lower = (double)i * (double)0.05;
            double upper = lower + 0.05;
            if(skew[ispec] < upper && skew[ispec] >=lower){
                hist[i] += 1.0;
                break;
            }
        }
    }
    std::array<double,20> hist_glob;
    int ne_glob;
    mpi::sum_all(hist.data(),hist_glob.data(),20);
    hist = hist_glob;
    mpi::sum_all(&ne,&ne_glob,1);
    ne = ne_glob;

    // apply scale length
    max_len *= SCALE_LENGTH;
    min_len *= SCALE_LENGTH;

    if(myrank == 0){
        fmt::print("\nMesh Quality:\n");
        fmt::print("Min/Max side Length: {:g} {:g}\n", min_len, max_len);
        fmt::print("maximum aspect ratio : {:g}\n", max_asp);
        fmt::print("\nskewness histogram (0 good, 1 bad):\n");
        fmt::print("lower\t upper\t count\t percent\n");
        for(int i = 0;i< 20;i++){
            Real lower = i * 0.05;
            Real upper = lower + 0.05;
            Real percent = 100. * hist[i] / ne;
            hist[i] = (int)hist[i];
            fmt::print("{:.3f}\t {:.3f}\t {:3}\t {:.3f}%\n", lower, upper, (int)hist[i], percent);
        }
    }
}

/**
 * @brief compute length of a 3-D vector
 * 
 * @param x1,x2,x3 components in 3 direction
 * @return double sqrt(x1^2+x2^2+x3^2)
 */
static double 
hypot3(double x1,double x2,double x3)
{
    double out = std::sqrt(x1 * x1 + x2 * x2 + x3 * x3);

    return out;
}

static int 
INDEX2GLL(int k, int j, int i) {
    using namespace constants;
    return k * NGLLX * NGLLY + j * NGLLX + i;
}

/**
 * @brief get min and max distance from each GLL point
 * 
 * @param[out] dmin_glob minimum distance 
 * @param[out] dmax_glob maximum distance
 */
void Mesh::
check_distance(Real &dmin_glob,Real &dmax_glob,bool include_inf_elem) const 
{
    using namespace constants;

    // compute min distance and max velocity
    Real dmin = std::numeric_limits<Real> ::infinity(); 
    Real dmax = -1.0;

    // backup x/y/z
    auto x = [&](int inode) -> Real { return globcoord(inode,0); };
    auto y = [&](int inode) -> Real { return globcoord(inode,1); };
    auto z = [&](int inode) -> Real { return globcoord(inode,2); };

    // loop acoustic and elastic media to find mesh qualities
    for(int ielem = 0; ielem < nelmnts; ielem ++){
    if(!include_inf_elem &&
       ielem < static_cast<int>(is_inf_elem.size()) && is_inf_elem[ielem] != 0) continue;
    for(int iz = 0; iz < NGLL; iz++){
    for(int iy = 0; iy < NGLL; iy++){
    for(int ix = 0; ix < NGLL; ix++){
        int igll3 = INDEX2GLL(iz,iy,ix);
        int inode = conn(ielem,igll3);
        Real x0 = x(inode), y0 = y(inode), z0 = z(inode);
        if(iz > 0){
            int idz = INDEX2GLL(iz-1,iy,ix), inodez = conn(ielem, idz);
            Real dz = hypot3(x0-x(inodez),y0-y(inodez),z0-z(inodez));
            dmin = std::min(dmin,dz);
            dmax = std::max(dmax,dz);
        }

        if(iy > 0){
            int idy = INDEX2GLL(iz,iy-1,ix), inodey = conn(ielem, idy);
            Real dy = hypot3(x0-x(inodey),y0-y(inodey),z0-z(inodey));
            dmin = std::min(dmin,dy);
            dmax = std::max(dmax,dy); 
        }

        if(ix > 0){
            int idx = INDEX2GLL(iz,iy,ix-1), inodex = conn(ielem, idx);
            Real dx = hypot3(x0-x(inodex),y0-y(inodex),z0-z(inodex));
            dmin = std::min(dmin,dx);
            dmax = std::max(dmax,dx);
        }          
    }}}}

    // get glob 
    dmin_glob = dmin; dmax_glob = dmax;
    mpi::min(&dmin,&dmin_glob,1,0);
    mpi::max(&dmax,&dmax_glob,1,0);
    
    mpi::barrier_all();
}

/**
 * @brief get min and max element edge size
 * 
 * @param[out] dmin_glob minimum distance 
 * @param[out] dmax_glob maximum distance
 */
void Mesh::
check_elemsize(Real &dmin_glob,Real &dmax_glob,bool include_inf_elem) const
{
    using namespace constants;
    
    // backup x/y/z
    auto x = [&](int inode) -> Real { return globcoord(inode,0); };
    auto y = [&](int inode) -> Real { return globcoord(inode,1); };
    auto z = [&](int inode) -> Real { return globcoord(inode,2); };

    // compute min distance and max velocity
    Real dmin = std::numeric_limits<Real> ::infinity(); 
    Real dmax = -1.0;

    // loop acoustic and elastic media to find mesh qualities
    for(int ielem = 0; ielem < nelmnts; ielem ++){
    if(!include_inf_elem &&
       ielem < static_cast<int>(is_inf_elem.size()) && is_inf_elem[ielem] != 0) continue;
    for(int iz = 0; iz < NGLLZ; iz += NGLLZ-1){
    for(int iy = 0; iy < NGLLY; iy += NGLLY-1){
    for(int ix = 0; ix < NGLLX; ix += NGLLX-1){
        int igll3 = INDEX2GLL(iz,iy,ix);
        int inode = conn(ielem,igll3);
        Real x0 = x(inode), y0 = y(inode), z0 = z(inode);
        if(iz > 0){
            int idz = INDEX2GLL(0,iy,ix), inodez = conn(ielem, idz);
            Real dz = hypot3(x0-x(inodez),y0-y(inodez),z0-z(inodez));
            dmin = std::min(dmin,dz);
            dmax = std::max(dmax,dz);
        }

        if(iy > 0){
            int idy = INDEX2GLL(iz,0,ix), inodey = conn(ielem, idy);
            Real dy = hypot3(x0-x(inodey),y0-y(inodey),z0-z(inodey));
            dmin = std::min(dmin,dy);
            dmax = std::max(dmax,dy); 
        }

        if(ix > 0){
            int idx = INDEX2GLL(iz,iy,0), inodex = conn(ielem, idx);
            Real dx = hypot3(x0-x(inodex),y0-y(inodex),z0-z(inodex));
            dmin = std::min(dmin,dx);
            dmax = std::max(dmax,dx);
        }          
    }}}}

    // get glob 
    dmin_glob = dmin; dmax_glob = dmax;

    mpi::min(&dmin,&dmin_glob,1,0);
    mpi::max(&dmax,&dmax_glob,1,0); 
       
    mpi::barrier_all();
}

} // namespace WaveSem3D