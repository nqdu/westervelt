#include "mesh/Mesh.hpp"
#include "mesh/mesh_utils.hpp"

#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"

#include <algorithm>
#include <cmath>

namespace WaveSem3D {

namespace detail {
/**
 * @brief outer bound of the radial search in a mapped infinite element
 *
 * `g_last` is the outermost GRL knot, the edge of the element's nodal support.
 * The bound is that knot plus the same 1% overshoot a finite element gets past
 * gamma = 1, capped at half the remaining gap to the pole at gamma = 1 so that
 * the overshoot shrinks as the knots crowd the pole at high polynomial order.
 *
 * The result is finally clamped to the largest double below 1. The whole point
 * of the bound is that 1 - gamma_max is strictly positive, so the infinite map
 * r = 2 R_in / (1 - gamma) can never divide by zero; the clamp makes that hold
 * for every input, including a degenerate g_last >= 1 that no Gauss-Radau rule
 * produces but that an uninitialised knot table could.
 */
double infinite_gamma_max(double g_last)
{
    const double gmax = g_last + std::min(0.01 * g_last, 0.5 * (1.0 - g_last));
    return std::min(gmax, std::nextafter(1.0, 0.0));
}
} // namespace detail


/**
 * @brief Get the local coordinates by using inverse distance weighted interpolation
 * 
 * @param ielem element index 
 * @param[in] xin,yin,zin geometric coordinates in x,y,z
 * @param[inout] dist : the distance between x_found and x_target
 * @return std::tuple<Real,Real,Real> local coordinates
 */
void Mesh:: 
get_local_coordinates(
    int ielem,double xin,double yin, double zin,
    double &xi,double &eta,double &gamma,
    double &dist) const 
{
    // set initial values at center of the mesh 
    xi = 0.0; eta = 0.0; gamma = 0.0;
    // local variables
    using constants::NDIM;
    double jaco_loc;
    double locs[NDIM],deri[NDIM*NDIM];
    std::array<double,NDIM> gll_locs;

    // An infinite element's radial map r(gamma) = 2 R_in / (1 - gamma) has a
    // pole at gamma = 1: landing on it gives -inf + inf = NaN, and stepping
    // past it flips to the far branch (a large negative radius). Its nodal
    // support ends at the last GRL knot, so that knot plays the role 1 plays
    // for a finite element and gets the same 1% overshoot: 0.8858 -> 0.8946 at
    // NPOL = 4. The knot tends to 1 with the polynomial order, so the overshoot
    // is also capped at half the gap to the pole, which never binds at the
    // orders in use and keeps the clamp safe at any order.
    const double gama_max = is_inf_elem[ielem]
                          ? detail::infinite_gamma_max(libgrl::knots[constants::NGLL-1])
                          : 1.01;

    // now we use nonlinear optimization to get best xi and gama
    const int num_iter = 5;
    for(int iter = 0; iter < num_iter; iter ++){
        // compute jacobian for this new point
        gll_locs = {xi,eta,gamma};
        this -> compute_jacobian(ielem,gll_locs.data(),locs,deri,jaco_loc);

        // compute distance to target location
        double dx = xin - locs[0], dy = yin - locs[1];
        double dz = zin - locs[2];

        // increments
        double dxi = deri[0] * dx + deri[1] * dy +  deri[2] * dz;
        double deta = deri[3] * dx + deri[4] * dy +  deri[5] * dz;
        double dgama = deri[6] * dx + deri[7] * dy +  deri[8] * dz;

        // decrease step length if step is large
        if(dxi * dxi + deta * deta + dgama * dgama  >1.) {
            dxi /= 3.0;
            deta /= 3.0;
            dgama /= 3.0;
        }

        // update 
        xi += dxi; eta += deta; gamma += dgama;

        // make sure we still in this element
        if(xi > 1.01 || xi < -1.01) xi = xi / std::abs(xi) * 1.01;
        if(eta > 1.01 || eta < -1.01) eta = eta / std::abs(eta) * 1.01;
        if(gamma > gama_max) gamma = gama_max;
        if(gamma < -1.01) gamma = -1.01;
    }

    // compute distance
    gll_locs = {xi,eta,gamma};
    this -> compute_jacobian(ielem,gll_locs.data(),locs,deri,jaco_loc);
    dist = std::pow(locs[0]-xin,2) + std::pow(locs[1]-yin,2) + std::pow(locs[2]-zin,2);
    dist = std::sqrt(dist);
}

/**
 * @brief locate which element/which rank for several points
 * 
 * @param xin,yin,zin input coordinates, in physical scale
 * @param npts # of points 
 * @return locmat: matrix with shape (npts,6),
 *          [ielem,rank,xi,eta,gama,dist]
 *          If not exists, ielem=-1. if only one proc, myrank = 0
 */
std::vector<double> Mesh::
locate_points(const double *xin, const double *yin,
              const double *zin,int npts) const
{
    double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dists_loc(npts);
    std::vector<double> xi_loc(npts), eta_loc(npts), gama_loc(npts);
    std::vector<int> ielem_loc(npts);
    std::vector<double> locm_store(npts * 6,0.0);
    auto locm = View<double, 2>(locm_store.data(), npts, 6);

    // find min/max coordinates in this slice
    using namespace constants;
    using constants::NDIM;
    double limit[NDIM][2] = {{inf,-inf},{inf,-inf},{inf,-inf}};
    for(int ielem = 0; ielem < nelmnts; ielem ++){
        for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
            int ipt = conn(ielem,igll3);
            for(int idim = 0; idim < NDIM; idim ++){
                double coord = globcoord(ipt,idim);
                if(coord < limit[idim][0]) limit[idim][0] = coord;
                if(coord > limit[idim][1]) limit[idim][1] = coord;
            }
        }
    }

    // loop every points to locate it
    for(int ipt = 0; ipt < npts; ipt ++){
        double x0 = xin[ipt], y0 = yin[ipt],z0 = zin[ipt];

        // scale 
        x0 /= SCALE_LENGTH;
        y0 /= SCALE_LENGTH;
        z0 /= SCALE_LENGTH;

        // check if this points is totally outside this slice on 3 dimensions, 
        // if yes, we directly set it as not found. this can save a lot of time for points outside the model
        if ((x0 < limit[0][0] || x0 > limit[0][1]) && 
            (y0 < limit[1][0] || y0 > limit[1][1]) && 
            (z0 < limit[2][0] || z0 > limit[2][1])) 
        {
            xi_loc[ipt] = -2.;
            eta_loc[ipt] = -2.;
            gama_loc[ipt] = -2.;
            ielem_loc[ipt] = -1;
            dists_loc[ipt] = 1.0e20;
            continue;;
        }

        // find nearest k elements for this point
        std::array<double,3> point{x0,y0,z0};
        std::vector<int> nextidx = kdtree_.knnSearch(point,12);
        double xi,eta,gama;

        // now loop around each element to locate
        double dmin = inf,d;
        for(int ielem : nextidx){            

            // get local coordinates
            this -> get_local_coordinates(
                ielem,x0,y0,z0,
                xi,eta,gama,d
            );
            bool flag = d < dmin && std::abs(xi) <= 1.01 && 
                        std::abs(eta) <= 1.01 && std::abs(gama) <= 1.01;
            if(flag) {
                dmin = d;
                xi_loc[ipt] = xi;
                eta_loc[ipt] = eta;
                gama_loc[ipt] = gama;
                ielem_loc[ipt] = ielem;
            }
        }
        dists_loc[ipt] = dmin;
    }

    // find minloc of dists_loc across all procs, and get the corresponding ielem and local coordinates
    std::vector<int> min_ranks(npts);
    std::vector<double> min_dists(npts);
    mpi::minloc_all(dists_loc.data(),min_dists.data(),min_ranks.data(),npts);

    // now save the results to locm
    for(int ipt = 0; ipt < npts; ipt ++){
        int irank = min_ranks[ipt];
        if(irank == mpi::rank()) {
            locm(ipt,0) = ielem_loc[ipt];
            locm(ipt,1) = irank;
            locm(ipt,2) = xi_loc[ipt];
            locm(ipt,3) = eta_loc[ipt];
            locm(ipt,4) = gama_loc[ipt];
            locm(ipt,5) = min_dists[ipt];
        }
    }

    // bcast to all procs
    MPI_Allreduce(MPI_IN_PLACE, locm.data_handle(), locm.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    // // global data 
    // int nprocs = mpi::size(), myrank = mpi::rank();
    // std::vector<double> dists_glob,xi_glob,eta_glob,gama_glob;
    // std::vector<int> ielem_glob;
    // if(myrank == 0) {
    //     dists_glob.resize(nprocs * npts);
    //     xi_glob.resize(nprocs * npts);
    //     eta_glob.resize(nprocs * npts);
    //     gama_glob.resize(nprocs * npts);
    //     ielem_glob.resize(nprocs * npts);
    // }
    // mpi::gather(dists_loc.data(),dists_glob.data(),npts,0);
    // mpi::gather(xi_loc.data(),xi_glob.data(),npts,0);
    // mpi::gather(eta_loc.data(),eta_glob.data(),npts,0);
    // mpi::gather(gama_loc.data(),gama_glob.data(),npts,0);
    // mpi::gather(ielem_loc.data(),ielem_glob.data(),npts,0);

    // if(myrank == 0) {
    //     // loop to find minimum distants
    //     for(int ipt = 0; ipt < npts; ipt ++) {
    //         int irank = 0;
    //         for(int ir = 1; ir < nprocs; ir ++){
    //             if(dists_glob[ir*npts + ipt] < dists_glob[irank*npts + ipt]) {
    //                 irank = ir;
    //             }
    //         }
    //         locm(ipt,0) = ielem_glob[irank*npts + ipt];
    //         locm(ipt,1) = irank;
    //         locm(ipt,2) = xi_glob[irank*npts + ipt];
    //         locm(ipt,3) = eta_glob[irank*npts + ipt];
    //         locm(ipt,4) = gama_glob[irank*npts + ipt];
    //         locm(ipt,5) = dists_glob[irank*npts + ipt];
    //     }
    // }

    // // bcast to all procs
    // mpi::bcast(locm.data_handle(),locm.size(),0);

    return locm_store;
}

} // namespace WaveSem3D