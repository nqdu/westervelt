#include "mesh/Mesh.hpp"
#include "mesh/mesh_utils.hpp"

#include "share/quadrature/PolyTools.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "constants.hpp"
#include <fmt/base.h>
#include <cmath>


namespace WaveSem3D {

/**
 * @brief Compute coordinates and derivative for a given point (3D).
 *
 * `gll_loc` is the point in the element's own reference cube. For a finite
 * element that is the usual GLL coordinate triple in [-1,1]^3. For an infinite
 * element (mesh.is_inf_elem[ielem]) the first two entries are unchanged but the
 * radial one is the Gauss-Radau-Legendre coordinate zeta of libgrl, which lives
 * on the same [-1,1) but is mapped to the physical radius by the infinite map
 *
 *     r(zeta) = 2 R_in / (1 - zeta)                 (mesh.inf_inner_radius)
 *
 * so zeta = 1 is r = infinity. That map is applied inside
 * compute_jacobian_one_element through its `is_inf` flag, which swaps the
 * radial shape functions for the two-node infinite ones; nothing has to be
 * rescaled afterwards, because the Jacobian it returns is already the one of
 * the infinite map.
 *
 * @param[in] ielem element index
 * @param[in] gll_loc xi_loc,eta_loc,gamma_loc local coordinates
 * @param[out] loc xloc,yloc,zloc geometrical coordinates
 * @param[out] deriv derivatives of the inverse Jacobian, deriv(i,j) = dxi_i/dx_j
 * @param[out] jaco_loc jacobian determinant
 */
void Mesh::
compute_jacobian(int ielem,const double *gll_loc,
                double *loc, double *deriv,
                double &jaco_loc) const
{
    compute_jacobian_one_element(
        &skelcoord(ielem,0,0),
        gll_loc,
        loc,deriv,
        jaco_loc,
        is_inf_elem[ielem] != 0
    );
}

/**
 * @brief compute all the jacobians in each element
 * @note the skelcoord should be obtained before running this sub
*/
void Mesh ::compute_jacobian()
{
    using namespace constants;

    auto INDEX2GLL = [](int k, int j, int i){
        return k * NGLLX * NGLLY + j * NGLLX + i;
    };

    // allocate space 
    double deriv[NDIM*NDIM];
    double locs[NDIM];

    // update jacobians
    for(int ielem = 0; ielem < nelmnts; ielem ++){
    // the radial knots of an infinite element are the GRL ones: its map has a
    // pole at zeta = 1, which is exactly where the GLL table ends
    const double *kz = is_inf_elem[ielem] ? libgrl::knots.data()
                                          : libgll::knots.data();
    for(int iz = 0; iz < NGLLZ; iz ++){
    for(int iy = 0; iy < NGLLY; iy ++){
    for(int ix = 0; ix < NGLLX; ix++){
        using libgll::knots;
        int igll3 = INDEX2GLL(iz,iy,ix);
        double gll_loc[NDIM] = {knots[ix],knots[iy],kz[iz]};
        double jacol;
        int inode = conn(ielem,igll3);
        this -> compute_jacobian(ielem,gll_loc,locs,deriv,jacol);

        for(int i = 0; i < NDIM; i ++) globcoord(inode,i) = locs[i];

        // copy to jacobian matrix
        jacomat(ielem,0,0,igll3) = deriv[0]; jacomat(ielem,0,1,igll3) = deriv[1];
        jacomat(ielem,0,2,igll3) = deriv[2]; jacomat(ielem,1,0,igll3) = deriv[3];
        jacomat(ielem,1,1,igll3) = deriv[4]; jacomat(ielem,1,2,igll3) = deriv[5];
        jacomat(ielem,2,0,igll3) = deriv[6]; jacomat(ielem,2,1,igll3) = deriv[7];
        jacomat(ielem,2,2,igll3) = deriv[8];
        jacodet(ielem,igll3) = jacol;
    }}}}

    to_device();

}

/**
 * @brief compute surface jacobian and normal vector for a plane-like surface
 * @param nfaces no. of faces to compute
 * @param[in] bdry_ielem element index, shape(nfaces)
 * @param[in] bdry_ielem igll3 index, shape(nfaces,NGLLSF)
 * @param[out] jacoSFw 2d jacobians * weights, shape(nfaces, NGLLSF)
 * @param[out] normal normal vectors 
 */
void Mesh::
compute_jacobianSF(
    int nfaces,View<const int,1> bdry_ielem, 
    View<const int,2> bdry_igll3,
    View<Real,2> jacoSFw, 
    View<Real,3> normal
) const
{
    using namespace constants;
    using libgll::knots, libgll::wgll;

    auto INDEX2GLL = [](int k, int j, int i){
        return k * NGLLX * NGLLY + j * NGLLX + i;
    };

    // control nodes and polynomial
    const int nc2 = NCTRL * NCTRL;
    double control_local[NCTRL];
    // allocate shape function
    double poly_termx[NCTRL],poly_derix[NCTRL];
    double poly_termz[NCTRL],poly_deriz[NCTRL];
    for(int i=0;i<NCTRL;i++) control_local[i] = -1. + 2. / (NCTRL-1) * i;

    for(int iface = 0; iface < nfaces; iface ++){
        // we compute normal vectors which point outside media 1
        int ielem = bdry_ielem[iface];

        // determine the control points on this face
        int igll3_cent = bdry_igll3(iface,NGLLSF/2);
        int xid[2],yid[2],zid[2];
        double nodex[nc2],nodey[nc2],nodez[nc2];
        int iside = detail::find_surface_iside(igll3_cent);
        detail::find_surface_index_ranges(iside,xid,yid,zid,true);
        int n = 0;
        for(int iz = zid[0]; iz <= zid[1]; iz++){
        for(int iy = yid[0]; iy <= yid[1]; iy++){
        for(int ix = xid[0]; ix <= xid[1]; ix++){
            int idx = iz * NCTRL * NCTRL + iy * NCTRL + ix;
            nodex[n] = skelcoord(ielem,idx,0);
            nodey[n] = skelcoord(ielem,idx,1); 
            nodez[n] = skelcoord(ielem,idx,2);
            n += 1;
        }}}

        // compute jacobian for each 
        for(int iz = 0; iz < NGLLZ; iz ++){
        for(int ix = 0; ix < NGLLX; ix ++){
            int igll2 = iz * NGLLX + ix;
            double xi = knots[ix], eta = knots[iz];

            // compute shape function
            lagrange_poly(xi,NCTRL,control_local,poly_termx,poly_derix);
            lagrange_poly(eta,NCTRL,control_local,poly_termz,poly_deriz);

            // compute derivatives
            double dx_dxi = 0., dx_deta = 0.;
            double dy_dxi = 0., dy_deta = 0.;
            double dz_dxi = 0., dz_deta = 0.;
            for(int j = 0; j < NCTRL; j ++) {
            for(int i = 0; i < NCTRL; i ++) {
                int idx = j * NCTRL + i;
                double xelm = nodex[idx];
                double zelm = nodez[idx];
                double yelm = nodey[idx];
                double d1 = poly_derix[i] * poly_termz[j];
                double d2 = poly_termx[i] * poly_deriz[j];

                dx_dxi += xelm * d1;
                dx_deta += xelm * d2;
                dy_dxi += yelm * d1;
                dy_deta += yelm * d2;
                dz_dxi += zelm * d1;
                dz_deta += zelm * d2;
            }}

            // compute the normal vector
            double nx = dy_dxi * dz_deta - dy_deta * dz_dxi;
            double ny = dz_dxi * dx_deta - dz_deta * dx_dxi;
            double nz = dx_dxi * dy_deta - dx_deta * dy_dxi;
            double jaco = std::sqrt(nx*nx + ny * ny + nz * nz);

            // make sure the normal vector is outside the element
            int inode = conn(ielem,bdry_igll3(iface,igll2));
            int inode1;
            switch (iside)
            {
            case 0:
                inode1 = conn(ielem,INDEX2GLL(0,0,NGLLX-1));
                /* code */
                break;
            case 1:
                inode1 = conn(ielem,INDEX2GLL(0,0,0));
                break;
            case 2:
                inode1 = conn(ielem,INDEX2GLL(0,NGLLY-1,0));
                break; 
            case 3:
                inode1 = conn(ielem,INDEX2GLL(0,0,0));
                break;
            case 4:
                inode1 = conn(ielem,INDEX2GLL(NGLLZ - 1,0,0));
                break;
            default:
                inode1 = conn(ielem,INDEX2GLL(0,0,0));
                break;
            }
            Real v[3] = {globcoord(inode1,0) - globcoord(inode,0),
                            globcoord(inode1,1) - globcoord(inode,1),
                            globcoord(inode1,2) - globcoord(inode,2)};
            Real sig = 1.;
            if(v[0] * nx + v[1] * ny + v[2] * nz > 0.) sig = -1;

            if(jaco <=0) {
                fmt::print("the jacobian is less than 0!\n");
                exit(1);
            }

            // set norm vector
            nx = nx / jaco * sig;
            ny = ny / jaco * sig;
            nz = nz / jaco * sig;

            // set jacobian and normal vector
            normal(iface,igll2,0) = nx;
            normal(iface,igll2,1) = ny;
            normal(iface,igll2,2) = nz;
            jacoSFw(iface,igll2) = jaco * wgll[ix] * wgll[iz];
        }}

    }
}

} // namespace WaveSem3D