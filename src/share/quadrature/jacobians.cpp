#include <fmt/format.h>

#include "constants.hpp"
#include "share/quadrature/PolyTools.hpp"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{

using constants::NDIM;

void compute_jacobian_one_element_2or3(
    const double *skelcoord,
    const double *gll_loc,
    double *loc, double *deriv,
    double &jaco_det
);

static double
inv3x3or2x2(const double a[NDIM][NDIM],double ainv[NDIM][NDIM])
{
    // case by case
    double det{};
    if constexpr (NDIM == 3) {
        det = a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
            - a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
            + a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]);
        if(std::abs(det) < std::numeric_limits<double>::epsilon()) {
            det = 1.; // to avoid zero division, but the caller should check if the determinant is close to zero
        }
        ainv[0][0] = (a[1][1]*a[2][2]-a[1][2]*a[2][1]) / det;
        ainv[0][1] = (a[0][2]*a[2][1]-a[0][1]*a[2][2]) / det;
        ainv[0][2] = (a[0][1]*a[1][2]-a[0][2]*a[1][1]) / det;
        ainv[1][0] = (a[1][2]*a[2][0]-a[1][0]*a[2][2]) / det;
        ainv[1][1] = (a[0][0]*a[2][2]-a[0][2]*a[2][0]) / det;
        ainv[1][2] = (a[0][2]*a[1][0]-a[0][0]*a[1][2]) / det;
        ainv[2][0] = (a[1][0]*a[2][1]-a[1][1]*a[2][0]) / det;
        ainv[2][1] = (a[0][1]*a[2][0]-a[0][0]*a[2][1]) / det;
        ainv[2][2] = (a[0][0]*a[1][1]-a[0][1]*a[1][0]) / det;
    } 
    else if constexpr (NDIM == 2) {
        det = a[0][0]*a[1][1] - a[0][1]*a[1][0];
        if(std::abs(det) < std::numeric_limits<double>::epsilon()) {
            det = 1.; // to avoid zero division, but the caller should check if the determinant is close to zero
        }
        ainv[0][0] = a[1][1] / det;
        ainv[0][1] = -a[0][1] / det;
        ainv[1][0] = -a[1][0] / det;
        ainv[1][1] = a[0][0] / det;
    }

    return det;
}

/**
 * @brief radial shape functions of a mapped infinite element (Zienkiewicz-Bettess)
 *
 * The radial direction of an infinite element is *always* carried by exactly two
 * control nodes, whatever NCTRL is: the element's inner and outer skeleton
 * planes, read as the points at zeta = -1 and zeta = 0 rather than zeta = -1 and
 * zeta = +1. The map is
 *
 *     M_0(zeta) = -2 zeta / (1 - zeta) ,  M_1(zeta) = (1 + zeta) / (1 - zeta)
 *
 * which sends zeta = 1 to r = infinity. When the two planes are radially aligned
 * at r_0 and r_1 = 2 r_0 this is r(zeta) = 2 r_0 / (1 - zeta), i.e. the decay
 * pole sits at the origin, which is what the mesher builds
 * (--inf-outer-factor 2). M_0 + M_1 = 1 and M_0' + M_1' = 0, so a rigid
 * translation is still reproduced.
 *
 * On a quadratic skeleton (NCTRL == 3) the intermediate radial plane carries no
 * radial shape function at all: its weight is written as zero, so the caller's
 * tensor-product loop skips it and the radial map stays two-node. The lateral
 * directions keep their full NCTRL Lagrange basis.
 *
 * The outer end zeta = 1 is a pole of the map, which is exactly why the radial
 * quadrature is Gauss-Radau-Legendre with its free end there (libgrl): no node
 * and no integration point ever lands at infinity.
 */
static void
eval_shape_1d_infinite(double zeta, double *shape, double *dshape)
{
    using namespace constants;

    for(int i = 0; i < NCTRL; i ++) {
        shape[i] = 0.0;
        dshape[i] = 0.0;
    }

    const double inv = 1.0 / (1.0 - zeta);
    const double inv2 = inv * inv;
    shape[0]         = -2.0 * zeta * inv;
    shape[NCTRL-1]   = (1.0 + zeta) * inv;
    dshape[0]        = -2.0 * inv2;
    dshape[NCTRL-1]  =  2.0 * inv2;
}

/**
 * @brief compute the jacobian for one element
 * @param skelcoord skeleton coordinates of the element (NCTRL,NDIM)
 * @param gll_loc location of the GLL point in reference element, shape(NDIM)
 * @param loc output: coordinates of the GLL point in physical space, shape(NDIM)
 * @param deriv output: derivatives of the shape function at the GLL point, stored in row-major order, i.e., deriv(i,j) = dx_i/dxi_j
 * @param jaco_det output: jacobian determinant at the GLL point
 * @param is_inf treat the third direction as the radial coordinate of a mapped
 *               infinite element (see eval_shape_1d_infinite); gll_loc[2] is
 *               then a GRL knot (libgrl) instead of a GLL one
 */
void compute_jacobian_one_element(
    const double *skelcoord,
    const double *gll_loc,
    double *loc, double *deriv,
    double &jaco_det,
    bool is_inf
)
{
    using namespace constants;
    std::array<double,NCTRL> cnodes;
    for(int i=0;i<NCTRL;i++) cnodes[i] = -1. + 2. / (NCTRL-1) * i;
    
    // matrix
    double jacomat[NDIM][NDIM], jinv[NDIM][NDIM];

    // compute shape function
    double poly_termx[NCTRL],poly_derix[NCTRL];
    double poly_termy[NCTRL],poly_deriy[NCTRL];
    double poly_termz[NCTRL],poly_deriz[NCTRL];
    lagrange_poly(gll_loc[0],NCTRL,cnodes.data(),poly_termx,poly_derix);
    lagrange_poly(gll_loc[1],NCTRL,cnodes.data(),poly_termy,poly_deriy);
    if(is_inf) {
        eval_shape_1d_infinite(gll_loc[2],poly_termz,poly_deriz);
    }
    else {
        lagrange_poly(gll_loc[2],NCTRL,cnodes.data(),poly_termz,poly_deriz);
    }

   // loop around all control points to calculate xloc/derivatives
    double xloc_sum{},yloc_sum{},zloc_sum{};
    double dx_dxi{},dx_deta{},dx_dgama{};
    double dy_dxi{},dy_deta{},dy_dgama{};
    double dz_dxi{},dz_deta{},dz_dgama{};
    for(int iz = 0; iz < NCTRL; iz++) {
    for(int iy = 0; iy < NCTRL; iy++) {
    for(int ix = 0; ix < NCTRL; ix++) {
        int idx = iz * NCTRL*NCTRL + iy * NCTRL + ix;
        double xelm = skelcoord[idx*NDIM+0];
        double yelm = skelcoord[idx*NDIM+1];
        double zelm = skelcoord[idx*NDIM+2];

        // compute coordinates of GLL points and the derivative
        double prod = poly_termx[ix] * poly_termy[iy] * poly_termz[iz];
        xloc_sum += xelm * prod;
        yloc_sum += yelm * prod;
        zloc_sum += zelm * prod;

        // derivatives
        prod = poly_derix[ix] * poly_termy[iy] * poly_termz[iz];
        dx_dxi += xelm * prod;
        dy_dxi += yelm * prod;
        dz_dxi += zelm * prod;

        prod = poly_termx[ix] * poly_deriy[iy] * poly_termz[iz];
        dx_deta += xelm * prod;
        dy_deta += yelm * prod;
        dz_deta += zelm * prod;

        prod = poly_termx[ix] * poly_termy[iy] * poly_deriz[iz];
        dx_dgama += xelm * prod;
        dy_dgama += yelm * prod;
        dz_dgama += zelm * prod;       
    }}}

    // jacobian
    jacomat[0][0] = dx_dxi; jacomat[0][1] = dx_deta; jacomat[0][2] = dx_dgama;
    jacomat[1][0] = dy_dxi; jacomat[1][1] = dy_deta; jacomat[1][2] = dy_dgama;
    jacomat[2][0] = dz_dxi; jacomat[2][1] = dz_deta; jacomat[2][2] = dz_dgama;
    jaco_det = inv3x3or2x2(jacomat,jinv);

    // sanity check for jacobian determinant
    if(std::abs(jaco_det) < std::numeric_limits<double>::epsilon() || jaco_det < 0.) {
        fmt::print("Warning: jacobian determinant is close to zero or negative at gll_loc ({:.3f},{:.3f},{:.3f}), jaco_det = {:.3e}\n",
            gll_loc[0],gll_loc[1],gll_loc[2],jaco_det);
    }

    // coordinates
    loc[0] = xloc_sum; loc[1] = yloc_sum; loc[2] = zloc_sum;

    // derivatives
    memcpy(deriv, jinv, NDIM*NDIM*sizeof(double));
}

static void
eval_shape_1d_2or3(double xi, double *shape, double *dshape)
{
    using namespace constants;

    if constexpr (NCTRL == 2) {
        shape[0] = 0.5 * (1.0 - xi);
        shape[1] = 0.5 * (1.0 + xi);
        dshape[0] = -0.5;
        dshape[1] = 0.5;
    }
    else if constexpr (NCTRL == 3) {
        shape[0] = 0.5 * xi * (xi - 1.0);
        shape[1] = 1.0 - xi * xi;
        shape[2] = 0.5 * xi * (xi + 1.0);
        dshape[0] = xi - 0.5;
        dshape[1] = -2.0 * xi;
        dshape[2] = xi + 0.5;
    }
}

void compute_jacobian_one_element_2or3(
    const double *skelcoord,
    const double *gll_loc,
    double *loc, double *deriv,
    double &jaco_det
)
{
    using namespace constants;
    double jacomat[NDIM][NDIM], jinv[NDIM][NDIM];
    double shapex[NCTRL], dshapex[NCTRL];
    double shapey[NCTRL], dshapey[NCTRL];
    double shapez[NCTRL], dshapez[NCTRL];

    eval_shape_1d_2or3(gll_loc[0], shapex, dshapex);
    eval_shape_1d_2or3(gll_loc[1], shapey, dshapey);
    if constexpr (NDIM == 3) {
        eval_shape_1d_2or3(gll_loc[2], shapez, dshapez);
    }
    else {
        shapez[0] = 1.0;
        dshapez[0] = 0.0;
    }

    for (int i = 0; i < NDIM; ++i) {
        loc[i] = 0.0;
        for (int j = 0; j < NDIM; ++j) {
            jacomat[i][j] = 0.0;
            jinv[i][j] = 0.0;
        }
    }

    if constexpr (NDIM == 3) {
        for (int iz = 0; iz < NCTRL; ++iz) {
        for (int iy = 0; iy < NCTRL; ++iy) {
        for (int ix = 0; ix < NCTRL; ++ix) {
            const int idx = iz * NCTRL * NCTRL + iy * NCTRL + ix;
            const double shape = shapex[ix] * shapey[iy] * shapez[iz];
            const double dxi = dshapex[ix] * shapey[iy] * shapez[iz];
            const double deta = shapex[ix] * dshapey[iy] * shapez[iz];
            const double dgamma = shapex[ix] * shapey[iy] * dshapez[iz];

            for (int idim = 0; idim < NDIM; ++idim) {
                const double coord = skelcoord[idx * NDIM + idim];
                loc[idim] += coord * shape;
                jacomat[idim][0] += coord * dxi;
                jacomat[idim][1] += coord * deta;
                jacomat[idim][2] += coord * dgamma;
            }
        }}}
    }
    else if constexpr (NDIM == 2) {
        for (int iy = 0; iy < NCTRL; ++iy) {
        for (int ix = 0; ix < NCTRL; ++ix) {
            const int idx = iy * NCTRL + ix;
            const double shape = shapex[ix] * shapey[iy];
            const double dxi = dshapex[ix] * shapey[iy];
            const double deta = shapex[ix] * dshapey[iy];

            for (int idim = 0; idim < NDIM; ++idim) {
                const double coord = skelcoord[idx * NDIM + idim];
                loc[idim] += coord * shape;
                jacomat[idim][0] += coord * dxi;
                jacomat[idim][1] += coord * deta;
            }
        }}
    }

    jaco_det = inv3x3or2x2(jacomat,jinv);

    // sanity check for jacobian determinant
    if(std::abs(jaco_det) < std::numeric_limits<double>::epsilon() || jaco_det < 0.) {
        if constexpr (NDIM == 3) {
            fmt::print("Warning: jacobian determinant is close to zero or negative at gll_loc ({:.3f},{:.3f},{:.3f}), jaco_det = {:.3e}\n",
                gll_loc[0],gll_loc[1],gll_loc[2],jaco_det);
        }
        else {
            fmt::print("Warning: jacobian determinant is close to zero or negative at gll_loc ({:.3f},{:.3f}), jaco_det = {:.3e}\n",
                gll_loc[0],gll_loc[1],jaco_det);
        }
    } 

    // derivatives
    memcpy(deriv, jinv, NDIM*NDIM*sizeof(double));
}
} // namespace WaveSem3D
