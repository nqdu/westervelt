#include "cube2sph/cube2sph.hpp"
#include "share/misc/transform.hpp"

#include <fmt/base.h>
#include <cmath>

namespace WaveSem3D {
// 3x3 rotation matrix stored row-major: R(i,j) = R[i*3+j]

/**
 * @brief convert geodetic latitude (in degrees) to geocentric colatitude (in radians)
 * @param lat_in_deg 
 * @param f 
 * @return 
 */
static double 
lat2geocentric_colat(double lat_in_deg, double f) 
{
    const double DEGREES_TO_RADIANS = M_PI / 180.;
    const double ONE_MINUS_F_SQUARED = (1. - f) * (1. - f);
    double theta = M_PI / 2. - atan( ONE_MINUS_F_SQUARED* std::tan(lat_in_deg * DEGREES_TO_RADIANS) );

    return theta;
}

static void
create_rot_matrix(double *__restrict R,double theta,double phi) {
    double st = std::sin(theta);
    double ct = std::cos(theta);
    double sp = std::sin(phi);
    double cp = std::cos(phi);

    // Compute rotation matrix from spherical (North, East, Vertical) to Cartesian (x, y, z)
    // Using Harvard normal modes convention
    for(int iorientation = 0; iorientation < 3; iorientation++) {
        double stazi = 0, stdip = 0;
        
        // North
        if (iorientation == 0) {
            stazi = 0.0;
            stdip = 0.0;
        }
        // East
        else if (iorientation == 1) {
            stazi = 90.0;
            stdip = 0.0;
        }
        // Vertical
        else if (iorientation == 2) {
            stazi = 0.0;
            stdip = -90.0;
        }
        
        double thetan = (90.0 + stdip) * M_PI / 180.0;
        double phin = stazi * M_PI / 180.0;
        
        // Local spherical basis vector
        double n[3];
        n[0] = std::cos(thetan);           // vertical component
        n[1] = -std::sin(thetan) * std::cos(phin);  // N-S component
        n[2] = std::sin(thetan) * std::sin(phin);   // E-W component

        // Transform to Cartesian coordinates
        R[iorientation*3 + 0] = n[0] * st * cp + n[1] * ct * cp - n[2] * sp;
        R[iorientation*3 + 1] = n[0] * st * sp + n[1] * ct * sp + n[2] * cp;
        R[iorientation*3 + 2] = n[0] * ct - n[1] * st;
    }
}

/**
 * @brief rotate point from spherical to Cartesian coordinates, ellipticity considered
 * @param lon longitude in degrees
 * @param lat latitude in degrees
 * @param depth depth, in same unit as radius
 * @param theta geocentric colatitude in radians (output)
 * @param phi longitude in radians (output)
 * @param x x coordinate (output), in same unit as radius
 * @param y y coordinate (output), in same unit as radius
 * @param z z coordinate (output), in same unit as radius
 * @param Rmat rotation matrix (output) 3x3
 */
double Cube2SphTransformer::geocentric_colat(double lat_deg) const
{
    return lat2geocentric_colat(lat_deg, surface_flattening) * 180. / M_PI;
}

void Cube2SphTransformer::
rotate_point(
    double lon,double lat,double depth,
    double &theta,double &phi,
    double &x,double &y,double &z,
    double *__restrict Rmat) const 
{
    // the latitude is geodetic whether or not the mesh is stretched
    theta = lat2geocentric_colat(lat, surface_flattening);
    phi = lon * M_PI / 180.;

    // stretch the radius, as transform_mesh() does to the mesh
    double r0 = 1.;
    if(ellipsoidal_mesh) {
        double cost = std::cos(theta);
        double p20 = 0.5 * (3. * cost * cost - 1.);
        double f = get_ellipticity((RADIUS - depth) / RADIUS);
        double factor = 1.0 - (2./3.) * f * p20;
        r0 = r0 * factor;
    }
    double r_target = (r0 - depth / RADIUS) * RADIUS;

    // compute Cartesian coordinates
    x = r_target * std::sin(theta) * std::cos(phi);
    y = r_target * std::sin(theta) * std::sin(phi);
    z = r_target * std::cos(theta);

    // get rotation matrix (written directly into the output buffer)
    create_rot_matrix(Rmat,theta,phi);
}

/**
 * @brief rotate force vector from spherical to Cartesian coordinates, ellipticity considered
 * @param lon longitude in degrees
 * @param lat latitude in degrees
 * @param depth depth, in same unit as radius
 * @param fx force x component (input/output)
 * @param fy force y component (input/output)
 * @param fz force z component (input/output)
 * @param x x coordinate (output), in same unit as radius
 * @param y y coordinate (output), in same unit as radius
 * @param z z coordinate (output), in same unit as radius
 */
void Cube2SphTransformer::
rotate_force(
    double lon,double lat,double depth,
    double &fx,double &fy,double &fz,
    double &x,double &y,double &z) const 
{
    double theta,phi;
    double R[9];
    this -> rotate_point(
        lon,lat,depth,
        theta,phi,
        x,y,z,
        R
    );

    double force[3] = {fy, fx, fz}; // note the swap between fx and fy, as y -> N, x -> E

    // normalize force with factor
    double factor = std::sqrt(force[0]*force[0] + force[1]*force[1] + force[2]*force[2]);
    if(factor == 0) factor = 1.;
    for(int i = 0; i < 3; i++) force[i] /= factor;

    // force_cart = R^T * force, i.e. force_cart[i] = sum_j R(j,i) * force[j]
    double force_cart[3];
    for(int i = 0; i < 3; i++) {
        force_cart[i] = R[0*3+i] * force[0] + R[1*3+i] * force[1] + R[2*3+i] * force[2];
    }

    // set new force
    fx = force_cart[0] * factor;
    fy = force_cart[1] * factor;
    fz = force_cart[2] * factor;
}

/**
 * @brief rotate moment tensor from spherical to Cartesian coordinates, ellipticity considered
 * @param lon longitude in degrees
 * @param lat latitude in degrees
 * @param depth depth, in same unit as radius
 * @param mrr moment rr component (input)
 * @param mtt moment tt component (input)
 * @param mpp moment pp component (input)
 * @param mrt moment rt component (input)
 * @param mrp moment rp component (input)
 * @param mtp moment tp component (input)
 * @param mxx moment xx component (output)
 * @param myy moment yy component (output)
 * @param mzz moment zz component (output)
 * @param myz moment yz component (output)
 * @param mxz moment xz component (output)
 * @param mxy moment xy component (output)
 */
void Cube2SphTransformer::
rotate_moment(double lon,double lat,double depth,
            double mrr,double mtt,double mpp,
            double mrt,double mrp,double mtp,
            double &mxx,double &myy,double &mzz,
            double &myz,double &mxz,double &mxy) const
{
    double theta,phi;
    double R[9];
    this -> rotate_point(
        lon,lat,depth,
        theta,phi,
        mxx,myy,mzz,
        R
    );

    // get factor 
    double factor = std::max({std::abs(mrr),std::abs(mtt),std::abs(mpp),
                     std::abs(mrt),std::abs(mrp),std::abs(mtp)});
    if(factor == 0.) factor = 1.;
    double Mrr = mrr / factor;
    double Mtt = mtt / factor;
    double Mpp = mpp / factor;
    double Mrt = mrt / factor;
    double Mrp = mrp / factor;
    double Mtp = mtp / factor;

    // Transform from spherical (r,θ,φ) to Cartesian (x,y,z)
    double st = std::sin(theta);
    double ct = std::cos(theta);
    double sp = std::sin(phi);
    double cp = std::cos(phi);
    double Mxx = st*st*cp*cp*Mrr + ct*ct*cp*cp*Mtt + sp*sp*Mpp
                + 2.0*st*ct*cp*cp*Mrt - 2.0*st*sp*cp*Mrp - 2.0*ct*sp*cp*Mtp;
    double Myy = st*st*sp*sp*Mrr + ct*ct*sp*sp*Mtt + cp*cp*Mpp
                + 2.0*st*ct*sp*sp*Mrt + 2.0*st*sp*cp*Mrp + 2.0*ct*sp*cp*Mtp;
    double Mzz = ct*ct*Mrr + st*st*Mtt - 2.0*st*ct*Mrt;
    double Mxy = st*st*sp*cp*Mrr + ct*ct*sp*cp*Mtt - sp*cp*Mpp
                + 2.0*st*ct*sp*cp*Mrt + st*(cp*cp-sp*sp)*Mrp + ct*(cp*cp-sp*sp)*Mtp;
    double Mxz = st*ct*cp*Mrr - st*ct*cp*Mtt
                + (ct*ct-st*st)*cp*Mrt - ct*sp*Mrp + st*sp*Mtp;
    double Myz = st*ct*sp*Mrr - st*ct*sp*Mtt
                + (ct*ct-st*st)*sp*Mrt + ct*cp*Mrp - st*cp*Mtp;
    // set new moment tensor, rescale with factor
    mxx = Mxx * factor;
    myy = Myy * factor;
    mzz = Mzz * factor;
    mxy = Mxy * factor;
    mxz = Mxz * factor;
    myz = Myz * factor;
}

} // namespace WaveSem3D