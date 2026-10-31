#ifndef _WSEM_CUBE2SPH_HPP
#define _WSEM_CUBE2SPH_HPP

#include "mesh/Mesh.hpp"
#include "database/database.hpp"

namespace WaveSem3D
{

class Cube2SphTransformer {

public:

    Cube2SphTransformer(Mesh &mesh, MaterialDatabase &matdb)
        : mesh_ptr_(&mesh),
          db_ptr_(&matdb) {}

    Cube2SphTransformer() = default;

    double cen_colat, cen_lon; // in degrees; cen_colat is GEOCENTRIC, converted from central_lat
    double rotation_angle; // in degrees
    double RADIUS; // sphere radius

    // flattening (a - c)/a of the reference body at its surface (1/298.257 for
    // the Earth, 0 for a sphere). Always used to turn geodetic latitudes
    // (central_lat, sources, receivers) into geocentric ones; it also scales
    // the flattening profile when ellipsoidal_mesh is on.
    double surface_flattening{1.0/298.257};

    // stretch the mesh, and the source/receiver depths, into the ellipsoid
    // given by the flattening profile; off = the mesh stays a sphere
    bool ellipsoidal_mesh{false};

    // copy of original skeleton coordinates for material transformation
    View<double,3> skelcoord_orig;

    std::vector<double> flattening_profile; // f(r), filled when ellipsoidal_mesh is on
    std::vector<double> normalized_radii;

    void read_parameters();
    void transform_mesh();
    void transform_materials();
    void transform_pml();
    void execute();

    double get_ellipticity(double r_norm) const;

    // geocentric colatitude, in degrees, of a geodetic latitude in degrees
    double geocentric_colat(double lat_deg) const;

    void rotate_point(double lon,double lat,double depth,
                      double &theta,double &phi,
                      double &x,double &y,double &z,
                     double *__restrict Rmat) const;

    void rotate_force(double lon,double lat,double depth,
                        double &fx,double &fy,double &fz,
                        double &x,double &y,double &z) const;
    void rotate_moment(double lon,double lat,double depth,
                        double mrr,double mtt,double mpp,
                        double mrt,double mrp,double mtp,
                        double &mxx,double &myy,double &mzz,
                        double &myz,double &mxz,double &mxy) const;
private:
    Mesh *mesh_ptr_;
    MaterialDatabase *db_ptr_;
    std::vector<double> skelcoord_orig_vec;

    void create_ellipticity_profile_();

};

}


#endif // _WSEM_CUBE2SPH_HPP