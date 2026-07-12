#ifndef _WAVESEM_CUBE2SPH_HPP
#define _WAVESEM_CUBE2SPH_HPP

#include "mesh/Mesh.hpp"
#include "database/database.hpp"

namespace WaveSem3D
{

class Cube2SphTransformer {

public:

    Cube2SphTransformer(Mesh &mesh, MaterialDatabase &matdb)
        : mesh_ptr_(&mesh),
          db_ptr_(&matdb) {
              // deep copy the original skeleton coordinates (Kokkos View
              // assignment is a shallow alias, so allocate + deep_copy)
              skelcoord_orig_vec.resize(
                  mesh_ptr_->skelcoord.extent(0) *
                  mesh_ptr_->skelcoord.extent(1) *
                  mesh_ptr_->skelcoord.extent(2)
              );
              skelcoord_orig = View<double,3>(
                  skelcoord_orig_vec.data(),
                  mesh_ptr_->skelcoord.extent(0),
                  mesh_ptr_->skelcoord.extent(1),
                  mesh_ptr_->skelcoord.extent(2)
              );
              std::copy(mesh_ptr_->skelcoord.data_handle(),
                        mesh_ptr_->skelcoord.data_handle() +
                        mesh_ptr_->skelcoord.size(),        
                        skelcoord_orig_vec.begin());
          }

    Cube2SphTransformer() = default;

    double cen_colat, cen_lon; // in degrees
    double rotation_angle; // in degrees
    double RADIUS; // sphere radius
    bool enable_ellipticity{false};
    double flattening_earth_surface{1.0/298.257};

    // copy of original skeleton coordinates for material transformation
    View<double,3> skelcoord_orig;

    std::vector<double> flattening_earth;
    std::vector<double> normalized_radii;

    void read_parameters();
    void transform_mesh();
    void transform_materials();
    void transform_pml();
    void execute();

    double get_ellipticity(double r_norm) const;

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


#endif // _WAVESEM_CUBE2SPH_HPP