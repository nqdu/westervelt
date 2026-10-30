#include "cube2sph/cube2sph.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/misc/transform.hpp"

#include <yaml-cpp/yaml.h>
#include <fmt/base.h>
#include <cmath>
#include <utility>

namespace WaveSem3D {

namespace {
// 3x3 matrix helpers, row-major: A(i,j) = A[i*3+j]
inline void mat3_mul(const double *A,const double *B,double *__restrict C) {
    for(int i = 0; i < 3; i++) {
    for(int j = 0; j < 3; j++) {
        double s = 0.;
        for(int k = 0; k < 3; k++) s += A[i*3+k] * B[k*3+j];
        C[i*3+j] = s;
    }}
}

inline void mat3_transpose(const double *A,double *__restrict AT) {
    for(int i = 0; i < 3; i++)
    for(int j = 0; j < 3; j++)
        AT[i*3+j] = A[j*3+i];
}

inline void mat3_inverse(const double *A,double *__restrict Ainv) {
    double a = A[0], b = A[1], c = A[2];
    double d = A[3], e = A[4], f = A[5];
    double g = A[6], h = A[7], i = A[8];
    double det = a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g);
    double invdet = 1. / det;
    Ainv[0] = (e*i-f*h) * invdet;
    Ainv[1] = (c*h-b*i) * invdet;
    Ainv[2] = (b*f-c*e) * invdet;
    Ainv[3] = (f*g-d*i) * invdet;
    Ainv[4] = (a*i-c*g) * invdet;
    Ainv[5] = (c*d-a*f) * invdet;
    Ainv[6] = (d*h-e*g) * invdet;
    Ainv[7] = (b*g-a*h) * invdet;
    Ainv[8] = (a*e-b*d) * invdet;
}
} // anonymous namespace

void Cube2SphTransformer::read_parameters() 
{
    // mpi 
    int myrank = mpi::rank();

    // read from config file
    YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);
    YAML::Node cube2sph_node = config["cube2sph"];

    // sanity check
    if(!cube2sph_node["central_lat"] || !cube2sph_node["central_lon"] ||
        !cube2sph_node["radius"] || !cube2sph_node["rot_angle"]) {
        fmt::print("Error: cube2sph parameters missing in config.yaml!\n");
        mpi::abort();
    }
    // the keys these replaced: refuse them rather than silently use a default
    static const std::pair<const char*, const char*> renamed[] = {
        {"enable_ellipticity", "ellipsoidal_mesh"},
        {"flattening_earth_surface", "surface_flattening"}};
    for(const auto &[old_key, new_key] : renamed) {
        if(cube2sph_node[old_key]) {
            if(myrank == 0) {
                fmt::print("Error: cube2sph.{} was renamed to cube2sph.{} in config.yaml\n",
                           old_key, new_key);
            }
            mpi::abort();
        }
    }

    double lat0 = cube2sph_node["central_lat"].as<Real>();
    double lon0 = cube2sph_node["central_lon"].as<Real>();
    double R = cube2sph_node["radius"].as<Real>();
    double G = cube2sph_node["rot_angle"].as<Real>();

    // set value
    RADIUS = R;
    cen_lon = lon0;
    rotation_angle = G;
    surface_flattening = cube2sph_node["surface_flattening"] ?
                         cube2sph_node["surface_flattening"].as<double>() : (1.0/298.257);
    ellipsoidal_mesh = cube2sph_node["ellipsoidal_mesh"] ?
                       cube2sph_node["ellipsoidal_mesh"].as<bool>() : false;

    // central_lat is geodetic, like the source and receiver latitudes that
    // rotate_point() converts: put the chunk centre in the same geocentric frame
    cen_colat = geocentric_colat(lat0);

    // the flattening profile is only needed to stretch the mesh
    if(ellipsoidal_mesh) {
        this -> create_ellipticity_profile_();
    }

    if(myrank == 0){
        fmt::print("==============================\n");
        fmt::print("\nreading cube2sph transform parameters ...\n");
        fmt::print("central_lat central_lon rot_ang = {} {} {} (geocentric colatitude {})\n",
                   lat0, lon0, G, cen_colat);
        fmt::print("radius = {}, surface flattening = {:e}\n", R, surface_flattening);
        fmt::print("ellipsoidal mesh {}\n", ellipsoidal_mesh ? "on" : "off");
    }

}

void Cube2SphTransformer:: 
transform_mesh() 
{
    // mpi 
    using namespace constants;
    int myrank = mpi::rank();

    // set value to mesh
    mesh_ptr_->is_spherical = true;
    mesh_ptr_->EARTH_RADIUS = RADIUS;

    // save original skeleton coordinates for material transformation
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
              skelcoord_orig_vec.begin()
    );

    // cube2sph transform
    for(int ielem = 0; ielem < mesh_ptr_->nelmnts; ielem ++){
        // skeleton
        double x,y,z;
        for(int i = 0; i < NCTRLEM; i ++){
            double radius_scaled = RADIUS / mesh_ptr_->SCALE_LENGTH;
            cube2sph(
                mesh_ptr_->skelcoord(ielem,i,0),
                mesh_ptr_->skelcoord(ielem,i,1),
                mesh_ptr_->skelcoord(ielem,i,2), 
                radius_scaled, x, y, z
            );
            rotate2target(cen_colat,cen_lon,rotation_angle,x,y,z);

            // stretch nodes if ellipticity enabled
            if(ellipsoidal_mesh) {
                double radi = std::sqrt(x*x + y*y + z*z);
                double theta = std::acos(z / radi); // geocentric colatitude
                double f = get_ellipticity(radi); // get flattening at this radius

                // stretch radi 
                double cost = std::cos(theta);
                double p20 = 0.5 * (3. * cost * cost - 1.);

                double factor = 1.0 - (2./3.) * f * p20;
                x *= factor;
                y *= factor;
                z *= factor;
            }

            mesh_ptr_->skelcoord(ielem,i,0) = x;
            mesh_ptr_->skelcoord(ielem,i,1) = y;
            mesh_ptr_->skelcoord(ielem,i,2) = z;
        }
    }

    // compute jacobian
    mesh_ptr_->compute_jacobian();

    // recompute surface jacobians and normals on the deformed mesh for all
    // coupling surfaces (use the first side of each coupling face)
    for(auto &[name,coup] : mesh_ptr_->coupling_surfaces) {
        if(coup.nfaces > 0) {
            mesh_ptr_->compute_jacobianSF(
                coup.nfaces, coup.face_ielem1, coup.gll_nodes1,
                coup.jacoSFw, coup.norm
            );
        }
    }

    // and for all boundary surfaces
    for(auto &[surface_name, bdry] : mesh_ptr_->boundary_surfaces) {
        if(bdry.nfaces > 0) {
            mesh_ptr_->compute_jacobianSF(
                bdry.nfaces, bdry.face_ielem, bdry.gll_nodes,
                bdry.jacoSFw, bdry.norm
            );
        }
    }

    // rebuild PML physical exterior boundary on the deformed mesh
    // if(mesh_ptr_->ENABLE_PML) {
    //     mesh_ptr_->prepare_pml_physical_bdry();
    // }

    // get min and max coordinates
    const double inf = std::numeric_limits<double>::infinity();
    double locmin[NDIM] ={inf,inf,inf},locmax[NDIM] ={ -inf,-inf,-inf};
    for(int iel = 0; iel < mesh_ptr_->nelmnts; iel ++ ){
    for(int ic = 0; ic < NCTRLEM; ic ++) {
    for(int idim = 0; idim < NDIM; idim ++) {
        locmin[idim] = std::min(locmin[idim],skelcoord_orig(iel,ic,idim));
        locmax[idim] = std::max(locmax[idim],skelcoord_orig(iel,ic,idim));
    }}}

    double temp[NDIM];
    mpi::allreduce(locmin,temp,NDIM,MPI_MIN); memcpy(locmin,temp,sizeof(double)*NDIM);
    mpi::allreduce(locmax,temp,NDIM,MPI_MAX); memcpy(locmax,temp,sizeof(double)*NDIM);
    for(int idim = 0; idim < NDIM; idim ++) {
        locmin[idim] *= mesh_ptr_->SCALE_LENGTH;
        locmax[idim] *= mesh_ptr_->SCALE_LENGTH;
    }
    if(myrank == 0){
        fmt::print("==============================\n");
        fmt::print("\noriginal coordinates ...\n");
        fmt::print("xmin xmax = {:g} {:g}\n",locmin[0],locmax[0]);
        fmt::print("ymin ymax = {:g} {:g}\n",locmin[1],locmax[1]);
        fmt::print("zmin zmax = {:g} {:g}\n",locmin[2],locmax[2]);
    }

    // new coordinates
    locmin[0] = locmin[1] = locmin[2] = inf;
    locmax[0] = locmax[1] = locmax[2] = -inf;
    for(int iel = 0; iel < mesh_ptr_->nelmnts; iel ++ ){
    for(int ic = 0; ic < NCTRLEM; ic ++) {
    for(int idim = 0; idim < NDIM; idim ++) {
        locmin[idim] = std::min(locmin[idim],mesh_ptr_->skelcoord(iel,ic,idim));
        locmax[idim] = std::max(locmax[idim],mesh_ptr_->skelcoord(iel,ic,idim));
    }}} 
    mpi::allreduce(locmin,temp,NDIM,MPI_MIN); memcpy(locmin,temp,sizeof(double)*NDIM);
    mpi::allreduce(locmax,temp,NDIM,MPI_MAX); memcpy(locmax,temp,sizeof(double)*NDIM);
    for(int idim = 0; idim < NDIM; idim ++) {
        locmin[idim] *= mesh_ptr_->SCALE_LENGTH;
        locmax[idim] *= mesh_ptr_->SCALE_LENGTH;
    }
    if(myrank == 0){
        fmt::print("==============================\n");
        fmt::print("\nnew coordinates ...\n");
        fmt::print("xmin xmax = {:g} {:g}\n",locmin[0],locmax[0]);
        fmt::print("ymin ymax = {:g} {:g}\n",locmin[1],locmax[1]);
        fmt::print("zmin zmax = {:g} {:g}\n",locmin[2],locmax[2]);
    }
}

static void get_geodetic_lat_lon_depth(
    double x, double y, double z, double f,
    double &lat, double &lon, double &depth
) 
{
    // get original x/y/z
    double radi = std::sqrt(x*x + y*y + z*z);
    double theta0 = std::acos(z / radi); // geocentric colatitude
    double cost = std::cos(theta0);
    double p20 = 0.5 * (3. * cost * cost - 1.);
    double factor = 1.0 + (2./3.) * f * p20;
    double x_orig = x * factor;
    double y_orig = y * factor;
    double z_orig = z * factor;
    double radi_orig = std::sqrt(x_orig*x_orig + y_orig*y_orig + z_orig*z_orig);

    // comptue parameters
    double a = radi_orig * 3. / (3. - f);
    double b = a * (1. - f);
    double e2 = 2. * f - f*f;
    double e2p = e2 / (1. - e2);

    // using browring's method
    double p = std::hypot(x,y);
    double theta=  std::atan2(z * a, p * b);

    // geodetic latitude
    double y_num = z + e2p * b * std::pow(std::sin(theta),3);
    double y_den = p - e2 * a * std::pow(std::cos(theta),3);
    double phi = std::atan2(y_num,y_den);  

    // comptue hieght
    double N = a / std::sqrt(1. - e2 * std::sin(phi) * std::sin(phi));
    double h = -p / std::cos(phi) + N;

    // set output
    lat = phi;
    lon = std::atan2(y,x);
    depth = -h;

}

void Cube2SphTransformer::
transform_materials() 
{
    // mpi 
    using namespace constants;

    // check if anisotropic materials
    if(!mesh_ptr_->has_material[(int)MaterialType::SOLID]) {
        return;
    }

    auto *matel = 
        dynamic_cast<MaterialSolid*>(db_ptr_->get(MaterialType::SOLID));
    matel->SPHERICAL = true;
    if(matel->ANISOTROPY) {
        int nelmnts_el = mesh_ptr_->elem_counts[(int)MaterialType::SOLID];
        int offset = mesh_ptr_->elem_offset[(int)MaterialType::SOLID];

        // get rotation matrix for each GLL point
        for(int ielem_el = 0; ielem_el < nelmnts_el; ielem_el ++) {
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
            int ielem = offset + ielem_el;
            int inode = mesh_ptr_->conn(ielem,igll3);

            // get coordinates
            double x = mesh_ptr_->globcoord(inode,0);
            double y = mesh_ptr_->globcoord(inode,1);
            double z = mesh_ptr_->globcoord(inode,2);

            // get rotation matrix (row-major: R(i,j) = R[i*3+j])
            double radi,theta,phi;
            Real R[9];
            if(!ellipsoidal_mesh) {
                cart2sph(x,y,z,radi,theta,phi,false);
                theta = M_PI * 0.5 - theta;

            }
            else {
                double h;
                double f = get_ellipticity(std::sqrt(x*x + y*y + z*z) / RADIUS);
                get_geodetic_lat_lon_depth(x,y,z,f,theta,phi,h);
                theta = M_PI * 0.5 - theta;
            }

            R[0] = cos(phi) * cos(theta); R[1] = -sin(phi); R[2] = cos(phi)*sin(theta);
            R[3] = sin(phi) * cos(theta); R[4] = cos(phi);  R[5] = sin(phi)*sin(theta);
            R[6] = -sin(theta);           R[7] = 0.;        R[8] = cos(theta);

            // copy to rot_matrix host mirror
            for(int i = 0; i < NDIM; i++){
                for(int j = 0; j < NDIM; j++){
                    matel -> rot_matrix(ielem_el,i*NDIM+j,igll3) = R[i*3+j];
                }
            }
        }}
    }
}

void Cube2SphTransformer::
transform_pml() 
{
    // mpi 
    using namespace constants;

#ifndef WSEM_USE_CURVSYS
    return;
#endif

    // check if pml enabled
    if(!mesh_ptr_->ENABLE_PML) {
        return;
    }

    auto knots = libgll::knots;

    // set zero for Rsum
    // std::fill(db_ptr_->Rsum.data_handle(),
    //           db_ptr_->Rsum.data_handle() + db_ptr_->Rsum.size(), 0.0);
    for(int ielem_pml = 0; ielem_pml < mesh_ptr_->nelmnts_abs; ielem_pml ++){
        int ielem = mesh_ptr_->abs_map[ielem_pml];

        // compute jacobians for original and new
        std::array<double,NDIM> gll_loc, loc_orig;
        std::array<double,NDIM> loc_new;
        // 3x3 jacobians, row-major: J(i,j) = J[i*3+j]
        double jaco_orig[9],jaco_new[9];
        double detj_orig, detj_new;

        for(int iz = 0; iz < NGLL; iz ++){
        for(int iy = 0; iy < NGLL; iy ++){
        for(int ix = 0; ix < NGLL; ix ++){
            int igll3 = ix + iy * NGLL + iz * NGLLSF;
            gll_loc = std::array<double,NDIM>{knots[ix],knots[iy],knots[iz]};
        
            // compute jacobians. NOTE: compute_jacobian_one_element returns the
            // INVERSE jacobian (jinv = d(gll_coord)/d(coord)), not the forward one.
            // original jaco_orig(i,j) = d(gll_coord_i)/d(orig_coord_j)  (= A^{-1}, A=d x^o/d xi)
            compute_jacobian_one_element(
                &skelcoord_orig(ielem,0,0),
                gll_loc.data(),
                loc_orig.data(),
                jaco_orig,
                detj_orig
            );

            // new jaco_new(i,j) = d(gll_coord_i)/d(new_coord_j)  (= B^{-1}, B=d x^n/d xi)
            compute_jacobian_one_element(
                &mesh_ptr_->skelcoord(ielem,0,0),
                gll_loc.data(),
                loc_new.data(),
                jaco_new,
                detj_new
            );

            // Build the deformation gradient F = d(new_coord)/d(orig_coord) and its
            // transpose. Inverting jaco_new recovers the forward jacobian B (jaco_new
            // is already B^{-1}); jaco_orig is used directly since it is already A^{-1}.
            // Thus jaco_prod = B * A^{-1} = B A^{-1} = F, and rtrans = F^T with
            // rtrans(i,j) = d(new_coord_j)/d(orig_coord_i). rtransinv = F^{-T}.
            // (jaco_fwd_new is B, the forward jacobian of the new mesh.)
            double jaco_fwd_new[9], jaco_prod[9];
            mat3_inverse(jaco_new, jaco_fwd_new);
            mat3_mul(jaco_fwd_new, jaco_orig, jaco_prod);
            double rtrans[9], rtransinv[9];
            mat3_transpose(jaco_prod, rtrans);
            mat3_inverse(rtrans, rtransinv);
    
            // some coefs (pml coefficients are stored as (elem,dim,gll))
            std::array<double,NDIM> cf1 = { //  1 / kappa_i
                db_ptr_->Rsum(ielem_pml,0,igll3),
                db_ptr_->Rsum(ielem_pml,1,igll3),
                db_ptr_->Rsum(ielem_pml,2,igll3)
            };
            std::array<double,NDIM> cf2 = { // (alpha_i - beta_i) / kappa_i
                db_ptr_->Rtrans(ielem_pml,0,igll3),
                db_ptr_->Rtrans(ielem_pml,1,igll3),
                db_ptr_->Rtrans(ielem_pml,2,igll3)
            };

            // compute Rtrans Rsum
            for(int i = 0; i < NDIM; i ++) {
            for(int j = 0; j < NDIM; j ++) {
                double s{};
                for(int k = 0; k < NDIM; k ++) {
                    // (mode=k, tensor_row=i, deriv_col=j), matching Rsum's own
                    // (tensor,deriv) flattening below and how elastic/acoustic PML
                    // kernels index both arrays.
                    int idx = (k * NDIM + i) * NDIM + j;
                    db_ptr_->Rtrans(ielem_pml,idx,igll3) = rtransinv[i*3+k] * rtrans[k*3+j] * cf2[k];
                    s += rtransinv[i*3+k] * rtrans[k*3+j] * cf1[k];
                }
                db_ptr_->Rsum(ielem_pml,i*NDIM+j,igll3) = s;
            }}

            #undef ALPHA
            #undef BETA
            #undef KAPPA
            #undef CF1
            #undef CF2
        
        }}}

    }

}

} // namespace WaveSem3D