#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "material/database.hpp"
#include "material/aniso_model.hpp"
#include "share/gll/libgll.hpp"
#include "material/attenuation_table.hpp"

#include <iostream>
#include <fstream>
#include <limits>
#include <fmt/core.h>

namespace WaveSem3D {

/**
 * @brief do trilinear interpolation for a specific point, https://en.wikipedia.org/wiki/Trilinear_interpolation
 * 
 * @param param parameter, shape(nz,ny,nx) 
 * @param cordx/y/z coordinates on each direction, shape(nx/y/z)
 * @param x,y,z interpolated points
 * @return Real out interpolated parameters
 */
static Real
trilinear_interp(const Real *param_in,const HostArray<Real,1> &cordx,const HostArray<Real,1> &cordy,
                const HostArray<Real,1> &cordz, Real x,Real y,Real z)
{
    int iz,iy,ix;
    int nx = cordx.size(), ny = cordy.size(),nz = cordz.size();
    auto idx = [nx, ny](int iz0, int iy0, int ix0) {
        return (iz0 * ny + iy0) * nx + ix0;
    };
    Real xmin = cordx(0), ymin = cordy(0), zmin = cordz(0);
    Real dx = (cordx(1) - cordx(0)), dy = (cordy(1) - cordy(0));
    Real dz = (cordz(1) - cordz(0));
    ix = (x - xmin) / dx;
    iy = (y - ymin) / dy;
    iz = (z - zmin) / dz;
    if(ix < 0) ix = 0; 
    if(ix > nx - 2) ix = nx - 2;
    if(iy < 0) iy = 0; 
    if(iy > ny - 2) iy = ny - 2;
    if(iz < 0) iz = 0; 
    if(iz > nz - 2) iz = nz - 2;

    // coefs
    Real tx,ty,tz;
    tx = (x - cordx(ix)) / dx; 
    ty = (y - cordy(iy)) / dy;
    tz = (z - cordz(iz)) / dz;

    // interpolating
    double c00 = param_in[idx(iz,iy,ix)] * (1 - tx) + param_in[idx(iz,iy,ix+1)] * tx;
    double c01 = param_in[idx(iz+1,iy,ix)] * (1 - tx) + param_in[idx(iz+1,iy,ix+1)] * tx;
    double c10 = param_in[idx(iz,iy+1,ix)] * (1 - tx) + param_in[idx(iz,iy+1,ix+1)] * tx;
    double c11 = param_in[idx(iz+1,iy+1,ix)] * (1 - tx) + param_in[idx(iz+1,iy+1,ix+1)] * tx;
    double c0 = c00 * (1- ty) + c10 * ty;
    double c1 = c01 * (1- ty) + c11 * ty;

    Real out  = c0 *(1 - tz) + c1 * tz;

    return out;
}

/**
 * @brief lambda function to avoid large values
 * 
 * @param a 
 * @param amin 
 * @param amax 
 * @return Real a between [amin,amax]
 */
static Real
set_params(Real a,Real amin,Real amax )
{
    Real aout = a;
    if(a < amin) aout = amin;
    if(a > amax) aout = amax;
    return aout;
}

/**
 * @brief read tomo file header
 * 
 * @param tomo_file filename 
 * @param xmin/max, ymin/max,zmin/max tomo header
 * @param nx,ny,nz # of points in each direction
 * @param has_q # has attenuation
 */
static void 
read_tomo_header(const std::string &tomo_file,Real scale_length,
                Real &xmin,Real &xmax,
                 Real &ymin,Real &ymax,Real &zmin,Real &zmax,int &nx,
                 int &ny,int &nz,int &has_q)
{
    int myrank = mpi::rank();
    int dummy;

    // read meta data
    if(myrank == 0){
        std::ifstream infile;
        infile.open(tomo_file);
        if(!infile.is_open()) {
            fmt::print("cannot open {}\n",tomo_file);
            infile.close();
            mpi::abort();
        }
        infile >> xmin >> xmax >> ymin >> ymax >> zmin >> zmax;
        infile >> nx >> ny >> nz;
        infile >> dummy >> has_q;

        // close file
        infile.close();
    }

    mpi::bcast_from_root(mpi::GLOB_COMM,xmin,xmax,ymin,
                        ymax,zmin,zmax,
                        nx,ny,nz,has_q);
    
    // scale
    xmin /= scale_length; xmax /= scale_length;
    ymin /= scale_length; ymax /= scale_length;
    zmin /= scale_length; zmax /= scale_length;
}

/**
 * @brief read model from tomo_file
 * 
 * @param tomo_file tomography file
 * @param npars # of parameters  
 * @param model model, size(npars,nx*ny*nz)
 */
static void 
read_model_tomo(const std::string &tomo_file,int npars,int size,
                float* model)
{
    int myrank = mpi::rank();
    if(myrank == 0) {
        // open file
        std::ifstream infile;
        infile.open(tomo_file);
        if(!infile.is_open()) {
            fmt::print("cannot open {}\n",tomo_file);
            infile.close();
            mpi::abort();
        }

        // skip top 3 lines
        std::string line;
        for(int i = 0; i < 3; i++){
            std::getline(infile,line);
        }

        float x0,y0,z0;
        for(int idx = 0; idx < size; idx ++){
            infile >> x0 >> y0 >> z0;
            for(int j = 0; j < npars; j ++) {
                infile >> model[j * size + idx];
            }
        }
        infile.close();
    }

    // bcast to all procs
    mpi::bcast(model,size*npars,0);
}

/**
 * @brief read acoustic tomography model and interpolate over specific elements
 * 
 * @param tomo_file path to tomography model
 * @param mesh Mesh class
 * @param interp_this_elem if true, interpolate on this element 
 */
static void 
interp_acoustic_model(const std::string &tomo_file,
                      const Mesh &mesh,
                      MaterialFluid &mat,
                      const bool * interp_this_elem)
{
    float xmin,xmax,ymin,ymax,zmin,zmax; 
    int nx,ny,nz,has_q;

    // read meta data and compute coordinate system
    read_tomo_header(tomo_file,mesh.SCALE_LENGTH,xmin,xmax,ymin,ymax,zmin,zmax,nx,ny,nz,has_q);
    
    // compute coordinates
    HostArray<Real,1> cordx("interp_acoustic_model/cordx", nx);
    HostArray<Real,1> cordy("interp_acoustic_model/cordy", ny);
    HostArray<Real,1> cordz("interp_acoustic_model/cordz", nz);
    for(int ix = 0; ix < nx; ix++) cordx(ix) = xmin + (xmax - xmin) /(nx-1) * ix;
    for(int iy = 0; iy < ny; iy++) cordy(iy) = ymin + (ymax - ymin) /(ny-1) * iy;
    for(int iz = 0; iz < nz; iz++) cordz(iz) = zmin + (zmax - zmin) /(nz-1) * iz;
    
    // allocate space for tomo model
    int size = nz * ny * nx;
    int npars = 2;
    if(has_q) npars += 1;
    HostArray<float,2> model("interp_acoustic_model/model", npars,size);
    read_model_tomo(tomo_file,npars,size,model.data());

    // get min and max params
    auto row_minmax = [&](int row, Real &vmin, Real &vmax) {
        vmin = std::numeric_limits<Real>::infinity();
        vmax = -std::numeric_limits<Real>::infinity();
        for(int idx = 0; idx < size; idx ++) {
            Real v = model(row,idx);
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
    };

    Real vp_min, vp_max;
    Real rho_min, rho_max;
    row_minmax(1, vp_min, vp_max);
    row_minmax(0, rho_min, rho_max);
    Real Qk_min= 9999.,Qk_max = 9999.;
    if(has_q && mat.ATTENUATION){
        row_minmax(3, Qk_min, Qk_max);
    }

    // now loop each element 
    const int offset = mesh.elem_offset(static_cast<int>(PhysicsType::FLUID));
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        if(interp_this_elem[ielem] == false) continue;
        int ispec_ac = ielem - offset;
        for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
            int inode = mesh.h_conn(ielem,igll3);
            Real x = mesh.globcoord(inode,0), y = mesh.globcoord(inode,1);
            Real z = mesh.globcoord(inode,2);

            // interp
            Real vp,rho;
            rho = trilinear_interp(model.data() + 0 * size,cordx,cordy,cordz,x,y,z);
            vp = trilinear_interp(model.data() + 1 * size,cordx,cordy,cordz,x,y,z);
            rho = set_params(rho,rho_min,rho_max);
            vp = set_params(vp,vp_min,vp_max);
            mat.h_xrho(ispec_ac,igll3) = rho;
            mat.h_xkappa(ispec_ac,igll3) = vp * vp * rho;

            if(has_q){
                Real Qk;
                Qk = trilinear_interp(model.data() + 2 * size,cordx,cordy,cordz,x,y,z); 
                Qk = set_params(Qk,Qk_min,Qk_max);
                mat.h_xQkinv(ispec_ac,igll3) = 1.0 / Qk; 
            }
            else{
                if(mat.ATTENUATION) {
                    mat.h_xQkinv(ispec_ac,igll3) = 1.0 / 9999.; 
                }
            }
        }
    }
}

/**
 * @brief read elastic isotropic tomography model and interpolate over specific elements
 * 
 * @param tomo_file path to tomography model
 * @param mesh Mesh class
 * @param interp_this_elem if true, interpolate on this element 
 */
static void 
interp_iso_model(
    const std::string &tomo_file,
    const Mesh &mesh,
    MaterialSolid &mat,
    const bool * interp_this_elem)
{
    float xmin,xmax,ymin,ymax,zmin,zmax; 
    int nx,ny,nz,has_q;

    // read meta data
    read_tomo_header(tomo_file,mesh.SCALE_LENGTH,xmin,xmax,ymin,ymax,zmin,zmax,nx,ny,nz,has_q);

    // compute coordinates
    HostArray<Real,1> cordx("interp_iso_model/cordx", nx);
    HostArray<Real,1> cordy("interp_iso_model/cordy", ny);
    HostArray<Real,1> cordz("interp_iso_model/cordz", nz);
    for(int ix = 0; ix < nx; ix++) cordx(ix) = xmin + (xmax - xmin) /(nx-1) * ix;
    for(int iy = 0; iy < ny; iy++) cordy(iy) = ymin + (ymax - ymin) /(ny-1) * iy;
    for(int iz = 0; iz < nz; iz++) cordz(iz) = zmin + (zmax - zmin) /(nz-1) * iz;

    // allocate space for tomo model
    int npars = 3;
    if(has_q) npars += 2;
    int size = nz * ny * nx;

    // allocate and read model
    HostArray<float,2> model("interp_iso_model/model", npars,size);
    read_model_tomo(tomo_file,npars,size,model.data());

    // get min and max params
    auto row_minmax = [&](int row, Real &vmin, Real &vmax) {
        vmin = std::numeric_limits<Real>::infinity();
        vmax = -std::numeric_limits<Real>::infinity();
        for(int idx = 0; idx < size; idx ++) {
            Real v = model(row,idx);
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
    };
    Real rho_min, rho_max;
    Real vp_min, vp_max;
    Real vs_min, vs_max;
    row_minmax(0, rho_min, rho_max);
    row_minmax(1, vp_min, vp_max);
    row_minmax(2, vs_min, vs_max);
    Real Qk_min= 9999.,Qk_max = 9999.;
    Real Qm_min= 9999.,Qm_max = 9999.;
    if(has_q && mat.ATTENUATION){
        row_minmax(3, Qk_min, Qk_max);
        row_minmax(4, Qm_min, Qm_max);
    }
    
    // now loop each element 
    const int offset = mesh.elem_offset(static_cast<int>(PhysicsType::SOLID));
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        if(interp_this_elem[ielem] == false) continue;
        int ispec_el =  ielem - offset;
        for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
            int inode = mesh.h_conn(ielem,igll3);
            Real x = mesh.globcoord(inode,0), y = mesh.globcoord(inode,1);
            Real z = mesh.globcoord(inode,2);

            // interp
            Real rho = trilinear_interp(model.data() + 0 * size,cordx,cordy,cordz,x,y,z);
            Real vp = trilinear_interp(model.data() + 1 * size,cordx,cordy,cordz,x,y,z);
            Real vs = trilinear_interp(model.data() + 2 * size,cordx,cordy,cordz,x,y,z);
            rho = set_params(rho,rho_min,rho_max);
            vp = set_params(vp,vp_min,vp_max);
            vs = set_params(vs,vs_min,vs_max);
            mat.h_xrho(ispec_el,igll3) = rho;

            if(mat.ANISOTROPY) {
                double mu = vs * vs * rho;
                double kappa = vp * vp * rho - 4.0 / 3.0 * mu;
                Real c21[21];
                voigt_model(c21,kappa,mu,false);

                // set cij model
                for(int i = 0; i < 21; i ++) {
                    mat.h_xcij(ispec_el,i,igll3) = c21[i];
                }
            }
            else {
                mat.h_xmu(ispec_el,igll3) = vs * vs * rho;
                mat.h_xkappa(ispec_el,igll3) = vp * vp * rho - 4.0 / 3 * mat.h_xmu(ispec_el,igll3);
            }

            if(has_q){
                Real Qk,Qm;
                Qk = trilinear_interp(model.data() + 3 * size,cordx,cordy,cordz,x,y,z); 
                Qm = trilinear_interp(model.data() + 4 * size,cordx,cordy,cordz,x,y,z); 
                Qk = set_params(Qk,Qk_min,Qk_max);
                Qm = set_params(Qm,Qm_min,Qm_max);
                mat.h_xQkinv(ispec_el,igll3) = 1.0 / Qk; 
                mat.h_xQminv(ispec_el,igll3) = 1.0 / Qm;
            }
            else{
                if(mat.ATTENUATION) {
                    mat.h_xQkinv(ispec_el,igll3) = 1.0 / 9999.;
                    mat.h_xQminv(ispec_el,igll3) = 1.0 / 9999.;
                }
            }
        }
    }
}

/**
 * @brief read fully anisotropic tomography model and interpolate over specific elements
 * 
 * @param tomo_file path to tomography model
 * @param mesh Mesh class
 * @param interp_this_elem if true, interpolate on this element 
 */
static void 
interp_aniso_model(
    const std::string &tomo_file,
    const Mesh &mesh,
    MaterialSolid &mat,
    const bool * interp_this_elem)
{
    float xmin,xmax,ymin,ymax,zmin,zmax; 
    int nx,ny,nz,has_q;

    // read meta data
    read_tomo_header(tomo_file,mesh.SCALE_LENGTH,xmin,xmax,ymin,ymax,zmin,zmax,nx,ny,nz,has_q);

    // compute coordinates
    HostArray<Real,1> cordx("interp_aniso_model/cordx", nx);
    HostArray<Real,1> cordy("interp_aniso_model/cordy", ny);
    HostArray<Real,1> cordz("interp_aniso_model/cordz", nz);
    for(int ix = 0; ix < nx; ix++) cordx(ix) = xmin + (xmax - xmin) /(nx-1) * ix;
    for(int iy = 0; iy < ny; iy++) cordy(iy) = ymin + (ymax - ymin) /(ny-1) * iy;
    for(int iz = 0; iz < nz; iz++) cordz(iz) = zmin + (zmax - zmin) /(nz-1) * iz;

    // allocate space for tomo model
    int npars = 22;
    if(has_q) npars += 2;
    int size = nz * ny * nx;

    // allocate and read model
    HostArray<float,2> model("interp_aniso_model/model", npars,size);
    read_model_tomo(tomo_file,npars,size,model.data());

    // model limit
    HostArray<Real,2> limit("interp_aniso_model/limit", npars,2);
    for(int i = 0; i < npars; i ++) {
        Real vmin = std::numeric_limits<Real>::infinity();
        Real vmax = -std::numeric_limits<Real>::infinity();
        for(int idx = 0; idx < size; idx ++) {
            Real v = model(i,idx);
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
        limit(i,0) = vmin;
        limit(i,1) = vmax;
    }
    
    // now loop each element
    Real c21[21]; 
    const int offset = mesh.elem_offset(static_cast<int>(PhysicsType::SOLID));
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        if(interp_this_elem[ielem] == false) continue;
        int ispec_el = ielem - offset;
        for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
            int inode = mesh.h_conn(ielem,igll3);
            Real x = mesh.globcoord(inode,0), y = mesh.globcoord(inode,1);
            Real z = mesh.globcoord(inode,2);

            // interp rho 
            Real rho = trilinear_interp(model.data() + 0 * size,cordx,cordy,cordz,x,y,z);
            rho = set_params(rho,limit(0,0),limit(0,1));
            mat.h_xrho(ispec_el,igll3) = rho;

            // c21
            for(int i = 0; i < 21; i ++) {
                c21[i] = trilinear_interp(model.data() + (i+1) * size,cordx,cordy,cordz,x,y,z);
                c21[i] = set_params(c21[i],limit(i+1,0),limit(i+1,1));

                mat.h_xcij(ispec_el,i,igll3) = c21[i];
            }
            
            if(has_q){
                Real Qk,Qm;
                Qk = trilinear_interp(model.data() + 22 * size,cordx,cordy,cordz,x,y,z); 
                Qm = trilinear_interp(model.data() + 23 * size,cordx,cordy,cordz,x,y,z); 
                Qk = set_params(Qk,limit(22,0),limit(22,1));
                Qm = set_params(Qm,limit(23,0),limit(23,1));
                mat.h_xQkinv(ispec_el,igll3) = 1.0 / Qk; 
                mat.h_xQminv(ispec_el,igll3) = 1.0 / Qm;
            }
            else{
                if(mat.ATTENUATION) {
                    mat.h_xQkinv(ispec_el,igll3) = 1.0 / 9999.;
                    mat.h_xQminv(ispec_el,igll3) = 1.0 / 9999.;
                }
            }
        }
    }
}

/**
 * @brief compute global attenuation reference model based on mesh properties
 * @param mesh Mesh class
 */
void MaterialDatabase::
compute_global_att_ref(const Mesh &mesh)
{
    using namespace constants;
    // first get mesh resolution
    Real dmax,dmin;
    mesh.check_distance(dmin,dmax);

    // get vp in the mesh
    HostArray<Real,1> vp_mesh("MaterialDatabase/vp_mesh", mesh.nelmnts*NGLLEM);
    this -> assemble_global_property(
        "vp",
        mesh,
        vp_mesh.data()
    );

    // find global min
    Real vpmin = std::numeric_limits<Real>::infinity();
    for(size_t i = 0; i < vp_mesh.size(); i ++) {
        vpmin = std::min(vpmin, vp_mesh.data()[i]);
    }
    Real vpmin_glob = vpmin;
    mpi::allreduce(&vpmin,&vpmin_glob,1,MPI_MIN);
    vpmin = vpmin_glob;

    // rescale vpmin
    Real scale_vp = std::sqrt(SCALE_MODULUS / SCALE_RHO);
    vpmin = vpmin * scale_vp;

    // get min/max resolved period
    using libgll::h_knots;
    float percent = (h_knots[1] - h_knots[0]) / 2.0;
    dmax = dmax / percent / NGLL * mesh.SCALE_LENGTH;
    Real min_period = dmax / vpmin * 5;

    // get sls ref model
    get_sls_ref_model(
        min_period,
        NSLS,
        h_tau_ref_sls.data(),
        h_w_sls.data()
    );
}

/**
 * @brief create attenuation arrays for all materials in the database, based on the global reference SLS model
 */
void MaterialDatabase::
create_attenuation_arrays()
{
    for(auto &item : map_){
        int mat_id = item.first;
        if(mat_id == static_cast<int>(PhysicsType::SOLID) ){
            auto mat_elastic = dynamic_cast<MaterialSolid*>(item.second.get());
            if(mat_elastic -> ATTENUATION){
                mat_elastic -> compute_att_model(
                    h_tau_ref_sls.data(),
                    h_w_sls.data()
                );
            }
        }
        else if(mat_id == static_cast<int>(PhysicsType::FLUID) ){
            auto mat_fluid = dynamic_cast<MaterialFluid*>(item.second.get());
            if(mat_fluid -> ATTENUATION){
                mat_fluid -> compute_att_model(
                    h_tau_ref_sls.data(),
                    h_w_sls.data()
                );
            }
        }
        else {
            // skip other materials
        }
    }
}


/**
 * @brief interpolate material parameters from an external file based on interpolation flag
 * @param mesh Mesh class
 * @param filename tomography file
 * @param interp_me shape(nelmnts), if true, interpolate on this element
 * @param intp_flag interpolation flag indicating the type of material model
 */
void MaterialDatabase::
interp_from_external_file(
    const Mesh &mesh,
    const std::string &filename,
    const bool* interp_me,
    int intp_flag
)
{
    int myrank = mpi::rank();
    if(myrank == 0){
        fmt::print("\ninterpolating material parameters from file: {} ...\n",filename);
    }

    if(intp_flag == 0) { // acoustic
        interp_acoustic_model(
            filename,
            mesh,
            *static_cast<MaterialFluid*>(get(PhysicsType::FLUID)),
            interp_me
        );
    }
    else if(intp_flag == 1) { // isotropic elastic
        interp_iso_model(
            filename,
            mesh,
            *static_cast<MaterialSolid*>(get(PhysicsType::SOLID)),
            interp_me
        );
    }
    else if(intp_flag == 2) { // anisotropic elastic
        auto mat = static_cast<MaterialSolid*>(get(PhysicsType::SOLID));
        interp_aniso_model(
            filename,
            mesh,
            *mat,
            interp_me
        );

        // create voigt average
        mat->create_voigt_average();
    }
    else {
        throw std::runtime_error("MaterialDatabase::interp_from_external_file error: unsupported intp_flag " + std::to_string(intp_flag));
    }
}

} // namespace WaveSem3D
