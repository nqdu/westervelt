#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "database/database.hpp"
#include "database/aniso_model.hpp"
#include "share/quadrature/libgll.hpp"
#include "database/attenuation_table.hpp"
#include "database/radial_profile.hpp"
#include "database/model_source.hpp"

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <limits>
#include <fmt/base.h>
#include <cmath>

namespace WaveSem3D {

/**
 * @brief do trilinear interpolation for a specific point, https://en.wikipedia.org/wiki/Trilinear_interpolation
 * 
 * @param param parameter, shape(nz,ny,nx) 
 * @param cordx/y/z coordinates on each direction, shape(nx/y/z)
 * @param x,y,z interpolated points
 * @return Real out interpolated parameters
 */
static double
trilinear_interp(
    const double *param_in,const double *cordx,
    const double *cordy,const double *cordz,
    int nx,int ny,int nz,double x,double y,double z)
{
    int iz,iy,ix;
    auto idx = [nx, ny](int iz0, int iy0, int ix0) {
        return (iz0 * ny + iy0) * nx + ix0;
    };
    double xmin = cordx[0], ymin = cordy[0], zmin = cordz[0];
    double dx = (cordx[1] - cordx[0]), dy = (cordy[1] - cordy[0]);
    double dz = (cordz[1] - cordz[0]);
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
    double tx,ty,tz;
    tx = (x - cordx[ix]) / dx; 
    ty = (y - cordy[iy]) / dy;
    tz = (z - cordz[iz]) / dz;

    // interpolating
    double c00 = param_in[idx(iz,iy,ix)] * (1 - tx) + param_in[idx(iz,iy,ix+1)] * tx;
    double c01 = param_in[idx(iz+1,iy,ix)] * (1 - tx) + param_in[idx(iz+1,iy,ix+1)] * tx;
    double c10 = param_in[idx(iz,iy+1,ix)] * (1 - tx) + param_in[idx(iz,iy+1,ix+1)] * tx;
    double c11 = param_in[idx(iz+1,iy+1,ix)] * (1 - tx) + param_in[idx(iz+1,iy+1,ix+1)] * tx;
    double c0 = c00 * (1- ty) + c10 * ty;
    double c1 = c01 * (1- ty) + c11 * ty;

    double out  = c0 *(1 - tz) + c1 * tz;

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
static double
set_params(double a,double amin,double amax )
{
    double aout = a;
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
read_tomo_header(
    const ModelSource &src, double scale_length,
    double &xmin,double &xmax,
        double &ymin,double &ymax,
        double &zmin,double &zmax,int &nx,
        int &ny,int &nz,int &has_q
)
{
    int myrank = mpi::rank();
    int dummy;

    // read meta data
    if(myrank == 0){
        auto infile = src.open();
        if(!infile) {
            fmt::print("cannot open {}\n",src.label());
            mpi::abort();
        }
        *infile >> xmin >> xmax >> ymin >> ymax >> zmin >> zmax;
        *infile >> nx >> ny >> nz;
        *infile >> dummy >> has_q;

        // print info. An inline model's box is synthetic (see ModelSource), so
        // dumping it would only mislead; the properties themselves were already
        // echoed by the caller.
        if(!src.inlined) {
            fmt::print("file header info:\n");
            fmt::print("    nx = {}, ny = {}, nz = {}, has_q = {}\n",nx,ny,nz,has_q);
            fmt::print("    xmin = {}, xmax = {}, ymin = {}, ymax = {}, zmin = {}, zmax = {}\n",xmin,xmax,ymin,ymax,zmin,zmax);
            fmt::print("");
        }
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
read_model_tomo(const ModelSource &src,int npars,int size,
                double* model)
{
    int myrank = mpi::rank();
    if(myrank == 0) {
        auto infile = src.open();
        if(!infile) {
            fmt::print("cannot open {}\n",src.label());
            mpi::abort();
        }

        // skip top 3 lines
        std::string line;
        for(int i = 0; i < 3; i++){
            std::getline(*infile,line);
        }

        float x0,y0,z0;
        for(int idx = 0; idx < size; idx ++){
            *infile >> x0 >> y0 >> z0;
            for(int j = 0; j < npars; j ++) {
                *infile >> model[j * size + idx];
            }
        }
    }

    // bcast to all procs
    mpi::bcast(model,size*npars,0);
}

/**
 * @brief number of properties (columns minus x y z) on the first data row
 *
 * read_model_tomo() reads a fixed count per point and never checks the stream, so
 * the layout of a file whose column count is not fixed by its header -- the
 * acoustic model's optional "alpha0 beta" pair -- has to be read off a row.
 * Rank 0 reads, everyone gets the answer.
 */
static int
count_row_props(const ModelSource &src)
{
    int nprops = 0;
    if(mpi::rank() == 0) {
        auto infile = src.open();
        if(!infile) {
            fmt::print("cannot open {}\n",src.label());
            mpi::abort();
        }
        std::string line;
        for(int i = 0; i < 3; i++){
            std::getline(*infile,line);
        }
        while(std::getline(*infile,line)) {
            if(line.find_first_not_of(" \t\r") != std::string::npos) break;
        }
        std::istringstream row(line);
        int ncols = 0;
        for(double v; row >> v; ) ncols ++;
        nprops = ncols - 3;
    }
    mpi::bcast(&nprops, 1, 0);
    return nprops;
}

/**
 * @brief read acoustic tomography model and interpolate over specific elements
 *
 * Per point: rho vp [Qk if has_q] [alpha0 beta]. The trailing pair is optional
 * (see ModelSource): beta is read whenever it is there, alpha0 only feeds the power
 * law, which requires it. Without the pair beta = 0 (linear) and alpha0 = 0.
 * 
 * @param tomo_file path to tomography model
 * @param mesh Mesh class
 * @param interp_this_elem if true, interpolate on this element 
 */
static void 
interp_acoustic_model(const ModelSource &tomo_file,
                      const Mesh &mesh,
                      MaterialFluid &mat,
                      const bool * interp_this_elem)
{
    double xmin,xmax,ymin,ymax,zmin,zmax;
    int nx,ny,nz,has_q;

    // read meta data and compute coordinate system
    read_tomo_header(tomo_file,mesh.SCALE_LENGTH,xmin,xmax,ymin,ymax,zmin,zmax,nx,ny,nz,has_q);
    
    // compute coordinates
    std::vector<double> cordx(nx),cordy(ny),cordz(nz);
    for(int ix = 0; ix < nx; ix++) cordx[ix] = xmin + (xmax - xmin) /(nx-1) * ix;
    for(int iy = 0; iy < ny; iy++) cordy[iy] = ymin + (ymax - ymin) /(ny-1) * iy;
    for(int iz = 0; iz < nz; iz++) cordz[iz] = zmin + (zmax - zmin) /(nz-1) * iz;

    // optional alpha0/beta pair: legal counts are the header's own, or two more
    const int nprops_row = count_row_props(tomo_file);
    bool has_extra = false;
    if(!ModelSource::accepts_nprops(0, has_q, nprops_row, has_extra)) {
        throw std::runtime_error(
            "interp_acoustic_model error: " + tomo_file.label() + " has " +
            std::to_string(nprops_row) + " properties per point, but an acoustic model "
            "with tag_att = " + std::to_string(has_q) + " carries " +
            ModelSource::layout_hint(0, has_q) + "."
        );
    }
    const bool power_law = mat.ATTENUATION && mat.att_model == FluidAttModel::POWER_LAW;
    if(power_law && !has_extra) {
        throw std::runtime_error(
            "interp_acoustic_model error: materials.attenuation.fluid.model is power_law, "
            "but " + tomo_file.label() + " has no alpha0 column. A power-law fluid model "
            "is rho vp Qk alpha0 beta (Qk is not used by the power law; beta = 0 is linear)."
        );
    }
    if(has_extra && !power_law && mpi::rank() == 0) {
        fmt::print("interp_acoustic_model info: {} carries alpha0, which is used only by "
                   "materials.attenuation.fluid.model: power_law; ignored here\n",
                   tomo_file.label());
    }
    
    // allocate space for tomo model
    int size = nz * ny * nx;
    int npars = 2;
    if(has_q) npars += 1;
    const int ipar_alpha0 = npars;
    const int ipar_beta = npars + 1;
    if(has_extra) npars += ModelSource::FLUID_EXTRA_NPROPS;
    std::vector<double> model(npars*size);
    read_model_tomo(tomo_file,npars,size,model.data());

    // get min and max params
    auto row_minmax = [&](int row, double &vmin, double &vmax) {
        vmin = std::numeric_limits<double>::infinity();
        vmax = -std::numeric_limits<double>::infinity();
        for(int idx = 0; idx < size; idx ++) {
            double v = model[row * size + idx];
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
    };

    double vp_min, vp_max;
    double rho_min, rho_max;
    row_minmax(1, vp_min, vp_max);
    row_minmax(0, rho_min, rho_max);
    double Qk_min= 9999.,Qk_max = 9999.;
    if(has_q && mat.ATTENUATION){
        // row 2, not 3: the fluid file is (rho, vp, Qk) so npars = 2 + has_q.
        // Row 3 is the SOLID layout (rho, vp, vs, Qk, Qm) and reads one row past
        // the end of model, whose garbage then clamps Qk through set_params below.
        row_minmax(2, Qk_min, Qk_max);
    }
    double a0_min = 0., a0_max = 0., beta_min = 0., beta_max = 0.;
    if(has_extra) {
        row_minmax(ipar_alpha0, a0_min, a0_max);
        row_minmax(ipar_beta, beta_min, beta_max);
    }

    // now loop each element 
    const int offset = mesh.elem_offset[static_cast<int>(MaterialType::FLUID)];
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        if(interp_this_elem[ielem] == false) continue;
        int ispec_ac = ielem - offset;
        for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
            int inode = mesh.conn(ielem,igll3);
            Real x = mesh.globcoord(inode,0), y = mesh.globcoord(inode,1);
            Real z = mesh.globcoord(inode,2);
            // interp
            double vp,rho;
            rho = trilinear_interp(
                model.data() + 0 * size,
                cordx.data(),cordy.data(),cordz.data(),
                nx,ny,nz,
                x,y,z
            );
            vp = trilinear_interp(
                model.data() + 1 * size,
                cordx.data(),cordy.data(),cordz.data(),
                nx,ny,nz,
                x,y,z
            );
            rho = set_params(rho,rho_min,rho_max);
            vp = set_params(vp,vp_min,vp_max);
            mat.xrho(ispec_ac,igll3) = rho;
            mat.xkappa(ispec_ac,igll3) = vp * vp * rho;

            if(has_q){
                double Qk;
                Qk = trilinear_interp(model.data() + 2 * size,cordx.data(),cordy.data(),cordz.data(),nx,ny,nz,x,y,z); 
                Qk = set_params(Qk,Qk_min,Qk_max);
                mat.xQkinv(ispec_ac,igll3) = 1.0 / Qk; 
            }
            else{
                if(mat.ATTENUATION) {
                    mat.xQkinv(ispec_ac,igll3) = 1.0 / 9999.; 
                }
            }

            if(has_extra) {
                auto interp_row = [&](int row, double vmin, double vmax) {
                    const double v = trilinear_interp(model.data() + row * size,
                        cordx.data(),cordy.data(),cordz.data(),nx,ny,nz,x,y,z);
                    return set_params(v, vmin, vmax);
                };
                if(power_law) {
                    mat.xalpha0(ispec_ac,igll3) = interp_row(ipar_alpha0, a0_min, a0_max);
                }
                mat.xbeta(ispec_ac,igll3) = interp_row(ipar_beta, beta_min, beta_max);
            }
        }
    }
}

/**
 * @brief read a heat tomography model and interpolate over specific elements
 *
 * File layout, given by the domain entry's `heat` key as either a tomography
 * file or an inline property string:
 *
 *     xmin xmax ymin ymax zmin zmax
 *     nx ny nz
 *     3  aniso_k                     <- tag 3 = heat, aniso_k = 0/1
 *     x y z  rhocv  k         alpha  (aniso_k = 0)
 *     x y z  rhocv  kx ky kz  alpha  (aniso_k = 1)
 *
 * rhocv is the volumetric heat capacity rho*cv (J/m^3/K) given directly rather
 * than as rho and cv separately: when heat is used as a smoothing operator it is
 * a fictitious weight (rhocv = 1, k = sigma^2/2 gives a Gaussian of width sigma),
 * not a physical density, so inheriting the mechanical rho would be wrong.
 *
 * alpha is the linear thermal expansion coefficient (1/K), the alpha of the
 * thermoelastic coupling gamma = 3*kappa*alpha of heat.pdf (5). It comes LAST so
 * its column does not move when aniso_k switches the conductivity between one
 * and three columns. A pure heat or smoothing run never reads it, but the column
 * is still required: one layout per aniso_k, and a file that silently lost it
 * would otherwise become a TASI run with no coupling.
 *
 * Heat arrays span every element, so they are indexed by the global local
 * element id with no material offset.
 *
 * @param tomo_file path to the heat tomography model
 * @param mesh Mesh class
 * @param mat heat material to fill
 * @param interp_this_elem if true, interpolate on this element
 */
static void
interp_heat_model(const ModelSource &tomo_file,
                  const Mesh &mesh,
                  MaterialHeat &mat,
                  const bool * interp_this_elem)
{
    double xmin,xmax,ymin,ymax,zmin,zmax;
    int nx,ny,nz,aniso_k;

    // read meta data and compute coordinate system
    read_tomo_header(tomo_file,mesh.SCALE_LENGTH,xmin,xmax,ymin,ymax,zmin,zmax,nx,ny,nz,aniso_k);

    // compute coordinates
    std::vector<double> cordx(nx),cordy(ny),cordz(nz);
    for(int ix = 0; ix < nx; ix++) cordx[ix] = xmin + (xmax - xmin) /(nx-1) * ix;
    for(int iy = 0; iy < ny; iy++) cordy[iy] = ymin + (ymax - ymin) /(ny-1) * iy;
    for(int iz = 0; iz < nz; iz++) cordz[iz] = zmin + (zmax - zmin) /(nz-1) * iz;

    // allocate space for tomo model: rhocv + (1 or 3) conductivity components + alpha
    const int nk = aniso_k ? 3 : 1;
    const int row_alpha = 1 + nk;
    int size = nz * ny * nx;
    int npars = 2 + nk;
    std::vector<double> model(npars*size);
    read_model_tomo(tomo_file,npars,size,model.data());

    // get min and max params, to clamp the interpolant the same way the
    // mechanical models do
    auto row_minmax = [&](int row, double &vmin, double &vmax) {
        vmin = std::numeric_limits<double>::infinity();
        vmax = -std::numeric_limits<double>::infinity();
        for(int idx = 0; idx < size; idx ++) {
            double v = model[row * size + idx];
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
    };

    double rhocv_min, rhocv_max;
    row_minmax(0, rhocv_min, rhocv_max);
    double k_min[3], k_max[3];
    for(int d = 0; d < nk; d ++) {
        row_minmax(1 + d, k_min[d], k_max[d]);
    }
    double alpha_min, alpha_max;
    row_minmax(row_alpha, alpha_min, alpha_max);

    // now loop each element
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        if(interp_this_elem[ielem] == false) continue;
        for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
            int inode = mesh.conn(ielem,igll3);
            Real x = mesh.globcoord(inode,0), y = mesh.globcoord(inode,1);
            Real z = mesh.globcoord(inode,2);

            double rhocv = trilinear_interp(
                model.data() + 0 * size,
                cordx.data(),cordy.data(),cordz.data(),
                nx,ny,nz,
                x,y,z
            );
            mat.Cvxrho(ielem,igll3) = set_params(rhocv,rhocv_min,rhocv_max);

            for(int d = 0; d < constants::NDIM; d ++) {
                // isotropic files carry one column, reused on all three axes
                const int row = aniso_k ? d : 0;
                double kd = trilinear_interp(
                    model.data() + (1 + row) * size,
                    cordx.data(),cordy.data(),cordz.data(),
                    nx,ny,nz,
                    x,y,z
                );
                mat.xkappa_T(ielem,d,igll3) = set_params(kd,k_min[row],k_max[row]);
            }

            double alpha = trilinear_interp(
                model.data() + row_alpha * size,
                cordx.data(),cordy.data(),cordz.data(),
                nx,ny,nz,
                x,y,z
            );
            mat.xalpha_T(ielem,igll3) = set_params(alpha,alpha_min,alpha_max);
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
    const ModelSource &tomo_file,
    const Mesh &mesh,
    MaterialSolid &mat,
    const bool * interp_this_elem)
{
    double xmin,xmax,ymin,ymax,zmin,zmax;
    int nx,ny,nz,has_q;

    // read meta data
    read_tomo_header(tomo_file,mesh.SCALE_LENGTH,xmin,xmax,ymin,ymax,zmin,zmax,nx,ny,nz,has_q);

    // compute coordinates
    std::vector<double> cordx(nx),cordy(ny),cordz(nz);
    for(int ix = 0; ix < nx; ix++) cordx[ix] = xmin + (xmax - xmin) /(nx-1) * ix;
    for(int iy = 0; iy < ny; iy++) cordy[iy] = ymin + (ymax - ymin) /(ny-1) * iy;
    for(int iz = 0; iz < nz; iz++) cordz[iz] = zmin + (zmax - zmin) /(nz-1) * iz;

    // allocate space for tomo model
    int npars = 3;
    if(has_q) npars += 2;
    int size = nz * ny * nx;

    // allocate and read model
    std::vector<double> model(npars*size);
    read_model_tomo(tomo_file,npars,size,model.data());

    // get min and max params
    auto row_minmax = [&](int row, double &vmin, double &vmax) {
        vmin = std::numeric_limits<double>::infinity();
        vmax = -std::numeric_limits<double>::infinity();
        for(int idx = 0; idx < size; idx ++) {
            double v = model[row * size + idx];
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
    };
    double rho_min, rho_max;
    double vp_min, vp_max;
    double vs_min, vs_max;
    row_minmax(0, rho_min, rho_max);
    row_minmax(1, vp_min, vp_max);
    row_minmax(2, vs_min, vs_max);
    double Qk_min= 9999.,Qk_max = 9999.;
    double Qm_min= 9999.,Qm_max = 9999.;
    if(has_q && mat.ATTENUATION){
        row_minmax(3, Qk_min, Qk_max);
        row_minmax(4, Qm_min, Qm_max);
    }
    
    // now loop each element 
    const int offset = mesh.elem_offset[static_cast<int>(MaterialType::SOLID)];
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        if(interp_this_elem[ielem] == false) continue;
        int ispec_el =  ielem - offset;
        for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
            int inode = mesh.conn(ielem,igll3);
            double x = mesh.globcoord(inode,0), y = mesh.globcoord(inode,1);
            double z = mesh.globcoord(inode,2);

            // interp
            double rho = trilinear_interp(
                model.data() + 0 * size,
                cordx.data(),cordy.data(),cordz.data(),
                nx,ny,nz,x,y,z
            );
            double vp = trilinear_interp(
                model.data() + 1 * size,
                cordx.data(),cordy.data(),cordz.data(),
                nx,ny,nz,x,y,z
            );
            double vs = trilinear_interp(
                model.data() + 2 * size,
                cordx.data(),cordy.data(),cordz.data(),
                nx,ny,nz,x,y,z
            );
            rho = set_params(rho,rho_min,rho_max);
            vp = set_params(vp,vp_min,vp_max);
            vs = set_params(vs,vs_min,vs_max);
            mat.xrho(ispec_el,igll3) = rho;

            if(mat.ANISOTROPY) {
                double mu = vs * vs * rho;
                double kappa = vp * vp * rho - 4.0 / 3.0 * mu;
                Real c21[21];
                voigt_model(c21,kappa,mu,false);

                // set cij model
                for(int i = 0; i < 21; i ++) {
                    mat.xcij(ispec_el,i,igll3) = c21[i];
                }
            }
            else {
                mat.xmu(ispec_el,igll3) = vs * vs * rho;
                mat.xkappa(ispec_el,igll3) = vp * vp * rho - 4.0 / 3 * mat.xmu(ispec_el,igll3);
            }

            if(has_q){
                Real Qk,Qm;
                Qk = trilinear_interp(
                    model.data() + 3 * size,
                    cordx.data(),cordy.data(),cordz.data(),
                    nx,ny,nz,x,y,z
                ); 
                Qm = trilinear_interp(
                    model.data() + 4 * size,
                    cordx.data(),cordy.data(),cordz.data(),
                    nx,ny,nz,x,y,z
                );
                Qk = set_params(Qk,Qk_min,Qk_max);
                Qm = set_params(Qm,Qm_min,Qm_max);
                mat.xQkinv(ispec_el,igll3) = 1.0 / Qk; 
                mat.xQminv(ispec_el,igll3) = 1.0 / Qm;
            }
            else{
                if(mat.ATTENUATION) {
                    mat.xQkinv(ispec_el,igll3) = 1.0 / 9999.;
                    mat.xQminv(ispec_el,igll3) = 1.0 / 9999.;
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
    const ModelSource &tomo_file,
    const Mesh &mesh,
    MaterialSolid &mat,
    const bool * interp_this_elem)
{
    double xmin,xmax,ymin,ymax,zmin,zmax; 
    int nx,ny,nz,has_q;

    // read meta data
    read_tomo_header(tomo_file,mesh.SCALE_LENGTH,xmin,xmax,ymin,ymax,zmin,zmax,nx,ny,nz,has_q);

    // compute coordinates
    std::vector<double> cordx(nx),cordy(ny),cordz(nz);
    for(int ix = 0; ix < nx; ix++) cordx[ix] = xmin + (xmax - xmin) /(nx-1) * ix;
    for(int iy = 0; iy < ny; iy++) cordy[iy] = ymin + (ymax - ymin) /(ny-1) * iy;
    for(int iz = 0; iz < nz; iz++) cordz[iz] = zmin + (zmax - zmin) /(nz-1) * iz;

    // allocate space for tomo model
    int npars = 22;
    if(has_q) npars += 2;
    int size = nz * ny * nx;

    // allocate and read model
    std::vector<double> model(npars*size);
    read_model_tomo(tomo_file,npars,size,model.data());

    // model limit. read_model_tomo stores parameter-major, model[ipar*size + idx],
    // the same layout interp_iso_model's row_minmax walks -- NOT interleaved per
    // grid point, which would mix distinct parameters into one min/max pair and
    // hand set_params clamp bounds spanning e.g. rho together with c11 and c22.
    std::vector<double> limit_vec(npars*2);
    auto limit = View(limit_vec.data(),npars,2);
    for(int i = 0; i < npars; i ++) {
        double vmin = std::numeric_limits<double>::infinity();
        double vmax = -std::numeric_limits<double>::infinity();
        for(int idx = 0; idx < size; idx ++) {
            double v = model[i * size + idx];
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
        }
        limit(i,0) = vmin;
        limit(i,1) = vmax;
    }
    
    // now loop each element
    Real c21[21]; 
    const int offset = mesh.elem_offset[static_cast<int>(MaterialType::SOLID)];
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        if(interp_this_elem[ielem] == false) continue;
        int ispec_el = ielem - offset;
        for(int igll3 = 0; igll3 < constants::NGLLEM; igll3 ++){
            int inode = mesh.conn(ielem,igll3);
            double x = mesh.globcoord(inode,0), y = mesh.globcoord(inode,1);
            double z = mesh.globcoord(inode,2);

            // interp rho 
            double rho = trilinear_interp(
                model.data() + 0 * size,
                cordx.data(),cordy.data(),cordz.data(),
                nx,ny,nz,x,y,z
            );
            rho = set_params(rho,limit(0,0),limit(0,1));
            mat.xrho(ispec_el,igll3) = rho;

            // c21
            for(int i = 0; i < 21; i ++) {
                c21[i] = trilinear_interp(
                    model.data() + (i+1) * size,
                    cordx.data(),cordy.data(),cordz.data(),
                    nx,ny,nz,x,y,z
                );
                c21[i] = set_params(c21[i],limit(i+1,0),limit(i+1,1));

                mat.xcij(ispec_el,i,igll3) = c21[i];
            }
            
            if(has_q){
                Real Qk,Qm;
                Qk = trilinear_interp(
                    model.data() + 22 * size,
                    cordx.data(),cordy.data(),cordz.data(),
                    nx,ny,nz,x,y,z
                ); 
                Qm = trilinear_interp(
                    model.data() + 23 * size,
                    cordx.data(),cordy.data(),cordz.data(),
                    nx,ny,nz,x,y,z
                );
                Qk = set_params(Qk,limit(22,0),limit(22,1));
                Qm = set_params(Qm,limit(23,0),limit(23,1));
                mat.xQkinv(ispec_el,igll3) = 1.0 / Qk; 
                mat.xQminv(ispec_el,igll3) = 1.0 / Qm;
            }
            else{
                if(mat.ATTENUATION) {
                    mat.xQkinv(ispec_el,igll3) = 1.0 / 9999.;
                    mat.xQminv(ispec_el,igll3) = 1.0 / 9999.;
                }
            }
        }
    }
}

/**
 * @brief absorption band to fall back on when the config gives no freq_range
 *
 * Anchored at the shortest period the mesh resolves and widened downwards by as
 * many decades as nsls mechanisms can cover at a useful accuracy.
 */
static void
default_att_band(double min_period,int nsls,Real &fmin,Real &fmax)
{
    const double theta[5] = {0.0, 0.75, 1.75, 2.25, 2.85};
    const double decades = (nsls <= 5) ? theta[nsls - 1]
                                       : theta[4] + 0.7 * (nsls - 5);

    min_period *= 0.99;
    fmax = static_cast<Real>(1.0 / min_period);
    fmin = static_cast<Real>(fmax / std::pow(10.0, decades));
}

/**
 * @brief fit the reference SLS model of every attenuating material
 *
 * Each material is fitted over its own band (fmin_att, fmax_att) with its own
 * number of mechanisms, so solid and fluid may end up with different models.
 * Materials left without a band fall back to one derived from the mesh.
 *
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
    std::vector<Real> vp_mesh(mesh.nelmnts*NGLLEM);
    this -> assemble_global_property(
        "vp",
        mesh,
        vp_mesh.data()
    );

    // find global min
    Real vpmin = std::numeric_limits<Real>::infinity();
    for(size_t i = 0; i < vp_mesh.size(); i ++) {
        vpmin = std::min(vpmin, vp_mesh[i]);
    }
    Real vpmin_glob = vpmin;
    mpi::allreduce(&vpmin,&vpmin_glob,1,MPI_MIN);
    vpmin = vpmin_glob;

    // rescale vpmin
    Real scale_vp = std::sqrt(SCALE_MODULUS / SCALE_RHO);
    vpmin = vpmin * scale_vp;

    // get min/max resolved period
    using libgll::knots;
    float percent = (knots[1] - knots[0]) / 2.0;
    dmax = dmax / percent / NGLL * mesh.SCALE_LENGTH;
    Real min_period = dmax / vpmin * 5;

    this -> for_each_att_material(
        [&](auto &mat) {
            if(!(mat.fmin_att > 0) || !(mat.fmax_att >= mat.fmin_att)) {
                default_att_band(min_period, mat.nsls_att,
                                 mat.fmin_att, mat.fmax_att);
            }
            get_sls_ref_model(mat.fmin_att, mat.fmax_att, mat.nsls_att,
                              mat.tau_ref_sls.data(), mat.w_sls.data());
        }
    );
}

/**
 * @brief create attenuation arrays for all materials in the database, based on the reference SLS model each one holds
 */
void MaterialDatabase::
create_attenuation_arrays()
{
    for(int mat_id = 0; mat_id < NMAT_MAX; mat_id ++){
        if(map_[mat_id] == nullptr) continue;
        if(mat_id == static_cast<int>(MaterialType::SOLID) ){
            auto mat_elastic = dynamic_cast<MaterialSolid*>(map_[mat_id].get());
            if(mat_elastic -> ATTENUATION){
                mat_elastic -> compute_att_model();
            }
        }
        else if(mat_id == static_cast<int>(MaterialType::FLUID) ){
            auto mat_fluid = dynamic_cast<MaterialFluid*>(map_[mat_id].get());
            if(mat_fluid -> ATTENUATION){
                mat_fluid -> compute_att_model();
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
    const ModelSource &filename,
    const bool* interp_me,
    int intp_flag
)
{
    int myrank = mpi::rank();
    if(myrank == 0){
        if(filename.inlined) {
            fmt::print("\nsetting constant material properties: {} ...\n",filename.spec);
        }
        else {
            fmt::print("\ninterpolating material parameters from file: {} ...\n",filename.path);
        }
    }

    if(intp_flag == 0) { // acoustic
        interp_acoustic_model(
            filename,
            mesh,
            *static_cast<MaterialFluid*>(get(MaterialType::FLUID)),
            interp_me
        );
    }
    else if(intp_flag == 1) { // isotropic elastic
        interp_iso_model(
            filename,
            mesh,
            *static_cast<MaterialSolid*>(get(MaterialType::SOLID)),
            interp_me
        );
    }
    else if(intp_flag == 2) { // anisotropic elastic
        auto mat = static_cast<MaterialSolid*>(get(MaterialType::SOLID));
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

/**
 * @brief interpolate one region's heat properties from its `heat` entry
 * @param mesh Mesh class
 * @param filename heat model source: a tomography file or an inline constant
 * @param interp_me shape(nelmnts), if true, interpolate on this element
 */
void MaterialDatabase::
interp_heat_from_external_file(
    const Mesh &mesh,
    const ModelSource &filename,
    const bool* interp_me
)
{
    if(heat_ == nullptr) {
        throw std::runtime_error(
            "MaterialDatabase::interp_heat_from_external_file error: no heat material"
        );
    }

    if(mpi::rank() == 0){
        if(filename.inlined) {
            fmt::print("\nsetting constant heat properties: {} ...\n",filename.spec);
        }
        else {
            fmt::print("\ninterpolating heat properties from file: {} ...\n",filename.path);
        }
    }

    interp_heat_model(filename, mesh, *heat_, interp_me);
}

/**
 * @brief Interpolate a 1-D radial profile onto elements, in radius.
 *
 * File format: one row per sample, whitespace separated "r rho vp vs" or
 * "r rho vp vs Qkappa Qmu", radii increasing (comments '#' and blank lines
 * ignored); see RadialProfile for discontinuities. Ignoring r, the model is
 * isotropic: SOLID gets mu = rho vs^2 and kappa = rho vp^2 - 4/3 mu, FLUID gets
 * kappa = rho vp^2 (vs is read but ignored). Values outside the tabulated radius
 * range are clamped to the nearest sample. Radii are physical; the mesh
 * globcoord is nondimensional, so it is converted with mesh.SCALE_LENGTH.
 */
void MaterialDatabase::
interp_radial_from_file(
    const Mesh &mesh,
    const ModelSource &src,
    const bool* interp_me,
    int physics_type)
{
    using namespace constants;
    const int myrank = mpi::rank();

    // read the profile on rank 0, then broadcast
    RadialProfile prof;
    int n = 0, has_q = 0;
    if(myrank == 0) {
        std::ifstream fio(src.path);
        if(!fio.is_open()) {
            throw std::runtime_error("interp_radial_from_file: cannot open " + src.path);
        }
        prof.read(fio, src.path);
        n = prof.size();
        has_q = prof.has_q ? 1 : 0;
        fmt::print("\ninterpolating 1-D radial model: {} ({} samples, r = {:.1f} .. {:.1f}{})\n",
                   src.path, n, prof.r.front(), prof.r.back(),
                   has_q ? ", with Qkappa Qmu" : "");
    }
    mpi::bcast(&n, 1, 0);
    mpi::bcast(&has_q, 1, 0);
    prof.has_q = (has_q != 0);
    for(auto *v : {&prof.r, &prof.rho, &prof.vp, &prof.vs}) {
        v->resize(n);
        mpi::bcast(v->data(), n, 0);
    }
    if(prof.has_q) {
        for(auto *v : {&prof.qkappa, &prof.qmu}) {
            v->resize(n);
            mpi::bcast(v->data(), n, 0);
        }
    }

    auto radius = [&](int ielem, int q) -> double {
        const int inode = mesh.conn(ielem, q);
        const double x = mesh.globcoord(inode,0);
        const double y = mesh.globcoord(inode,1);
        const double z = mesh.globcoord(inode,2);
        return mesh.SCALE_LENGTH * std::sqrt(x*x + y*y + z*z);
    };

    // a radial profile has no alpha0 column, so it cannot describe a power-law fluid
    if(physics_type == static_cast<int>(MaterialType::FLUID)) {
        const auto *mat = static_cast<const MaterialFluid*>(get(MaterialType::FLUID));
        if(mat->ATTENUATION && mat->att_model == FluidAttModel::POWER_LAW) {
            throw std::runtime_error(
                "interp_radial_from_file error: " + src.path + " is a 1-D radial profile "
                "(r rho vp vs [Qk Qmu]), which has no alpha0 column, but "
                "materials.attenuation.fluid.model is power_law. Give the fluid as a "
                "tomography file or property string with alpha0 and beta columns.");
        }
    }

    // Q of a point the profile says nothing about, as for the other sources
    const double Q_NONE = 9999.;

    const int offset = mesh.elem_offset[physics_type];
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
        if(interp_me[ielem] == false) continue;
        const int il = ielem - offset;

        // radial range of the element, from its corners; see RadialProfile
        double rmin = std::numeric_limits<double>::max(), rmax = 0.;
        for(int iz = 0; iz < NGLLZ; iz += NGLLZ - 1) {
        for(int iy = 0; iy < NGLLY; iy += NGLLY - 1) {
        for(int ix = 0; ix < NGLLX; ix += NGLLX - 1) {
            const double rc = radius(ielem, iz * NGLLY * NGLLX + iy * NGLLX + ix);
            rmin = std::min(rmin, rc);
            rmax = std::max(rmax, rc);
        }}}

        for(int q = 0; q < NGLLEM; q ++) {
            // the corner clamp only where it picks the side of a discontinuity,
            // so a node shared inside a smooth layer gets one value
            const double r = prof.element_radius(radius(ielem, q), rmin, rmax);

            const double d = prof.interp(prof.rho, r);
            const double p = prof.interp(prof.vp, r);
            const double s = prof.interp(prof.vs, r);
            const double Qk = prof.has_q ? prof.interp(prof.qkappa, r) : Q_NONE;
            const double Qm = prof.has_q ? prof.interp(prof.qmu, r) : Q_NONE;

            if(physics_type == static_cast<int>(MaterialType::FLUID)) {
                auto *mat = static_cast<MaterialFluid*>(get(MaterialType::FLUID));
                mat->xrho(il,q) = d;
                mat->xkappa(il,q) = d * p * p;
                if(mat->ATTENUATION) mat->xQkinv(il,q) = 1.0 / Qk;
            }
            else if(physics_type == static_cast<int>(MaterialType::SOLID)) {
                auto *mat = static_cast<MaterialSolid*>(get(MaterialType::SOLID));
                mat->xrho(il,q) = d;
                if(mat->ATTENUATION) {
                    mat->xQkinv(il,q) = 1.0 / Qk;
                    mat->xQminv(il,q) = 1.0 / Qm;
                }
                const double dmu = d * s * s;
                const double dkappa = d * p * p - 4.0 / 3.0 * dmu;
                if(mat->ANISOTROPY) {
                    double mu = dmu, kappa = dkappa;
                    Real c21[21];
                    voigt_model(c21, kappa, mu, false);
                    for(int i = 0; i < 21; i ++) mat->xcij(il,i,q) = c21[i];
                }
                else {
                    mat->xmu(il,q) = dmu;
                    mat->xkappa(il,q) = dkappa;
                }
            }
        }
    }
}

} // namespace WaveSem3D
