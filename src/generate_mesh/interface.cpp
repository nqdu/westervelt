#include "generate_mesh/MeshParams.hpp"
#include <fstream>
#include <fmt/base.h>
#include "share/io/IO.hpp"
#include "share/misc/interpolation.hpp"

namespace WaveSem3D {

/**
 * @brief Interface Class Constructor
 * 
 * @param filename file to the interface
 */
Interface::
Interface(const std::string &filename)
{
    // set type
    int myrank = mpi::rank();

    // open file to get # of lines
    if(myrank == 0){
        std::ifstream infile;
        infile.open(filename);
        if(!infile.is_open()){
            fmt::print("file {} donnot exist!\n",filename);
            exit(0);
        }
        IO::read_file_param(infile,xmin,xmax,ymin,ymax);
        IO::read_file_param(infile,nx,ny);
        infile.close();
    }
    mpi::bcast_from_root(mpi::GLOB_COMM,nx,ny,xmin,xmax,ymin,ymax);

    // resize control points
    xctrol.resize(nx);
    yctrol.resize(ny);
    zctrol.resize(nx*ny);

    // read control points
    if(myrank == 0){
        std::ifstream infile;
        std::string line;
        infile.open(filename);
        for(int i = 0; i < 2 ;i++){
            getline(infile,line);
        }
        float z;
        for(int iy = 0; iy < ny; iy++){
            yctrol[iy] = ymin + (ymax - ymin) / (ny-1) * iy;
            for(int ix = 0; ix < nx; ix++){
                xctrol[ix] = xmin + (xmax - xmin) / (nx - 1) * ix;
                infile >> z;
                zctrol[iy*nx + ix] = z;
            }
        }
        infile.close();

    }
    mpi::bcast(xctrol.data(),nx,0);
    mpi::bcast(yctrol.data(),ny,0);
    mpi::bcast(zctrol.data(),nx*ny,0);
}

void Interface:: 
set_boundary(double XMIN,double XMAX,double YMIN, double YMAX,int NX,int NY)
{
    xmin = XMIN; xmax = XMAX; ymin = YMIN; ymax = YMAX;
    nx = NX; ny = NY;
    xctrol.resize(nx);
    yctrol.resize(ny);
    zctrol.resize(nx*ny);
}

/**
 * @brief Set the constant z value for this interface
 * 
 * @param z 
 */
void Interface::
set_constant_z(double z)
{
    xctrol.resize(2);
    yctrol.resize(2);
    zctrol.resize(4);
    for(int iy = 0; iy < 2; ++iy) {
        for(int ix = 0; ix < 2; ++ix) {
            zctrol[iy*2 + ix] = z;
        }
    }
    xctrol[0] = xmin;
    xctrol[1] = xmax;
    yctrol[0] = ymin;
    yctrol[1] = ymax;
}

/**
 * @brief bilinear interpolation
 * 
 * @param x
 * @param y 
 * @param z 
 * @param n 
 */
void Interface:: 
interpolate(const double *x,const double *y,
            double* __restrict z,int n) const
{
    for(int ipt = 0; ipt < n; ipt++){
        z[ipt] = bilinear(xctrol.data(),yctrol.data(),zctrol.data(),nx,ny,x[ipt],y[ipt]);
    }
}

} // namespace WaveSem3D