#include <cmath>
#include "numerical.hpp"

namespace WaveSem3D {

/**
 * @brief 
 * 
 * @param x,y coordinates, shape(nx) (ny)
 * @param z value for this point, shape(ny,nx)
 * @param nx,ny # of points in x and y direction 
 * @param x0,y0 interpolated points 
 * @return double 
 */
double 
bilinear(const double *x, const double *y,
        const double *z,int nx,int ny,double x0,double y0)
{
    double coef[4];
    int ix,iy;
    double dx = x[1] - x[0], dy = y[1] - y[0];
    ix = (x0 - x[0]) / dx, iy = (y0 - y[0]) / dy;
    if(ix < 0 ) ix = 0;  
    if(ix > nx-2) ix = nx-2;
    if(iy < 0) iy = 0; 
    if(iy > ny -2) iy = ny - 2;

    double x1 = x[ix], x2  = x[ix+1];
    double y1 = y[iy], y2 = y[iy+1];
    double f1 = (x2 - x0)/ dx, f2 = (x0 - x1) / dx;
    double f3 = (x2 - x0) / dx, f4 = (x0 - x1) / dx;
    double f5 = (y2 - y0) / dy, f6 = (y0 - y1) / dy;
    coef[0] = f1 * f5; coef[1] = f2 * f5;
    coef[2] = f3 * f6; coef[3] = f4 * f6;

    double out = z[iy*nx+ix] * coef[0] + z[iy*nx+ix+1] * coef[1] + 
                z[(iy+1)*nx+ix] * coef[2] + z[(iy+1)*nx+ix+1] * coef[3];
    
    return out ;
}

/**
 * @brief compute the 1-st difference for input data
 * 
 * @param data input data
 * @param out output data
 * @param n size of data
 * @param d interval of data
 */
void 
diff(const Real *data,Real* __restrict out, int n, Real d)
{ 
    for(int i = 0; i < n; i ++) out[i] = 0.;

    // central difference
    out[0] = (data[1] - data[0]) / d;
    out[n-1] = (data[n-1] - data[n-2]) / d;
    for(int i = 1; i <= n-2; i ++){
        out[i] = (data[i+1] - data[i-1] ) / (2.0 * d);
    }
}

/**
 * @brief compute the cumsum type trapz integration for data
 * 
 * @param data input data
 * @param out output data
 * @param n size of data
 * @param d interval of data
 */
void 
trapz(const Real *data,Real* __restrict out, int n, Real d)
{
    for(int i = 0; i < n; i ++) out[i] = 0.;
    for(int i = 1; i < n; i ++){
        out[i] = out[i-1] + (data[i-1] + data[i]) * 0.5 * d;
    }
}

}