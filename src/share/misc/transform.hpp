#ifndef _WAVESEM_TRANSFORM_H
#define _WAVESEM_TRANSFORM_H


namespace WaveSem3D {
void
cart2sph(double x,double y,double z, double &radi, 
         double &longitude,double &latitude,bool to_deg =false);

void 
sph2cart(double radi, double longitude,double latitude,
        double &x,double &y,double &z, bool is_rad = false);

double gps2distance(double lon0, double lon1, double lat0,double lat1,double radius);

void distaz(double evla, double evlo,double stla,double stlo,
      double &delta, double &az, double &baz);

void rotate_XY_to_RT(double* __restrict vx,double* __restrict vy,
                    double* __restrict vr,double* __restrict vt,int nt,
                    double baz,bool inv = false);

void rotate2target(double theta,double phi,double G,
                  double &xx,double &yy,double &zz);

void cube2sph(double xi,double eta,double gama,double R,
             double &x,double &y,double &z);

void cube2sph_deriv(double xi,double eta,double gama,double R,
                    double theta,double phi,double G,double* __restrict rtrans,
                    double* __restrict rtransinv);
}

#endif