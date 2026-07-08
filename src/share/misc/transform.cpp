#include <cmath>
#include <array>
#include <limits>
#include <iostream>

namespace {
using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;

static Vec3 mat_vec_mul(const Mat3 &a, const Vec3 &b) {
    return {
        a[0][0] * b[0] + a[0][1] * b[1] + a[0][2] * b[2],
        a[1][0] * b[0] + a[1][1] * b[1] + a[1][2] * b[2],
        a[2][0] * b[0] + a[2][1] * b[1] + a[2][2] * b[2],
    };
}

static Mat3 transpose(const Mat3 &a) {
    Mat3 out{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out[i][j] = a[j][i];
        }
    }
    return out;
}

static Mat3 inverse(const Mat3 &a) {
    const double a00 = a[0][0], a01 = a[0][1], a02 = a[0][2];
    const double a10 = a[1][0], a11 = a[1][1], a12 = a[1][2];
    const double a20 = a[2][0], a21 = a[2][1], a22 = a[2][2];

    const double c00 = a11 * a22 - a12 * a21;
    const double c01 = a02 * a21 - a01 * a22;
    const double c02 = a01 * a12 - a02 * a11;
    const double c10 = a12 * a20 - a10 * a22;
    const double c11 = a00 * a22 - a02 * a20;
    const double c12 = a02 * a10 - a00 * a12;
    const double c20 = a10 * a21 - a11 * a20;
    const double c21 = a01 * a20 - a00 * a21;
    const double c22 = a00 * a11 - a01 * a10;

    const double det = a00 * c00 + a01 * c10 + a02 * c20;
    const double inv_det = 1.0 / det;

    return {{
        {{c00 * inv_det, c01 * inv_det, c02 * inv_det}},
        {{c10 * inv_det, c11 * inv_det, c12 * inv_det}},
        {{c20 * inv_det, c21 * inv_det, c22 * inv_det}},
    }};
}
} // namespace

namespace WaveSem3D {
/**
 * @brief convert cartesian coordiantes to spherical coordinates
 * 
 * @param[in] x,y,z cartesian coordinates 
 * @param[in] to_deg if true, convert lon and lat to deg,default is false
 * @param[out] radius,longitude,latitude
 */
void
cart2sph(double x,double y,double z, double &radi, 
         double &longitude,double &latitude,bool to_deg)
{
    double rad2deg = to_deg == true ? 180.0 / M_PI : 1.0;
    double r = std::sqrt(x * x + y * y);
    radi = std::sqrt(r * r + z * z);
    longitude = std::atan2(y,x) * rad2deg;
    latitude = std::atan2(z,r) * rad2deg;
}

/**
 * @brief convert spherical coordinates to cartesian coordiantes 
 * 
 * @param[in] radius,longitude,latitude, in rad
 * @param[in] is_rad if false, convert lon and lat to rad
 * @param[out] x,y,z cartesian coordinates 
 */
void 
sph2cart(double radi, double longitude,double latitude,
        double &x,double &y,double &z, bool is_rad)
{
    double deg2rad = is_rad == false ? M_PI / 180.0 : 1.0;
    using std::sin; using std::cos;

    // dimension conversion
    latitude *= deg2rad; longitude *= deg2rad;
    x = radi * cos(latitude) * cos(longitude);
    y = radi * cos(latitude) * sin(longitude);
    z = radi * sin(latitude);
}


/**
 * @brief compute great circle distance between two points
 * 
 * @param lon0,lat0 coordinates for the first point, in deg 
 * @param lon1,lat1 coordinates for the second point, in deg 
 * @param radius earth radius 
 * @return double great circle distance 
 */
double 
gps2distance(double lon0, double lon1, double lat0,double lat1,double radius)
{
    const double deg2rad = M_PI / 180.0;
    using std::sin; using std::atan2;

    double dlat,dlon;
    dlat = (lat0 - lat1) * deg2rad; dlon = (lon1 - lon0) * deg2rad;
    double a = sin(dlat * 0.5) * sin(dlat * 0.5) + sin(dlon * 0.5) *
                sin(dlon * 0.5) * cos(lat0 * deg2rad) * cos(lat1 * deg2rad);
    double deg = 2.0 * atan2(std::sqrt(a),std::sqrt(1-a));

    return radius * deg;
}

/**
 * @brief compute great circle distance, azimth and back azimuth for 
 *        an event-station pair
 * 
 * @param[in] evla Latitude of event (+N, -S) in degrees
 * @param[in] evlo Longitude of station (+N, -S) in degrees
 * @param[in] stla Latitude of station (+N, -S) in degrees
 * @param[in] stlo Longitude of station (+N, -S) in degrees
 * @param[out] delta great circle distance
 * @param[out] az Azimuth from pt. 1 to pt. 2 in degrees
 * @param[out] baz Back Azimuth from pt. 2 to pt. 1 in degrees
 */
void 
distaz(double evla, double evlo,double stla,double stlo,
      double &delta, double &az, double &baz)
{
    double stalat, stalon, evtlat, evtlon;
    double scolat, slon, ecolat, elon;
    double a,b,c,d,e,aa,bb,cc,dd,ee,g,gg,h,hh,k,kk;
    double rhs1,rhs2,sph = 0.,daz,dbaz;

    // copy input variables
    stalat = stla; stalon = stlo; evtlat = evla; evtlon = evlo;

    // constants
    const double pi = M_PI;
    const double piby2 = pi * 0.5, rad = pi / 360.;  

    if ((stla == evla) && (evlo == stlo)){
        delta = 0.0;
        az = 0.0;
        baz = 0.0;
        return;
    }
    
    //scolat and ecolat are the geocentric colatitudes
    //as defined by Richter (pg. 318)
    // Earth Flattening of 1/298.257 take from Bott (pg. 3)
    // spherical earth 
    using std::tan; using std::atan;
    scolat = piby2 - atan((1.-sph)*(1.-sph) * tan(stalat*rad));
    ecolat = piby2 - atan((1.-sph)*(1.-sph) * tan(evtlat*rad));
    slon = stalon * rad;
    elon = evtlon * rad;
    
    // a - e are as defined by Bullen (pg. 154, Sec 10.2). These are defined for the pt. 1
    using std::sin; using std::cos;
    a = sin(scolat) * cos(slon);
    b = sin(scolat)*sin(slon);
    c = cos(scolat);
    d = sin(slon);
    e = -cos(slon);
    g = -c*e;
    h = c*d;
    k = -sin(scolat);
    
    // aa - ee are the same as a - e, except for pt. 2
    aa = sin(ecolat)*cos(elon);
    bb = sin(ecolat)*sin(elon);
    cc = cos(ecolat);
    dd = sin(elon);
    ee = -cos(elon);
    gg = -cc*ee;
    hh = cc*dd;
    kk = -sin(ecolat);

    // delta 
    using std::acos;
    delta =  acos(a*aa + b*bb + c*cc) / rad;

    // 
    //  Bullen, Sec 10.2, eqn 7 / eqn 8
    //    pt. 1 is unprimed, so this is technically the baz
    //  Calculate baz this way to avoid quadrant problems
    using std::atan2;
    rhs1 = (aa-d)*(aa-d)+(bb-e)*(bb-e)+cc*cc - 2.;
    rhs2 = (aa-g)*(aa-g)+(bb-h)*(bb-h)+(cc-k)*(cc-k) - 2.;
    dbaz = atan2(rhs1,rhs2);
    if (dbaz<0.0) {
        dbaz=dbaz+2*pi;
    } 
    baz = dbaz/rad;

    // pt2 
    rhs1 = (a-dd)*(a-dd)+(b-ee)*(b-ee)+c*c - 2.;
    rhs2 = (a-gg)*(a-gg)+(b-hh)*(b-hh)+(c-kk)*(c-kk) - 2.;
    daz = atan2(rhs1,rhs2);
    if(daz<0.0) {
        daz=daz + 2*pi;
    }
    az = daz/rad;

    // make sure baz/az = 0 when they = 360
    const double threshold = 1.0e-6;
    if(std::abs(baz-360.) < threshold) baz=0.0;
    if(std::abs(az-360.) < threshold) az=0.0;
}

/**
 * @brief conversion between XY components and RT components
 * 
 * @param vx,vy X/Y component, size(nt)
 * @param vr,vt  R/T component, size(nt)
 * @param nt # of points in each component
 * @param baz # back azimuth, in degree
 * @param inv if true, convert RT to XY component
 */
void 
rotate_XY_to_RT(double* __restrict vx,double* __restrict vy,
                double *__restrict vr,double* __restrict vt,int nt,
                double baz,bool inv)
{
    // convert baz to deg
    baz = baz * M_PI / 180.0;
    double sinb = std::sin(baz), cosb = std::cos(baz);

    // rotate
    if(!inv){ // XY->RT
        for(int it = 0; it < nt; it++){
            vr[it] = -vx[it] * sinb - vy[it] * cosb;
            vt[it] = -vx[it] * cosb + vy[it] * sinb;
        }
    }
    else{ //RT -> XY
        for(int it = 0; it < nt; it++){
            vx[it] = -vr[it] * sinb - vt[it] * cosb;
            vy[it] = -vr[it] * cosb + vt[it] * sinb;
        }
    }

}

/**
 * @brief cube to sphere transformation. 
 * @param[in] xi,eta cube domain coordinates, in range (-RX/2,RX/2) and (-RY/2,RY/2)
 * @param[in] gama cube depth, from [-Depth,Height]
 * @param[in] R earth radius
 * @param[out] x,y,z output coordinates
 */
void cube2sph(double xi,double eta,double gama,double R,
             double &x,double &y,double &z)
{
    using std::tan;
    double r = 1 + std::pow(tan(xi / R),2) + std::pow(tan(eta/R),2);
    r = std::sqrt(r);
    z = (R + gama) / r;
    x = -z * tan(eta / R);
    y = z * tan(xi / R);
}

/**
 * @brief rotate matrix from north poler point to target location 
 * @param[in] theta colatittude, in deg
 * @param[in] phi longitude, in deg
 * @param[in] G rotation angle, in deg
 */
static Mat3
get_rot_matrix(double theta,double phi,double G)
{
    using std::cos; using std::sin;
    theta *= M_PI / 180.; phi *= M_PI / 180.; G *= M_PI / 180.;
    Mat3 A{};

    // compute matrix
    A[0][0] = -sin(G)*sin(phi) + cos(G)*cos(phi)*cos(theta);
    A[0][1] = -sin(G)*cos(phi)*cos(theta) - sin(phi)*cos(G);
    A[0][2] = sin(theta)*cos(phi);
    A[1][0] = sin(G)*cos(phi) + sin(phi)*cos(G)*cos(theta);
    A[1][1] = -sin(G)*sin(phi)*cos(theta) + cos(G)*cos(phi);
    A[1][2] = sin(phi)*sin(theta);
    A[2][0] = -sin(theta)*cos(G);
    A[2][1] = sin(G)*sin(theta);
    A[2][2] = cos(theta);

    return A;
}

/**
 * @brief rotate points xx/yy/zz (at north poler point) to target location 
 * @param[in] theta colatittude, in deg
 * @param[in] phi longitude, in deg
 * @param[in] G rotation angle, in deg
 * @param[inout] xx/yy/zz points  
 */
void rotate2target(double theta,double phi,double G,
                  double &xx,double &yy,double &zz)
{
    Mat3 A = get_rot_matrix(theta,phi,G);
    Vec3 b{xx,yy,zz};
    Vec3 b1 = mat_vec_mul(A, b);

    // copy back
    xx = b1[0]; yy = b1[1]; zz = b1[2];
}

/**
 * @brief compute derivative of cube2sph transformation
 * @param theta,phi,G rotate angles 
 * @param xi,eta,gama cube coordinates
 * @param R earth radius
 * @param rtran,rtraninv # derivative matrix r_{i,j} = dx_j / dlam_i, shape(3,3)
 */
void cube2sph_deriv(double xi,double eta,double gama,double R,
                    double theta,double phi,double G,double* __restrict rtrans,
                    double* __restrict rtransinv)
{
    using std::tan; using std::pow;
    Mat3 A{}, Rmat{}, Rinv{}; // R(i,j) = dx_j / d xi_i 
    A = get_rot_matrix(theta,phi,G); 
    
    // compute temp variables
    double z,y,x;
    double xiR = tan(xi / R), etaR = tan(eta / R);
    double r = 1 + std::pow(xiR,2) + std::pow(etaR,2);
    r = std::sqrt(r);
    z = (R + gama) / r;
    x = -z * tan(eta / R);
    y = z * tan(xi / R);

    // derivative matrix R(i,j) dx_j / d(xi,eta,gama)
    double secxiR2 = 1.  / std::pow(std::cos(xi / R),2);
    double secetaR2 = 1.  / std::pow(std::cos(eta / R),2);
    Rmat[0][0] = y / (R * r * r) * secxiR2 * etaR;  // dx/ dxi
    Rmat[1][0] = -x / (R * r * r) * secetaR2 * etaR - 
                z / R * secetaR2;  //dx / deta
    Rmat[2][0] = - etaR / r;  // dx / dgamma
    Rmat[0][1] = -y / (R * r * r) * xiR * secxiR2 + z / R * secxiR2;
    Rmat[1][1] = x / (R * r * r) * xiR * secetaR2;
    Rmat[2][1] = xiR / r; 
    Rmat[0][2] = -y / (R * r * r) * secxiR2;
    Rmat[1][2] = x / (R * r * r) * secetaR2;
    Rmat[2][2] = 1. / r;

    // apply rotation matrix
    Mat3 Rt = transpose(Rmat);
    Mat3 AR{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            AR[i][j] = A[i][0] * Rt[0][j] + A[i][1] * Rt[1][j] + A[i][2] * Rt[2][j];
        }
    }
    Rmat = AR;
    Rinv = inverse(Rmat);

    // copy back
    for(int i = 0; i < 3; i ++){
    for(int j = 0; j < 3; j ++){
        rtrans[i*3+j] = Rmat[i][j];
        rtransinv[i*3+j] = Rinv[i][j];
    }}
}

} // end of namespace WaveSem3D
