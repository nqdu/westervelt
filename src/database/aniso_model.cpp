#include "mesh/Mesh.hpp"
#include "share/misc/transform.hpp"

#include <array>
#include <cmath>

namespace WaveSem3D
{

const int voigtMap[3][3] = {
    {0, 5, 4}, // i = 1
    {5, 1, 3}, // i = 2
    {4, 3, 2}  // i = 3
};


/**
 * @brief compute voigt index for a given pair
 * 
 * @param i,j index pair, in the limit [0,2]
 */
static int voigt_index(int i,int j) 
{
    return voigtMap[i][j];
}

static int 
find_index_in_c66(int m,int n) {
    if(m > n) std::swap(m,n);
    return m * 6 + n - (m * (m + 1)) / 2;
}

/**
 * @brief rotate cijkl between global and radial coordinates
 * @param c21 c21 model
 * @param rot_mat rotation matrix
 * @param radial2glob if true rotate from radial to global coordinates
 */
void rotate_cijkl_model(
        Real *__restrict c21,
        const Real *rot_mat,
        bool radial2glob)
{
    auto idx4 = [](int i, int j, int p, int q) {
        return ((i * 3 + j) * 3 + p) * 3 + q;
    };

    std::array<double,9> R{};
    for(int i = 0; i < 3; i ++) {
        for(int j = 0; j < 3; j ++) {
            R[i * 3 + j] = static_cast<double>(rot_mat[i * 3 + j]);
        }
    }

    if(!radial2glob) {
        std::swap(R[1], R[3]);
        std::swap(R[2], R[6]);
        std::swap(R[5], R[7]);
    }

    std::array<double,81> cijkl{};
    std::array<double,81> cijkl_out{};

    // fill cijkl
    for(int i = 0; i < 3; i ++) {
    for(int j = 0; j < 3; j ++) {
        int i1 = voigt_index(i,j);
        for(int p = 0; p < 3; p ++) {
        for(int q = 0; q < 3; q ++) {
            int j1 = voigt_index(p,q);
            int idx = find_index_in_c66(i1,j1);
            cijkl[idx4(i,j,p,q)] = c21[idx];
        }}
    }}

    // rotate
    for(int i = 0; i < 3; i ++) {
    for(int j = 0; j < 3; j ++) {
    for(int p = 0; p < 3; p ++) {
    for(int q = 0; q < 3; q ++) {
        double value = 0.0;
        for(int i1 = 0; i1 < 3; i1 ++) {
        for(int j1 = 0; j1 < 3; j1 ++) {
        for(int p1 = 0; p1 < 3; p1 ++) {
        for(int q1 = 0; q1 < 3; q1 ++) {
            value += cijkl[idx4(i1,j1,p1,q1)] *
                     R[i * 3 + i1] *
                     R[j * 3 + j1] *
                     R[p * 3 + p1] *
                     R[q * 3 + q1];
        }}}}
        cijkl_out[idx4(i,j,p,q)] = value;
    }}}}

    // copy back
    for(int i = 0; i < 3; i ++) {
    for(int j = 0; j < 3; j ++) {
        int i1 = voigt_index(i,j);
        for(int p = 0; p < 3; p ++) {
        for(int q = 0; q < 3; q ++) {
            int j1 = voigt_index(p,q);
            int idx = find_index_in_c66(i1,j1);
            c21[idx] = static_cast<Real>(cijkl_out[idx4(i,j,p,q)]);
        }}
    }}
}

/**
 * @brief rotate cijkl between global (xyz) and radial (theta,phi,r) coordinates, used in cube2sph
 * @param c21 c21 model
 * @param x,y,z coordiantes
 * @param radial2glob if true rotate from radial to glob
 */
void rotate_cijkl_model(
        Real *__restrict c21,
        Real x,Real y,Real z,
        bool radial2glob)
{

    // compute theta and phi
    double radi_dummpy,theta,phi;
    cart2sph(x,y,z,radi_dummpy,phi,theta,false);
    theta = M_PI * 0.5 - theta;

    // rotation matrix from  [et,ep,er].T = R.T @  [ex,ey,ez]
    // note 
    Real R[9];
    R[0] = std::cos(phi) * std::cos(theta);
    R[1] = -std::sin(phi);
    R[2] = std::cos(phi) * std::sin(theta);
    R[3] = std::sin(phi) * std::cos(theta);
    R[4] = std::cos(phi);
    R[5] = std::sin(phi) * std::sin(theta);
    R[6] = -std::sin(theta);
    R[7] = 0.;
    R[8] = std::cos(theta);

    rotate_cijkl_model(c21, R, radial2glob);
}


/**
 * @brief compute voigt average of fully anisotropic model
 * @param cij c tensor, shape(21)
 * @param kappa,mu average iso parameters
 * @param cij2lame if true, convert cij to lame parameters
 */
void voigt_model(Real *cij, double &kappa, double &mu, bool cij2lame)
{
    // double c11,c12,c14,c15,c16,c22,c23,c24,c25,c26;;
    // double c33,c34,c35,c36,c44,c45,c46,c55,c56,c66;
    if(cij2lame) {
        double c11,c22,c12,c33,c66,c44,c55;
        #define XC(i,j,k) c ##i ## j = cij[k];
        XC(1,1,0); XC(1,2,1); XC(2,2,6); XC(3,3,11);
        XC(4,4,15); XC(5,5,18);
        XC(6,6,20);

        #undef XC
    
        double A = (1.0 / 8.0) * (3.0 * c11 + 3.0 * c22 + 2.0 * c12 + 4.0 * c66);
        double C = c33;
        double N = (1.0 / 8.0) * (c11 + c22 - 2.0 * c12 + 4.0 * c66);
        double L = 0.5 * (c44 + c55);

        const double rho = 1.;
        double vp = sqrt(1./3. * (2 * C + A) / rho);
        double vs = sqrt(1./3.* (2 * L + N) / rho);

        mu = vs * vs * rho;
        kappa = vp * vp * rho - (4./3.) * mu;
    }
    else {
        // first set zero
        for(int i = 0; i < 21; i ++) cij[i] = 0.;

        // set voigt average
        const double rho = 1.;

        double vs = std::sqrt(mu / rho);
        double vp = std::sqrt((kappa + 4.0 / 3.0 * mu) / rho);
        double A = vp * vp * rho, C = A;
        double L = vs * vs * rho, N = L;
        double F = A - 2. * L;
        cij[find_index_in_c66(0,0)] = A; 
        cij[find_index_in_c66(0,1)] = A - 2. * L;
        cij[find_index_in_c66(0,2)] = F;
        cij[find_index_in_c66(1,1)] = A;
        cij[find_index_in_c66(1,2)] = F;
        cij[find_index_in_c66(2,2)] = C;
        cij[find_index_in_c66(3,3)] = L;
        cij[find_index_in_c66(4,4)] = L;
        cij[find_index_in_c66(5,5)] = N;

    }
}
    
} // namespace WaveSem3D
