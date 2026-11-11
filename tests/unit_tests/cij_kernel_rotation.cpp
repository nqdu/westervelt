// rotate_cij_kernel_to_local (src/adjoint) is the transpose of the local -> global
// rotation of the 21 stored cij: for any kernel K_g and model c_l,
//     <K_g, rotate_cijkl_model(c_l, R, true)> = <rotate_cij_kernel_to_local(K_g), c_l>,
// which is what makes dchi = <K_l, dc_l> hold in the frame database.h5 uses.

#include <gtest/gtest.h>

#include "adjoint/ElasticKernel.hpp"
#include "database/aniso_model.hpp"
#include "constants.hpp"

#include <cmath>
#include <vector>

using namespace WaveSem3D;

namespace {

double value(int seed) { return std::fmod(0.61803398875 * (seed + 1), 1.0) - 0.5; }

// a proper rotation from three angles
void rotation(double a, double b, double c, Real R[9])
{
    const double ca = std::cos(a), sa = std::sin(a), cb = std::cos(b), sb = std::sin(b);
    const double cc = std::cos(c), sc = std::sin(c);
    const double Rz1[9] = {ca, -sa, 0, sa, ca, 0, 0, 0, 1};
    const double Ry[9] = {cb, 0, sb, 0, 1, 0, -sb, 0, cb};
    const double Rz2[9] = {cc, -sc, 0, sc, cc, 0, 0, 0, 1};
    double T[9] = {0};
    for(int i = 0; i < 3; i++) for(int j = 0; j < 3; j++) for(int k = 0; k < 3; k++)
        T[i * 3 + j] += Rz1[i * 3 + k] * Ry[k * 3 + j];
    for(int i = 0; i < 3; i++) for(int j = 0; j < 3; j++) {
        double v = 0;
        for(int k = 0; k < 3; k++) v += T[i * 3 + k] * Rz2[k * 3 + j];
        R[i * 3 + j] = (Real)v;
    }
}

} // namespace

TEST(CijKernelRotation, IsTheTransposeOfTheModelRotation)
{
    constexpr int NSPEC = 2, NQ = 3;
    std::vector<Real> K(NSPEC * 21 * NQ), rot(NSPEC * 9 * NQ);
    for(size_t i = 0; i < K.size(); i++) K[i] = (Real)value((int)i);
    for(int e = 0; e < NSPEC; e++) for(int q = 0; q < NQ; q++) {
        Real R[9];
        rotation(0.3 + e + 0.2 * q, 1.1 - 0.4 * q, -0.7 + 0.5 * e, R);
        for(int i = 0; i < 9; i++) rot[(e * 9 + i) * NQ + q] = R[i];
    }
    const std::vector<Real> Kg = K;
    rotate_cij_kernel_to_local(View<Real,3>(K.data(), NSPEC, 21, NQ),
                               View<const Real,3>(rot.data(), NSPEC, 9, NQ));

    for(int e = 0; e < NSPEC; e++) for(int q = 0; q < NQ; q++) {
        Real R[9];
        for(int i = 0; i < 9; i++) R[i] = rot[(e * 9 + i) * NQ + q];
        for(int trial = 0; trial < 4; trial++) {
            Real cl[21], cg[21];
            for(int i = 0; i < 21; i++) cl[i] = cg[i] = (Real)value(100 * trial + 7 * i + e + 3 * q);
            rotate_cijkl_model(cg, R, true);
            double lhs = 0, rhs = 0, scale = 0;
            for(int i = 0; i < 21; i++) {
                lhs += (double)Kg[(e * 21 + i) * NQ + q] * cg[i];
                rhs += (double)K[(e * 21 + i) * NQ + q] * cl[i];
                scale += std::fabs((double)Kg[(e * 21 + i) * NQ + q] * cg[i]);
            }
            EXPECT_NEAR(lhs, rhs, 1e-5 * scale) << "element " << e << " point " << q;
        }
    }
}

TEST(CijKernelRotation, IdentityRotationLeavesTheKernel)
{
    std::vector<Real> K(21), rot = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for(int i = 0; i < 21; i++) K[i] = (Real)value(i);
    const auto K0 = K;
    rotate_cij_kernel_to_local(View<Real,3>(K.data(), 1, 21, 1), View<const Real,3>(rot.data(), 1, 9, 1));
    for(int i = 0; i < 21; i++) EXPECT_NEAR(K[i], K0[i], 1e-6);
}
