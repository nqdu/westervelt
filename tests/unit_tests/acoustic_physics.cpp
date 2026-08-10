#include "gtest/gtest.h"

#include "kernels/acoustic.hpp"
#include "share/quadrature/libgll.hpp"
#include "tensor.hpp"
#include "numerical.hpp"
#include "constants.hpp"

#include <vector>

using namespace WaveSem3D;
using namespace constants;

TEST(AcousticPhysics, ComputeDisplAcProducesGradient)
{
    libgll::initialize();

    constexpr int nspec = 1;
    constexpr int ndof = NGLLEM;

    // chi: constant field -> gradient should be zero
    std::vector<Real> chi_vec(ndof, 2.0);
    View<Real,1> chi(chi_vec.data(), ndof);

    // identity connectivity
    std::vector<int> conn_vec(nspec * NGLLEM);
    for(int i = 0; i < NGLLEM; ++i) conn_vec[i] = i;
    View<int,2> conn(conn_vec.data(), nspec, NGLLEM);

    // identity Jacobian matrix at every GLL point
    // jacomat(ielem, a, n, q): for identity, only diagonal (a==n) is 1
    std::vector<Real> jaco_vec(nspec * NDIM * NDIM * NGLLEM, 0.0);
    for(int q = 0; q < NGLLEM; ++q) {
        jaco_vec[0 * NDIM * NGLLEM + 0 * NGLLEM + q] = 1.0;  // dx/dxi
        jaco_vec[1 * NDIM * NGLLEM + 1 * NGLLEM + q] = 1.0;  // dy/deta
        jaco_vec[2 * NDIM * NGLLEM + 2 * NGLLEM + q] = 1.0;  // dz/dgamma
    }
    View<Real,4> jacomat(jaco_vec.data(), nspec, NDIM, NDIM, NGLLEM);

    // output displacement (gradient of chi)
    std::vector<Real> displ_vec(nspec * NDIM * NGLLEM, 0.0);
    View<Real,3> displ(displ_vec.data(), nspec, NDIM, NGLLEM);

    // density
    std::vector<Real> xrho_vec(nspec * NGLLEM, 1.0);  // uniform density
    View<Real,2> xrho(xrho_vec.data(), nspec, NGLLEM);

    // wave wd, empty for this test
    View<int,1> elem_look_up_wd(nullptr, 0);
    View<int,2> conn_wd(nullptr, 0, 0);
    View<Real,2> chi_wd(nullptr, 0, 0);
    View<Real,3> pml_chi_grad(nullptr, 0, 0, 0);
    View<Real,3> pml_mem_N(nullptr, 0, 0, 0);
    View<Real,4> pml_time_coef(nullptr, 0, 0, 0, 0);

    kernels::compute_displ_ac<false>(
        chi, xrho, jacomat, conn, 
        elem_look_up_wd, conn_wd, chi_wd,
        pml_time_coef, View<Real,3>(nullptr, 0, 0, 0), View<Real,3>(nullptr, 0, 0, 0),
        displ, pml_chi_grad, pml_mem_N, 
        0, nspec, 0, 0, false);

    // For a constant chi field with identity Jacobian, gradient should be zero
    for(int q = 0; q < NGLLEM; ++q) {
        for(int d = 0; d < NDIM; ++d) {
            EXPECT_NEAR(displ(0, d, q), 0.0, 1e-5)
                << "displ(" << 0 << "," << d << "," << q << ")";
        }
    }
}
