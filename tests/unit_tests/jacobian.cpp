#include <gtest/gtest.h>

#include "constants.hpp"
#include "share/quadrature/libgll.hpp"

#include <array>
#include <cmath>
#include <vector>

namespace {

using WaveSem3D::compute_jacobian_one_element;
using WaveSem3D::compute_jacobian_one_element_2or3;
using WaveSem3D::constants::NCTRL;
using WaveSem3D::constants::NCTRLEM;
using WaveSem3D::constants::NDIM;

constexpr double kTol = 1e-12;

std::array<double, NCTRL> control_nodes()
{
    std::array<double, NCTRL> nodes{};
    for (int i = 0; i < NCTRL; ++i) {
        nodes[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(NCTRL - 1);
    }
    return nodes;
}

std::vector<double> make_affine_skeleton()
{
    const auto nodes = control_nodes();
    std::vector<double> skelcoord(NCTRLEM * NDIM, 0.0);
    int index = 0;

    if constexpr (NDIM == 3) {
        for (int iz = 0; iz < NCTRL; ++iz) {
        for (int iy = 0; iy < NCTRL; ++iy) {
        for (int ix = 0; ix < NCTRL; ++ix) {
            const double xi = nodes[ix];
            const double eta = nodes[iy];
            const double gamma = nodes[iz];
            skelcoord[index * NDIM + 0] = 1.0 + 2.0 * xi;
            skelcoord[index * NDIM + 1] = -3.0 + 3.0 * eta;
            skelcoord[index * NDIM + 2] = 0.5 + 4.0 * gamma;
            ++index;
        }}}
    }
    else {
        for (int iy = 0; iy < NCTRL; ++iy) {
        for (int ix = 0; ix < NCTRL; ++ix) {
            const double xi = nodes[ix];
            const double eta = nodes[iy];
            skelcoord[index * NDIM + 0] = 1.0 + 2.0 * xi;
            skelcoord[index * NDIM + 1] = -3.0 + 3.0 * eta;
            ++index;
        }}
    }

    return skelcoord;
}

std::vector<double> make_quadratic_skeleton()
{
    const auto nodes = control_nodes();
    std::vector<double> skelcoord(NCTRLEM * NDIM, 0.0);
    int index = 0;

    if constexpr (NDIM == 3) {
        for (int iz = 0; iz < NCTRL; ++iz) {
        for (int iy = 0; iy < NCTRL; ++iy) {
        for (int ix = 0; ix < NCTRL; ++ix) {
            const double xi = nodes[ix];
            const double eta = nodes[iy];
            const double gamma = nodes[iz];
            skelcoord[index * NDIM + 0] = 1.0 + 0.7 * xi + 0.15 * xi * eta + 0.1 * xi * xi + 0.05 * eta * gamma;
            skelcoord[index * NDIM + 1] = -2.0 + 0.2 * xi - 0.6 * eta + 0.08 * eta * eta + 0.12 * eta * gamma;
            skelcoord[index * NDIM + 2] = 0.5 - 0.1 * xi + 0.3 * gamma + 0.09 * xi * gamma + 0.04 * gamma * gamma;
            ++index;
        }}}
    }
    else {
        for (int iy = 0; iy < NCTRL; ++iy) {
        for (int ix = 0; ix < NCTRL; ++ix) {
            const double xi = nodes[ix];
            const double eta = nodes[iy];
            skelcoord[index * NDIM + 0] = 1.0 + 0.7 * xi + 0.15 * xi * eta + 0.1 * xi * xi;
            skelcoord[index * NDIM + 1] = -2.0 + 0.2 * xi - 0.6 * eta + 0.08 * eta * eta;
            ++index;
        }}
    }

    return skelcoord;
}

void expect_arrays_near(const double *lhs, const double *rhs, int size)
{
    for (int i = 0; i < size; ++i) {
        EXPECT_NEAR(lhs[i], rhs[i], kTol);
    }
}

} // namespace

TEST(Jacobian, GenericMatchesExactAffineMap)
{
    const auto skelcoord = make_affine_skeleton();

    double gll_loc[NDIM]{};
    gll_loc[0] = 0.25;
    gll_loc[1] = -0.5;
    if constexpr (NDIM == 3) {
        gll_loc[2] = 0.75;
    }

    double loc[NDIM]{};
    double deriv[NDIM * NDIM]{};
    double jaco_det = 0.0;

    compute_jacobian_one_element(skelcoord.data(), gll_loc, loc, deriv, jaco_det);

    EXPECT_NEAR(loc[0], 1.0 + 2.0 * gll_loc[0], kTol);
    EXPECT_NEAR(loc[1], -3.0 + 3.0 * gll_loc[1], kTol);
    if constexpr (NDIM == 3) {
        EXPECT_NEAR(loc[2], 0.5 + 4.0 * gll_loc[2], kTol);
        EXPECT_NEAR(jaco_det, 24.0, kTol);
        const double expected_deriv[] = {
            0.5, 0.0, 0.0,
            0.0, 1.0 / 3.0, 0.0,
            0.0, 0.0, 0.25
        };
        expect_arrays_near(deriv, expected_deriv, NDIM * NDIM);
    }
    else {
        EXPECT_NEAR(jaco_det, 6.0, kTol);
        const double expected_deriv[] = {
            0.5, 0.0,
            0.0, 1.0 / 3.0
        };
        expect_arrays_near(deriv, expected_deriv, NDIM * NDIM);
    }
}

TEST(Jacobian, SpecializedMatchesGeneric)
{
    const auto skelcoord = [] {
        if constexpr (NCTRL == 3) {
            return make_quadratic_skeleton();
        }
        return make_affine_skeleton();
    }();

    double gll_loc[NDIM]{};
    gll_loc[0] = -0.4;
    gll_loc[1] = 0.35;
    if constexpr (NDIM == 3) {
        gll_loc[2] = 0.2;
    }

    double loc_generic[NDIM]{};
    double loc_specialized[NDIM]{};
    double deriv_generic[NDIM * NDIM]{};
    double deriv_specialized[NDIM * NDIM]{};
    double jaco_generic = 0.0;
    double jaco_specialized = 0.0;

    compute_jacobian_one_element(
        skelcoord.data(), gll_loc, loc_generic, deriv_generic, jaco_generic);
    compute_jacobian_one_element_2or3(
        skelcoord.data(), gll_loc, loc_specialized, deriv_specialized, jaco_specialized);

    expect_arrays_near(loc_generic, loc_specialized, NDIM);
    expect_arrays_near(deriv_generic, deriv_specialized, NDIM * NDIM);
    EXPECT_NEAR(jaco_generic, jaco_specialized, kTol);
}
#if WAVESEM_DIM == 3
TEST(Jacobian, InfiniteElementMapsZetaToTwoRinOverOneMinusZeta)
{
    // A radial "pencil": the inner and outer radial skeleton planes are the same
    // square patch scaled to r_in (zeta = -1) and to 2 r_in (zeta = 0), so the
    // map must collapse to r(zeta) = 2 r_in / (1 - zeta) with its pole at the
    // origin, and reach infinity as zeta -> 1.
    //
    // On a quadratic skeleton the intermediate radial plane is placed where a
    // mesher would put it, at the mid radius. The radial map is two-node by
    // construction, so that plane must not influence the result: a quadratic
    // interpolant through all three would not reproduce 2 r_in / (1 - zeta).
    const double r_in = 3.0;
    const auto nodes = control_nodes();
    std::vector<double> skelcoord(NCTRLEM * NDIM, 0.0);

    for (int iz = 0; iz < NCTRL; ++iz) {
        // r_in at the inner plane, 2 r_in at the outer one, linear in between
        const double t = 0.5 * (nodes[iz] + 1.0);
        const double scale = r_in * (1.0 + t);
        for (int iy = 0; iy < NCTRL; ++iy) {
        for (int ix = 0; ix < NCTRL; ++ix) {
            const int idx = (iz * NCTRL + iy) * NCTRL + ix;
            const double dir[3] = {1.0, 0.2 * nodes[ix], 0.2 * nodes[iy]};
            for (int d = 0; d < 3; ++d) skelcoord[idx * NDIM + d] = scale * dir[d];
        }}
    }

    for (double zeta : {-1.0, -0.5, 0.0, 0.5, 0.9}) {
        const double gll_loc[NDIM] = {0.0, 0.0, zeta};
        double loc[NDIM]{}, deriv[NDIM * NDIM]{}, jaco_det = 0.0;
        compute_jacobian_one_element(skelcoord.data(), gll_loc, loc, deriv,
                                     jaco_det, /*is_inf=*/true);

        // the patch centre is the +x axis, so loc[0] is the mapped radius
        EXPECT_NEAR(loc[0], 2.0 * r_in / (1.0 - zeta), 1e-10) << "zeta = " << zeta;
        EXPECT_NEAR(loc[1], 0.0, 1e-10);
        EXPECT_NEAR(loc[2], 0.0, 1e-10);

        // dr/dzeta = 2 r_in / (1 - zeta)^2, so d zeta / dx is its reciprocal
        const double dr_dzeta = 2.0 * r_in / ((1.0 - zeta) * (1.0 - zeta));
        EXPECT_NEAR(deriv[2 * NDIM + 0], 1.0 / dr_dzeta, 1e-10) << "zeta = " << zeta;
        EXPECT_GT(jaco_det, 0.0) << "zeta = " << zeta;
    }
}

TEST(Jacobian, InfiniteElementRadialMapIgnoresInteriorControlPlanes)
{
    // The radial direction always has exactly two control nodes. Moving every
    // control plane other than the inner and outer ones must therefore leave
    // the map untouched, whatever NCTRL is.
    if constexpr (NCTRL <= 2) GTEST_SKIP() << "no interior radial plane to move";

    auto skelcoord = make_affine_skeleton();
    auto perturbed = skelcoord;
    for (int iz = 1; iz < NCTRL - 1; ++iz) {
        for (int iy = 0; iy < NCTRL; ++iy) {
        for (int ix = 0; ix < NCTRL; ++ix) {
            const int idx = (iz * NCTRL + iy) * NCTRL + ix;
            for (int d = 0; d < NDIM; ++d) perturbed[idx * NDIM + d] += 0.37;
        }}
    }

    const double gll_loc[NDIM] = {0.3, -0.6, 0.4};
    double loc_a[NDIM]{}, loc_b[NDIM]{};
    double deriv_a[NDIM * NDIM]{}, deriv_b[NDIM * NDIM]{};
    double jaco_a = 0.0, jaco_b = 0.0;

    compute_jacobian_one_element(skelcoord.data(), gll_loc, loc_a, deriv_a, jaco_a, true);
    compute_jacobian_one_element(perturbed.data(), gll_loc, loc_b, deriv_b, jaco_b, true);

    expect_arrays_near(loc_a, loc_b, NDIM);
    expect_arrays_near(deriv_a, deriv_b, NDIM * NDIM);
    EXPECT_NEAR(jaco_a, jaco_b, kTol);
}

TEST(Jacobian, InfiniteElementAgreesWithTheFiniteMapAtTheInnerFace)
{
    // At zeta = -1 the infinite shape functions are (1, 0), the same as the
    // linear ones, so the inner face is shared with the finite neighbour and
    // the element stays C0 across it.
    if constexpr (NCTRL != 2) GTEST_SKIP() << "needs linear control elements";

    const auto skelcoord = make_affine_skeleton();
    const double gll_loc[NDIM] = {0.3, -0.6, -1.0};

    double loc_i[NDIM]{}, loc_f[NDIM]{};
    double deriv_i[NDIM * NDIM]{}, deriv_f[NDIM * NDIM]{};
    double jaco_i = 0.0, jaco_f = 0.0;

    compute_jacobian_one_element(skelcoord.data(), gll_loc, loc_i, deriv_i, jaco_i, true);
    compute_jacobian_one_element(skelcoord.data(), gll_loc, loc_f, deriv_f, jaco_f, false);

    expect_arrays_near(loc_i, loc_f, NDIM);
}
#endif
