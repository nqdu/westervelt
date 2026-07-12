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