#include "gtest/gtest.h"

#include "database/radial_profile.hpp"

#include <sstream>

using namespace WaveSem3D;

namespace {

// two layers with a discontinuity at r = 10, written as a doubled radius
const char *WITH_Q =
    "# r rho vp vs Qkappa Qmu\n"
    " 0.0  1000. 2.0 1.0  500. 100.\n"
    "10.0  2000. 4.0 2.0  500. 100.\n"
    "\n"
    "10.0  3000. 6.0 3.0  900. 300.   # above the discontinuity\n"
    "20.0  4000. 8.0 4.0  900. 300.\n";

RadialProfile parse(const std::string &text)
{
    std::istringstream in(text);
    RadialProfile p;
    p.read(in, "test");
    return p;
}

} // namespace

TEST(RadialProfile, FourColumnsCarryNoAttenuation)
{
    const auto p = parse("0 1000 2 1\n10 2000 4 2\n");
    EXPECT_FALSE(p.has_q);
    EXPECT_EQ(p.size(), 2);
    EXPECT_TRUE(p.qmu.empty());
    EXPECT_DOUBLE_EQ(p.interp(p.rho, 5.0), 1500.0);
}

TEST(RadialProfile, SixColumnsCarryAttenuation)
{
    const auto p = parse(WITH_Q);
    EXPECT_TRUE(p.has_q);
    EXPECT_EQ(p.size(), 4);
    EXPECT_DOUBLE_EQ(p.interp(p.qkappa, 5.0), 500.0);
    EXPECT_DOUBLE_EQ(p.interp(p.qmu, 15.0), 300.0);
}

TEST(RadialProfile, RejectsMixedAndMalformedRows)
{
    EXPECT_THROW(parse("0 1000 2 1\n10 2000 4 2 500 100\n"), std::runtime_error);
    EXPECT_THROW(parse("0 1000 2\n10 2000 4\n"), std::runtime_error);
    EXPECT_THROW(parse("10 1000 2 1\n0 2000 4 2\n"), std::runtime_error);
    EXPECT_THROW(parse("0 1000 2 1\n"), std::runtime_error);
}

// A point ON the discontinuity takes the side of the element it belongs to.
TEST(RadialProfile, ClampPicksTheElementsSideOfADiscontinuity)
{
    const auto p = parse(WITH_Q);

    // element below, spanning [5, 10]: its top node is at r = 10
    const double below = RadialProfile::clamp(10.0, 5.0, 10.0);
    EXPECT_NEAR(p.interp(p.rho, below), 2000.0, 1.0);
    EXPECT_NEAR(p.interp(p.qmu, below), 100.0, 1e-9);

    // element above, spanning [10, 15]: its bottom node is the same point
    const double above = RadialProfile::clamp(10.0, 10.0, 15.0);
    EXPECT_NEAR(p.interp(p.rho, above), 3000.0, 1.0);
    EXPECT_NEAR(p.interp(p.qmu, above), 300.0, 1e-9);
}

// On a curved element a GLL point near an interface can lie slightly beyond
// it; it must still get its own element's material.
TEST(RadialProfile, ClampKeepsAStrayPointInItsElement)
{
    const auto p = parse(WITH_Q);
    const double r = RadialProfile::clamp(9.9, 10.0, 15.0);   // 0.1 below the interface
    EXPECT_GT(r, 10.0);
    EXPECT_NEAR(p.interp(p.vs, r), 3.0, 1e-3);
}

// An interior point is left where it is, so a discontinuity the mesh does not
// honour is still resolved by radius inside the element.
TEST(RadialProfile, ClampLeavesInteriorPointsAlone)
{
    EXPECT_DOUBLE_EQ(RadialProfile::clamp(12.0, 5.0, 15.0), 12.0);
    const auto p = parse(WITH_Q);
    EXPECT_NEAR(p.interp(p.rho, RadialProfile::clamp(8.0, 5.0, 15.0)), 1800.0, 1e-9);
    EXPECT_NEAR(p.interp(p.rho, RadialProfile::clamp(12.0, 5.0, 15.0)), 3200.0, 1e-9);
}

// A face node of a straight-edged element sags below the sphere through its
// corners. Inside a smooth layer the clamp must not move it, or the two
// elements sharing the node would evaluate it at different radii.
TEST(RadialProfile, ElementRadiusClampsOnlyAcrossADiscontinuity)
{
    const RadialProfile p = parse(
        "5.0  1.0 1.0 0.0\n"
        "10.0 2.0 2.0 1.0\n"
        "10.0 3.0 3.0 2.0\n"
        "20.0 4.0 4.0 3.0\n");
    // smooth layer: 12.0 is below the element's corners (13..15), kept as is
    EXPECT_DOUBLE_EQ(p.element_radius(12.0, 13.0, 15.0), 12.0);
    // a point of the outer element that strays below the interface at 10 is
    // pulled back into its element, on the outer side
    EXPECT_GT(p.element_radius(9.9, 10.0, 15.0), 10.0);
    // a point ON the interface takes its element's side
    EXPECT_LT(p.element_radius(10.0, 5.0, 10.0), 10.0);
    EXPECT_GT(p.element_radius(10.0, 10.0, 15.0), 10.0);
}
