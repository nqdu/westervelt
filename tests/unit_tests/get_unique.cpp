#include "gtest/gtest.h"

#include "mesh/mesh_utils.hpp"

#include <vector>

using namespace WaveSem3D;

// get_unique assigns one id per unique point (within per-axis tolerance).
// These tests pin the merge behaviour and the numeric robustness of the spatial
// hash (degenerate axis and large coordinate offset must not overflow).

TEST(GetUnique, MergesCoincidentAndKeepsDistinct)
{
    std::vector<double> x = {0.0, 1e-12, 5.0, 5.0 + 1e-12};
    std::vector<double> y = {0.0, 0.0, 0.0, 0.0};
    std::vector<double> z = {0.0, 0.0, 0.0, 0.0};
    std::vector<int> idx(4);

    const int n = get_unique(x.data(), y.data(), z.data(), idx.data(), 4);
    EXPECT_EQ(n, 2);
    EXPECT_EQ(idx[0], idx[1]);
    EXPECT_EQ(idx[2], idx[3]);
    EXPECT_NE(idx[0], idx[2]);
}

TEST(GetUnique, DoesNotMergeBeyondTolerance)
{
    // extent 1, tol = 1e-9; points 1e-6 apart are distinct
    std::vector<double> x = {0.0, 1e-6};
    std::vector<double> y = {0.0, 0.0};
    std::vector<double> z = {0.0, 0.0};
    std::vector<int> idx(2);
    const int n = get_unique(x.data(), y.data(), z.data(), idx.data(), 2);
    EXPECT_EQ(n, 2);
    EXPECT_NE(idx[0], idx[1]);
}

TEST(GetUnique, DegenerateAxisDoesNotOverflow)
{
    // planar set: z identically constant. The old absolute-coordinate cell key
    // divided by a 1e-30 tolerance and overflowed long long (UB/crash).
    std::vector<double> x = {0.0, 1e-12, 2.0, 2.0};
    std::vector<double> y = {0.0, 0.0, 0.0, 0.0};
    std::vector<double> z = {7.0, 7.0, 7.0, 7.0};
    std::vector<int> idx(4);
    const int n = get_unique(x.data(), y.data(), z.data(), idx.data(), 4);
    EXPECT_EQ(n, 2); // {p0,p1} and {p2,p3}
}

TEST(GetUnique, LargeOffsetSmallExtentDoesNotOverflow)
{
    // all points near 1e6 with a 1e-3 extent; the cell key must be relative to
    // the axis minimum, not the absolute coordinate.
    std::vector<double> x = {1.0e6, 1.0e6 + 1e-13, 1.0e6 + 1.0e-3};
    std::vector<double> y(3, -2.0e6);
    std::vector<double> z(3, 3.0e6);
    std::vector<int> idx(3);
    const int n = get_unique(x.data(), y.data(), z.data(), idx.data(), 3);
    EXPECT_EQ(n, 2);
    EXPECT_EQ(idx[0], idx[1]);
    EXPECT_NE(idx[0], idx[2]);
}

TEST(GetUnique, AllCoincidentSinglePoint)
{
    std::vector<double> x(10, 3.0), y(10, 4.0), z(10, 5.0);
    std::vector<int> idx(10);
    const int n = get_unique(x.data(), y.data(), z.data(), idx.data(), 10);
    EXPECT_EQ(n, 1);
    for(int i = 0; i < 10; ++i) EXPECT_EQ(idx[i], 0);
}

TEST(GetUnique, EmptyIsSafe)
{
    std::vector<double> x(1, 0.0), y(1, 0.0), z(1, 0.0);
    std::vector<int> idx(1);
    EXPECT_EQ(get_unique(x.data(), y.data(), z.data(), idx.data(), 0), 0);
}

// The tolerance derived from the bounding box is set by the LARGEST coordinate
// in the array, so a domain that mixes scales -- a 1e3-size interior plus
// infinite-element nodes out at 2e5 -- judges its fine interior points by a
// tolerance the far field chose. These points are ~0.5 apart, far below any
// mesh spacing but far above round-off, and must stay distinct.
TEST(GetUnique, MixedMagnitudeKeepsFineInteriorPointsDistinct)
{
    std::vector<double> x{0.0, 0.5, 1.0, 223136.0, -223136.0};
    std::vector<double> y(5, 0.0), z(5, 0.0);
    std::vector<int> idx(5, -1);

    const int n = WaveSem3D::get_unique(x.data(), y.data(), z.data(), idx.data(), 5);
    EXPECT_EQ(n, 5) << "distinct points were merged";
    for (int i = 0; i < 5; ++i) {
        for (int j = i + 1; j < 5; ++j) {
            EXPECT_NE(idx[i], idx[j]) << "points " << i << " and " << j << " merged";
        }
    }
}

// An explicit tolerance overrides the bounding-box heuristic; this is what the
// mesher passes so that every rank uses the same value regardless of which
// elements it happens to own.
TEST(GetUnique, ExplicitToleranceIsHonoured)
{
    std::vector<double> x{0.0, 1.0e-3, 5.0};
    std::vector<double> y(3, 0.0), z(3, 0.0);
    std::vector<int> idx(3, -1);

    // loose: the first two merge
    int n = WaveSem3D::get_unique(x.data(), y.data(), z.data(), idx.data(), 3, 1.0e-2);
    EXPECT_EQ(n, 2);
    EXPECT_EQ(idx[0], idx[1]);

    // tight: all three stay distinct
    std::fill(idx.begin(), idx.end(), -1);
    n = WaveSem3D::get_unique(x.data(), y.data(), z.data(), idx.data(), 3, 1.0e-9);
    EXPECT_EQ(n, 3);
    EXPECT_NE(idx[0], idx[1]);
}
