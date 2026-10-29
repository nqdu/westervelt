#include "gtest/gtest.h"

#include "constants.hpp"
#include "generate_mesh/hex_gmsh_table.hpp"

#include <array>
#include <set>
#include <vector>

using namespace WaveSem3D;

// The table is checked against GMSH's own definition of the element rather
// than against a copy of itself: GMSH gives the corners as points of the
// reference cube, every mid-edge node as the pair of corners it joins, and
// every face centre as the four corners of its face. The expected internal
// slot of a node follows from its position alone.

namespace {

// GMSH corner positions in units of the element edge
const int CORNER[8][3] = {
    {0,0,0}, {1,0,0}, {1,1,0}, {0,1,0},
    {0,0,1}, {1,0,1}, {1,1,1}, {0,1,1}
};

// nodes 8-19
const int EDGE[12][2] = {
    {0,1}, {0,3}, {0,4}, {1,2}, {1,5}, {2,3},
    {2,6}, {3,7}, {4,5}, {4,7}, {5,6}, {6,7}
};

// nodes 20-25
const int FACE[6][4] = {
    {0,3,2,1}, {0,1,5,4}, {0,4,7,3},
    {1,2,6,5}, {2,3,7,6}, {4,5,6,7}
};

// position of every GMSH node, in units of 1/(NCTRL-1) of the element edge
std::vector<std::array<int,3>> gmsh_positions()
{
    const int n = constants::NCTRL - 1;
    std::vector<std::array<int,3>> pos;
    for(int c = 0; c < 8; c ++) {
        pos.push_back({n*CORNER[c][0], n*CORNER[c][1], n*CORNER[c][2]});
    }
    if(constants::NCTRL == 2) return pos;

    // quadratic: the averages below are exact because n == 2
    for(const auto &e : EDGE) {
        std::array<int,3> p{};
        for(int d = 0; d < 3; d ++) p[d] = n*(CORNER[e[0]][d] + CORNER[e[1]][d]) / 2;
        pos.push_back(p);
    }
    for(const auto &f : FACE) {
        std::array<int,3> p{};
        for(int d = 0; d < 3; d ++) {
            int s = 0;
            for(int c = 0; c < 4; c ++) s += CORNER[f[c]][d];
            p[d] = n*s / 4;
        }
        pos.push_back(p);
    }
    pos.push_back({n/2, n/2, n/2});
    return pos;
}

} // namespace

TEST(HexGmshTable, MapsEveryGmshNodeToItsInternalSlot)
{
    const int n = constants::NCTRL;
    const auto pos = gmsh_positions();
    ASSERT_EQ((int)pos.size(), n*n*n);
    ASSERT_EQ((int)(sizeof(HEX_GMSH_TABLE) / sizeof(int)), n*n*n);

    for(int p = 0; p < n*n*n; p ++) {
        const int slot = n*n*pos[p][2] + n*pos[p][1] + pos[p][0];
        EXPECT_EQ(HEX_GMSH_TABLE[p], slot) << "GMSH node " << p;
    }
}

TEST(HexGmshTable, IsAPermutation)
{
    const int n3 = constants::NCTRL * constants::NCTRL * constants::NCTRL;
    std::set<int> seen(HEX_GMSH_TABLE, HEX_GMSH_TABLE + n3);
    EXPECT_EQ((int)seen.size(), n3);
    EXPECT_EQ(*seen.begin(), 0);
    EXPECT_EQ(*seen.rbegin(), n3 - 1);
}
