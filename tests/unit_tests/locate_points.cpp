#include "gtest/gtest.h"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"
#include "share/mpi/mpi.hpp"
#include "tensor.hpp"
#include "mesh/Mesh.hpp"
#include "mesh/mesh_utils.hpp"
#include "mesh/MaterialType.hpp"
#include "constants.hpp"

#include <cmath>
#include <vector>
#include <array>

using namespace WaveSem3D;
using namespace constants;

namespace {

// skelcoord data for one unit-cube element
const int N = 1 * NCTRLEM * NDIM; // one element

} // namespace

class LocatePointInMeshFixture : public ::testing::Test {
public:
    Mesh mesh;

    void SetUp() override {
        int nmat = (int)MaterialType::SIZE;
        std::vector<MaterialBatch> mat_batches(nmat);

        for(int imat = 0; imat < nmat; imat ++) {
            if(imat == 1) {
                mat_batches[imat].start_index = 0;
                mat_batches[imat].cnt_reg_inner = 1;
            }
        }
        mesh.initialize(1, mat_batches);

        // Fill unit-cube skeleton coordinates
        View<double,3> skel(mesh.skelcoord.data_handle(), 1, NCTRLEM, NDIM);
        for(int iz = 0; iz < NCTRL; iz ++) {
        for(int iy = 0; iy < NCTRL; iy ++) {
        for(int ix = 0; ix < NCTRL; ix ++) {
            int idx = ix + iy * NCTRL + iz * NCTRLSF;
            skel(0,idx,0) = double(ix) / double(NCTRL - 1);
            skel(0,idx,1) = double(iy) / double(NCTRL - 1);
            skel(0,idx,2) = double(iz) / double(NCTRL - 1);
        }}}
    }
};

class MPITestEnvironment : public ::testing::Environment {
public:
    void SetUp() override {
        int initialized;
        MPI_Initialized(&initialized);
        if(!initialized) {
            mpi::initialize(nullptr, nullptr);
        }
        libgll::initialize();
        libgrl::initialize();
    }

    void TearDown() override {
        int finalized;
        MPI_Finalized(&finalized);
        if(!finalized) {
            mpi::finalize();
        }
    }
};

static ::testing::Environment* const mpi_env =
    ::testing::AddGlobalTestEnvironment(new MPITestEnvironment);

TEST_F(LocatePointInMeshFixture, LocatePoints) {
    std::vector<std::array<double,3>> test_points = {
        {0.1,0.1,0.1},
        {0.5,0.5,0.5},
        {0.9,0.9,0.9},
        {0.2,0.3,0.4},
        {0.7,0.6,0.5}
    };

    for(const auto& point : test_points) {
        double xi, eta, gama, dist;
        mesh.get_local_coordinates(
            0, point[0], point[1], point[2],
            xi, eta, gama, dist
        );

        EXPECT_NEAR(dist, 0.0, 1e-7);
        EXPECT_GE(xi, -1.0);
        EXPECT_LE(xi, 1.0);
        EXPECT_GE(eta, -1.0);
        EXPECT_LE(eta, 1.0);
        EXPECT_GE(gama, -1.0);
        EXPECT_LE(gama, 1.0);
    }
}

// One mapped infinite element: a radial prism whose inner and outer skeleton
// planes sit at R_in and 2 R_in, so along its axis the geometry is exactly
// r(gamma) = 2 R_in / (1 - gamma), with the pole at gamma = 1.
class LocateInInfiniteElementFixture : public ::testing::Test {
public:
    Mesh mesh;
    static constexpr double R_in = 100.0;

    void SetUp() override {
        int nmat = (int)MaterialType::SIZE;
        std::vector<MaterialBatch> mat_batches(nmat);
        mat_batches[1].start_index = 0;
        mat_batches[1].cnt_reg_inner = 1;
        mesh.initialize(1, mat_batches);
        mesh.is_inf_elem[0] = 1;
        mesh.inf_inner_radius = R_in;

        View<double,3> skel(mesh.skelcoord.data_handle(), 1, NCTRLEM, NDIM);
        for(int iz = 0; iz < NCTRL; iz ++) {
        for(int iy = 0; iy < NCTRL; iy ++) {
        for(int ix = 0; ix < NCTRL; ix ++) {
            const int idx = ix + iy * NCTRL + iz * NCTRLSF;
            // radial direction is local z: R_in at the inner plane, 2 R_in at
            // the outer one; the lateral half-width is constant
            const double t = double(iz) / double(NCTRL - 1);
            skel(0,idx,0) = R_in * (1.0 + t);
            skel(0,idx,1) = 0.3 * R_in * (2.0 * double(ix) / double(NCTRL - 1) - 1.0);
            skel(0,idx,2) = 0.3 * R_in * (2.0 * double(iy) / double(NCTRL - 1) - 1.0);
        }}}
    }
};

TEST_F(LocateInInfiniteElementFixture, StaysInsideTheNodalSupportAndNeverHitsThePole) {
    const double gama_max = detail::infinite_gamma_max(libgrl::knots[NGLL-1]);

    // r = 2 R_in / (1 - gamma): the first two lie inside the nodal support, the
    // last is far beyond the outermost node and used to be what drove the
    // search onto (or past) the pole
    const std::vector<std::array<double,4>> cases = {
        //  x           y     z     expected gamma (-9 = "clamped, don't care")
        {2.0 * R_in,    0.0,  0.0,  0.0},
        {4.0 * R_in,    0.0,  0.0,  0.5},
        {1.0e9,         0.0,  0.0, -9.0},
    };

    for(const auto &c : cases) {
        double xi, eta, gama, dist;
        mesh.get_local_coordinates(0, c[0], c[1], c[2], xi, eta, gama, dist);

        EXPECT_TRUE(std::isfinite(xi))   << "x = " << c[0];
        EXPECT_TRUE(std::isfinite(eta))  << "x = " << c[0];
        EXPECT_TRUE(std::isfinite(gama)) << "x = " << c[0];
        EXPECT_TRUE(std::isfinite(dist)) << "x = " << c[0];

        // never on or past the pole at gamma = 1
        EXPECT_LE(gama, gama_max + 1e-12) << "x = " << c[0];
        EXPECT_LT(gama, 1.0)              << "x = " << c[0];
        EXPECT_GE(gama, -1.01)            << "x = " << c[0];

        // get_local_coordinates runs a fixed 5 Newton steps with no convergence
        // test, and r(gamma) is strongly nonlinear, so a point well inside the
        // element is approached but not resolved to round-off from the
        // gamma = 0 start: r = 4 R_in lands at gamma = 0.511 instead of 0.500,
        // 2.3% of the radius away. These bounds record that, they are not a
        // statement that the search is accurate.
        if(c[3] > -1.0) {
            EXPECT_NEAR(gama, c[3], 2e-2)          << "x = " << c[0];
            EXPECT_LT(std::abs(dist), 0.03 * c[0]) << "x = " << c[0];
        }
    }
}

TEST(InfiniteGammaMax, StaysBelowThePoleAtEveryOrder) {
    // over the knots a Radau rule can actually produce, the bound sits at or
    // above the nodal support edge and strictly below the pole
    for(double g : {0.0, 0.5, 0.885792, 0.95, 0.99, 0.999, 0.99999}) {
        const double gmax = detail::infinite_gamma_max(g);
        EXPECT_GE(gmax, g)   << "g_last = " << g;
        EXPECT_LT(gmax, 1.0) << "g_last = " << g;
        EXPECT_GT(1.0 - gmax, 0.0) << "g_last = " << g; // map cannot divide by 0
    }

    // and it stays below the pole even for inputs no Radau rule produces, so a
    // degenerate or uninitialised knot table can never drive the map onto it
    for(double g : {1.0, 1.5, 1e9, -0.5}) {
        const double gmax = detail::infinite_gamma_max(g);
        EXPECT_LT(gmax, 1.0)       << "g_last = " << g;
        EXPECT_GT(1.0 - gmax, 0.0) << "g_last = " << g;
    }

    // at the order actually in use the 1% overshoot is what binds, not the cap
    EXPECT_NEAR(detail::infinite_gamma_max(0.885792), 0.885792 * 1.01, 1e-12);
}
