#include "gtest/gtest.h"
#include "share/quadrature/libgll.hpp"
#include "share/mpi/mpi.hpp"
#include "tensor.hpp"
#include "mesh/Mesh.hpp"
#include "mesh/MaterialType.hpp"
#include "constants.hpp"

#include <vector>
#include <array>

using namespace WaveSem3D;
using namespace constants;

namespace {

// skelcoord data for one unit-cube element
const int N = 1 * NCTRLEM * NDIM; // one element
double skel_data[N] = {0};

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
