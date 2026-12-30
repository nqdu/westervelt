// xgen_database on a mesh with water, an isotropic solid and an anisotropic solid: the
// whole solid is stored as anisotropic, the isotropic layer with its equivalent cij. A
// fluid must not turn the anisotropy off.
//
//     integration_mixed_solids --setup <directory>
//     xmesh3D ; xgen_database
//     integration_mixed_solids
// The mesh is a column of 2x2x4 elements: tag 1 (anisotropic) at the bottom, two layers
// of tag 2 (isotropic), tag 0 (water) on top.

#include "database/database.hpp"
#include "mesh/Mesh.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

using namespace WaveSem3D;
using constants::NGLLEM;

namespace {

constexpr double RHO = 2.0, VP = 3.0, VS = 1.5;

// 21 different moduli, with a dominant diagonal
std::array<double,21> anisotropic_moduli()
{
    std::array<double,21> c{};
    for(int i = 0; i < 21; i ++) c[i] = 0.1 + 0.01 * i;
    for(int i : {0, 6, 11}) c[i] += 20;
    for(int i : {15, 18, 20}) c[i] += 5;
    return c;
}

std::array<double,21> isotropic_moduli()
{
    const double c11 = RHO * VP * VP, mu = RHO * VS * VS, lambda = c11 - 2 * mu;
    std::array<double,21> c{};
    for(int i : {0, 6, 11}) c[i] = c11;
    for(int i : {1, 2, 7}) c[i] = lambda;
    for(int i : {15, 18, 20}) c[i] = mu;
    return c;
}

void setup_case()
{
    const int nx = 2, nz = 4;
    auto node = [&](int i, int j, int k) { return (k * (nx + 1) + j) * (nx + 1) + i; };
    std::string mesh = fmt::format("{} {}\n", nx * nx * nz, (nx + 1) * (nx + 1) * (nz + 1));
    for(int k = 0; k <= nz; ++k)
    for(int j = 0; j <= nx; ++j)
    for(int i = 0; i <= nx; ++i) mesh += fmt::format("{}. {}. {}.\n", i, j, k);
    std::string mat = "3\n0\n1\n1\n", top;
    int ielem = 0;
    for(int k = 0; k < nz; ++k)
    for(int j = 0; j < nx; ++j)
    for(int i = 0; i < nx; ++i, ++ielem) {
        mesh += fmt::format("{} {} {} {} {} {} {} {}\n",
                            node(i,j,k), node(i+1,j,k), node(i+1,j+1,k), node(i,j+1,k),
                            node(i,j,k+1), node(i+1,j,k+1), node(i+1,j+1,k+1), node(i,j+1,k+1));
        mat += fmt::format("{} {}\n", k == 0 ? 1 : (k == nz - 1 ? 0 : 2), ielem);
        if(k == nz - 1) top += fmt::format("{} 5\n", ielem);
    }
    for(const char *dir : {"MESH", "DATA", "OUTPUT_FILES"}) std::filesystem::create_directories(dir);
    std::ofstream("MESH/external_mesh.dat") << mesh;
    std::ofstream("MESH/external_material.dat") << mat;
    std::ofstream("MESH/external_free_surface.dat") << nx * nx << "\n" << top;
    std::ofstream("MESH/external_boundary_groups.dat") << "external_free_surface.dat\n";
    std::ofstream("DATA/mesh.yaml") << "external: true\ngrid:\n  scaling_length: 1.0\n";

    std::string aniso = fmt::format("2 0 {}", RHO);
    for(double c : anisotropic_moduli()) aniso += fmt::format(" {}", c);
    std::ofstream("DATA/config.yaml") << fmt::format(
        "materials:\n  domain:\n"
        "    - {{tag: 0, fileorstr: \"0 0 1.0 2.0\", type: \"str\"}}\n"
        "    - {{tag: 1, fileorstr: \"{}\", type: \"str\"}}\n"
        "    - {{tag: 2, fileorstr: \"1 0 {} {} {}\", type: \"str\"}}\n"
        "  pml: {{f0: 2, order: 2, k0: 1.0, k1: 0.0}}\n"
        "  sponge: {{f0: 0.4, order: 2}}\n"
        "scaling: {{density: 1., modulus: 1., force: 1.0}}\n", aniso, RHO, VP, VS);
}

} // namespace

TEST(MixedSolids, IsotropicLayerIsStoredAsCij)
{
    libgll::initialize();
    Mesh mesh;
    mesh.read();
    MaterialDatabase db;
    db.read();
    const auto *solid = dynamic_cast<const MaterialSolid*>(db.get(MaterialType::SOLID));
    ASSERT_NE(solid, nullptr);
    ASSERT_TRUE(solid->ANISOTROPY);

    const int offset = mesh.elem_offset[static_cast<int>(MaterialType::SOLID)];
    int count[3] = {0, 0, 0};
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
        const int tag = mesh.elem_mat_id[ielem];
        count[tag] ++;
        if(tag == 0) continue;
        const auto expected = tag == 1 ? anisotropic_moduli() : isotropic_moduli();
        for(int q = 0; q < NGLLEM; q ++) {
            for(int i = 0; i < 21; i ++) {
                ASSERT_NEAR(solid->xcij(ielem - offset, i, q), expected[i], 1e-5) << "tag " << tag;
            }
            if(tag == 2) { ASSERT_NEAR(solid->xmu(ielem - offset, q), RHO * VS * VS, 1e-5); }
        }
    }
    EXPECT_EQ(count[0], 4);
    EXPECT_EQ(count[1], 4);
    EXPECT_EQ(count[2], 8);
}

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    int rc = 0;
    if(argc == 3 && std::strcmp(argv[1], "--setup") == 0) {
        std::filesystem::create_directories(argv[2]);
        std::filesystem::current_path(argv[2]);
        setup_case();
    }
    else {
        ::testing::InitGoogleTest(&argc, argv);
        rc = RUN_ALL_TESTS();
    }
    mpi::finalize();
    return rc;
}
