// The `partition` section of mesh.yaml and MESH/external_weights.dat
// (generate_mesh/partition_weights.hpp).

#include "generate_mesh/partition_weights.hpp"
#include "mesh/MaterialType.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace WaveSem3D;

namespace {

constexpr int FLUID = (int) MaterialType::FLUID, SOLID = (int) MaterialType::SOLID;
constexpr int POROUS = (int) MaterialType::POROUS, GRAVITY = (int) MaterialType::GRAVITY;

#ifdef WSEM_USE_CURVSYS
constexpr double FLUID_PML = 2.5, SOLID_PML = 2.0;
#else
constexpr double FLUID_PML = 1.5, SOLID_PML = 1.5;
#endif

PartitionWeights parse(const std::string &text, bool external = false)
{
    return PartitionWeights::from_yaml(YAML::Load(text), external);
}

// the message of the std::runtime_error f throws, empty if it does not throw
template<class F> std::string error_of(F f)
{
    try { f(); }
    catch(const std::runtime_error &e) { return e.what(); }
    return "";
}

std::string file_error(const std::string &content, int nelmnts)
{
    const std::string name = "tmp_external_weights.dat";
    std::ofstream(name) << content;
    const std::string error = error_of([&] { read_external_weights(name, nelmnts); });
    std::remove(name.c_str());
    return error;
}

// every kind of element once, in and out of the PML, plus a fluid-solid and a
// solid-solid pair
struct Elements {
    std::vector<int> type = {FLUID, SOLID, POROUS, GRAVITY, FLUID, SOLID, POROUS, GRAVITY,
                             FLUID, SOLID, SOLID, SOLID};
    std::vector<uint8_t> pml = {0,0,0,0, 1,1,1,1, 0,0, 0,0};
    std::vector<int> pairs = {8,9, 10,11};
    std::vector<double> weights(const PartitionWeights &w) const
    { return w.compute(type, pml, View<const int,2>(pairs.data(), 2, 2)); }
};

} // namespace

// The defaults given in docs/mesh.md: a change here changes the partition of every mesh
// without a `partition` section.
TEST(PartitionWeights, MissingSectionGivesTheDefaults)
{
    const Elements mesh;
    const std::vector<double> base = {10, 12, 30, 5};
    std::vector<int64_t> expected;
    for(size_t e = 0; e < mesh.type.size(); ++e) {
        double w = mesh.type[e] == FLUID ? base[0] : mesh.type[e] == SOLID ? base[1]
                 : mesh.type[e] == POROUS ? base[2] : base[3];
        if(mesh.pml[e]) w *= mesh.type[e] == FLUID ? FLUID_PML : SOLID_PML;
        if(e == 8 || e == 9) w *= 1.2;
        expected.push_back(std::lround(10.0 * w));
    }
    for(const char *text : {"external: false", "partition:", "partition: {}",
                            "partition: {use_external_weights: false}"}) {
        SCOPED_TRACE(text);
        EXPECT_EQ(integer_weights(mesh.weights(parse(text))), expected);
        EXPECT_FALSE(parse(text, true).use_external);
    }
}

TEST(PartitionWeights, ReadsEveryKey)
{
    const auto w = parse(R"(
partition:
  weights: {fluid: 11, solid: 12.5, porous: 13, gravity: 14, default: 15}
  pml_factor: {fluid: 6, solid: 4}
  coupling_factor: 1.5
)");
    EXPECT_EQ(w.other, 15);
    const std::vector<double> expected = {11, 12.5, 13, 14, 66, 50, 52, 56, 16.5, 18.75, 12.5, 12.5};
    EXPECT_EQ(Elements().weights(w), expected);
}

TEST(PartitionWeights, MissingKeysKeepTheirDefault)
{
    auto w = parse("partition: {weights: {solid: 14}}");
    EXPECT_EQ(w.solid, 14);
    EXPECT_EQ(w.fluid, 10);
    EXPECT_EQ(w.pml_solid, SOLID_PML);

    w = parse("partition: {pml_factor: {solid: 4}}");
    EXPECT_EQ(w.pml_solid, 4);
    EXPECT_EQ(w.pml_fluid, FLUID_PML);

    w = parse("partition: {pml_factor: 2.5}");
    EXPECT_EQ(w.pml_solid, 2.5);
    EXPECT_EQ(w.pml_fluid, 2.5);
}

TEST(PartitionWeights, RejectsBadSections)
{
    for(const char *section : {"{weight: {solid: 14}}", "{weights: {rock: 14}}", "{pml_factor: {elastic: 4}}",
                               "{weights: {solid: 0}}", "{weights: {solid: -1}}", "{weights: {solid: .nan}}",
                               "{weights: {solid: .inf}}", "{weights: {solid: heavy}}", "{weights: 14}",
                               "{pml_factor: [3, 4]}", "{coupling_factor: }", "{use_external_weights: maybe}",
                               "14"}) {
        SCOPED_TRACE(section);
        EXPECT_NE(error_of([&] { parse(std::string("partition: ") + section, true); }), "");
    }
}

TEST(PartitionWeights, ExternalWeightsNeedAnImportedMesh)
{
    const char *text = "partition: {use_external_weights: true}";
    EXPECT_TRUE(parse(text, true).use_external);
    EXPECT_NE(error_of([&] { parse(text, false); }).find("external: true"), std::string::npos);
}

TEST(PartitionWeights, ReadsTheWeightFile)
{
    const std::string name = "tmp_external_weights.dat";
    std::ofstream(name) << "3\n10 0\n17.6 1\n5.5e1 2\n";
    EXPECT_EQ(read_external_weights(name, 3), (std::vector<double>{10, 17.6, 55}));
    std::remove(name.c_str());
}

TEST(PartitionWeights, RejectsBadWeightFiles)
{
    EXPECT_NE(error_of([] { read_external_weights("no_such_file.dat", 1); }).find("cannot open"), std::string::npos);
    EXPECT_NE(file_error("2\n1 0\n1 1\n", 3).find("the mesh has 3"), std::string::npos);
    EXPECT_NE(file_error("3\n1 0\n1 1\n", 3).find("element 2 of 3"), std::string::npos);
    EXPECT_NE(file_error("2\n1 1\n1 0\n", 2).find("found element 1 where 0"), std::string::npos);
    EXPECT_NE(file_error("2\n1 0\n0 1\n", 2).find("positive"), std::string::npos);
    EXPECT_NE(file_error("2\n1 0\n-3 1\n", 2).find("positive"), std::string::npos);
    EXPECT_NE(file_error("2\n1 0\n1 1\n1 2\n", 2).find("more data"), std::string::npos);
    EXPECT_NE(file_error("", 2), "");
    EXPECT_NE(file_error("2\nheavy 0\n1 1\n", 2), "");
}

// weights in seconds, or in millions, must not collapse onto a few integers
TEST(PartitionWeights, IntegerWeightsKeepRatiosOnAnyScale)
{
    EXPECT_EQ(integer_weights({10, 19.2, 88}), (std::vector<int64_t>{100, 192, 880}));
    for(double unit : {1e-7, 1e-3, 1e7}) {
        EXPECT_EQ(integer_weights({1.0*unit, 1.6*unit, 5.5*unit}), (std::vector<int64_t>{10, 16, 55})) << unit;
    }
    EXPECT_NE(error_of([] { integer_weights({1, 2e6}); }), "");
    EXPECT_TRUE(integer_weights({}).empty());
}
