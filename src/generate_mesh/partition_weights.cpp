#include "generate_mesh/partition_weights.hpp"
#include "mesh/MaterialType.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace WaveSem3D {

namespace {

[[noreturn]] void bad_section(const std::string &what)
{
    throw std::runtime_error("mesh.yaml, section partition: " + what);
}

double read_positive(const YAML::Node &node, const std::string &key)
{
    double value = 0;
    if(!node.IsScalar() || !YAML::convert<double>::decode(node, value)) {
        bad_section(key + " must be a number");
    }
    if(!(std::isfinite(value) && value > 0)) {
        bad_section(fmt::format("{} = {} must be positive and finite", key, value));
    }
    return value;
}

// read a map of numbers into the given variables; a key not listed is an error
void read_map(const YAML::Node &node, const std::string &name,
              std::initializer_list<std::pair<const char*, double*>> entries)
{
    if(!node.IsMap()) bad_section(name + " must be a map");
    for(const auto &item : node) {
        const auto key = item.first.as<std::string>();
        const auto it = std::find_if(entries.begin(), entries.end(),
                                     [&](const auto &e) { return key == e.first; });
        if(it == entries.end()) bad_section("unknown key " + name + "." + key);
        *it->second = read_positive(item.second, name + "." + key);
    }
}

} // namespace

PartitionWeights PartitionWeights::
from_yaml(const YAML::Node &config, bool external_mesh)
{
    PartitionWeights w;
    const YAML::Node section = config["partition"];
    if(!section || section.IsNull()) return w;
    if(!section.IsMap()) bad_section("must be a map");

    for(const auto &item : section) {
        const auto key = item.first.as<std::string>();
        const YAML::Node &value = item.second;
        if(key == "use_external_weights") {
            if(!value.IsScalar() || !YAML::convert<bool>::decode(value, w.use_external)) {
                bad_section(key + " must be true or false");
            }
        }
        else if(key == "weights") {
            read_map(value, key, {{"fluid", &w.fluid}, {"solid", &w.solid}, {"porous", &w.porous},
                                  {"gravity", &w.gravity}, {"default", &w.other}});
        }
        else if(key == "pml_factor") {
            if(value.IsMap()) read_map(value, key, {{"fluid", &w.pml_fluid}, {"solid", &w.pml_solid}});
            else w.pml_fluid = w.pml_solid = read_positive(value, key);
        }
        else if(key == "coupling_factor") w.coupling = read_positive(value, key);
        else bad_section("unknown key " + key);
    }

    if(w.use_external && !external_mesh) {
        bad_section("use_external_weights needs an imported mesh (external: true)");
    }
    return w;
}

std::vector<double> PartitionWeights::
compute(const std::vector<int> &material_type, const std::vector<uint8_t> &is_pml,
        View<const int,2> discon_elems) const
{
    const size_t nelmnts = material_type.size();
    std::vector<double> weights(nelmnts);
    for(size_t ielem = 0; ielem < nelmnts; ielem ++) {
        double w = other;
        switch(material_type[ielem]) {
        case (int) MaterialType::FLUID :   w = fluid;   break;
        case (int) MaterialType::SOLID :   w = solid;   break;
        case (int) MaterialType::POROUS :  w = porous;  break;
        case (int) MaterialType::GRAVITY : w = gravity; break;
        default: break;
        }
        if(is_pml[ielem]) {
            w *= material_type[ielem] == (int) MaterialType::FLUID ? pml_fluid : pml_solid;
        }
        weights[ielem] = w;
    }

    for(size_t i = 0; i < (size_t)discon_elems.extent(0); i ++) {
        const int ielem1 = discon_elems(i,0), ielem2 = discon_elems(i,1);
        if(material_type[ielem1] != material_type[ielem2]) {
            weights[ielem1] *= coupling;
            weights[ielem2] *= coupling;
        }
    }
    return weights;
}

std::string PartitionWeights::
summary() const
{
    return fmt::format("fluid {} solid {} porous {} gravity {} default {} "
                       "pml fluid x{} solid x{} coupling x{}",
                       fluid, solid, porous, gravity, other, pml_fluid, pml_solid, coupling);
}

std::vector<double>
read_external_weights(const std::string &filename, int nelmnts)
{
    auto fail = [&](const std::string &what) {
        throw std::runtime_error(filename + ": " + what);
    };

    std::ifstream fio(filename);
    if(!fio.is_open()) fail("cannot open the file that use_external_weights asks for");

    int64_t n = 0;
    if(!(fio >> n)) fail("the first line must be the number of elements");
    if(n != nelmnts) fail(fmt::format("{} elements, but the mesh has {}", n, nelmnts));

    std::vector<double> weights(nelmnts);
    for(int ielem = 0; ielem < nelmnts; ielem ++) {
        int64_t index = -1;
        if(!(fio >> weights[ielem] >> index)) {
            fail(fmt::format("cannot read a weight and an index for element {} of {}", ielem, nelmnts));
        }
        if(index != ielem) fail(fmt::format("found element {} where {} should be", index, ielem));
        if(!(std::isfinite(weights[ielem]) && weights[ielem] > 0)) {
            fail(fmt::format("weight {} of element {} must be positive and finite", weights[ielem], ielem));
        }
    }
    std::string extra;
    if(fio >> extra) fail(fmt::format("more data after the {} elements", nelmnts));
    return weights;
}

std::vector<int64_t>
integer_weights(const std::vector<double> &weights)
{
    if(weights.empty()) return {};
    const auto [lo, hi] = std::minmax_element(weights.begin(), weights.end());
    if(*hi / *lo > 1e6) {
        throw std::runtime_error(fmt::format(
            "partition weights span {} to {}: the largest may be at most 1e6 times the smallest",
            *lo, *hi));
    }
    const double scale = (*lo >= 1 && *lo <= 1000) ? 10 : 10 / *lo;
    std::vector<int64_t> units(weights.size());
    std::transform(weights.begin(), weights.end(), units.begin(), [scale](double w) {
        return std::max<int64_t>(1, std::lround(scale * w));
    });
    return units;
}

} // namespace WaveSem3D
