#ifndef _WSEM_PARTITION_WEIGHTS_H
#define _WSEM_PARTITION_WEIGHTS_H

#include "tensor.hpp"

#include <yaml-cpp/yaml.h>

#include <cstdint>
#include <string>
#include <vector>

namespace WaveSem3D {

/**
 * @brief element weights of the METIS partition, the optional `partition` section
 *        of mesh.yaml
 *
 * A weight is the cost of one element per time step, on any scale: only ratios
 * matter. The defaults were measured for the explicit CPU solvers on Trillium
 * (2 x 96-core EPYC 9655), see benchmarks/partition_weights. GRAVITY, POROUS and
 * `other` were not measured.
 */
struct PartitionWeights
{
    // true: every weight comes from MESH/external_weights.dat (external mesh only)
    bool use_external = false;

    double fluid = 10, solid = 16, porous = 30;
    double gravity = 5;     // vacuum exterior: only the Poisson operator, no mechanical work
    double other = 10;      // key `default`

    // a PML element costs this many regular ones of its material. The curvilinear
    // kernels cost about twice the Cartesian ones. Materials other than the fluid
    // take the solid factor.
#ifdef WSEM_USE_CURVSYS
    double pml_fluid = 5.5, pml_solid = 5.5;
#else
    double pml_fluid = 3.0, pml_solid = 3.0;
#endif

    // the fluid-solid coupling, applied to both elements of a pair. Pairs of the
    // same physics do no extra work in a time step.
    double coupling = 1.2;

    /**
     * @brief read the `partition` section of mesh.yaml; a missing key keeps its default
     * @param config root node of mesh.yaml
     * @param external_mesh the value of `external`
     * @throw std::runtime_error on an unknown key, a bad value, or
     *        use_external_weights with the internal mesher
     */
    static PartitionWeights from_yaml(const YAML::Node &config, bool external_mesh);

    /**
     * @brief weight of every element from the values above
     * @param material_type MaterialType of each element, shape(nelmnts)
     * @param is_pml nonzero in the PML, shape(nelmnts)
     * @param discon_elems element pairs across a material discontinuity, shape(npairs,2)
     */
    std::vector<double> compute(const std::vector<int> &material_type,
                                const std::vector<uint8_t> &is_pml,
                                View<const int,2> discon_elems) const;

    // one line for the mesher log
    std::string summary() const;
};

/**
 * @brief read external_weights.dat: nelmnts, then `weight element_index` per element,
 *        in element order. Each value is the final weight of its element.
 * @throw std::runtime_error if the file is missing, has another number of elements,
 *        is out of order, or holds a weight that is not positive and finite
 */
std::vector<double> read_external_weights(const std::string &filename, int nelmnts);

/**
 * @brief the integer vertex weights METIS takes, always >= 1
 *
 * Ten units per 1.0, so that products like 16 x 1.2 survive. If the smallest weight
 * lies outside [1, 1000], it becomes 10 units instead, which keeps the ratios of
 * weights given on another scale (seconds, say).
 * @throw std::runtime_error if the largest is more than 1e6 times the smallest
 */
std::vector<int64_t> integer_weights(const std::vector<double> &weights);

} // namespace WaveSem3D

#endif // _WSEM_PARTITION_WEIGHTS_H
