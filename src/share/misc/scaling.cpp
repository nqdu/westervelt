#include "share/misc/scaling.hpp"
#include "share/io/IO.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>

namespace WaveSem3D
{

/**
 * @brief read the [scaling] block of config.yaml
 *
 * A missing file or a missing key leaves that factor at 1, so a config without
 * a [scaling] block gives identity scaling rather than an error.
 */
MaterialScaling read_scaling_from_config()
{
    MaterialScaling s;
    try {
        YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);
        YAML::Node sc = config["scaling"];
        if(sc) {
            if(sc["density"]) s.density = sc["density"].as<Real>();
            if(sc["modulus"]) s.modulus = sc["modulus"].as<Real>();
            if(sc["force"])   s.force   = sc["force"].as<Real>();
            if(sc["cv"])      s.cv      = sc["cv"].as<Real>();
            if(sc["k"])       s.k       = sc["k"].as<Real>();
            if(sc["alpha_T"]) s.alpha_T = sc["alpha_T"].as<Real>();
            if(sc["temperature"]) s.temperature = sc["temperature"].as<Real>();
        }
    }
    catch(const std::exception &) {
        // no config file / no [scaling] section: keep unit scaling (no-op)
    }
    return s;
}

/**
 * @brief derived nondimensionalization factors for the heat equation
 *
 * See HeatScaling in scaling.hpp for the derivation. These are fixed by the
 * requirement that the heat equation keep its form under the same time scale
 * the wave solvers already use, so they are not free parameters.
 *
 * @param s            factors read from config.yaml [scaling]
 * @param scale_length mesh.SCALE_LENGTH
 */
HeatScaling heat_scales(const MaterialScaling &s, Real scale_length)
{
    HeatScaling h;

    // the wave time scale T = L / sqrt(modulus/density), which dt is already in
    const Real rho_c = s.density * s.cv;
    const Real inv_T = std::sqrt(s.modulus / s.density) / scale_length;

    h.rhocv = rho_c;
    h.k     = rho_c * scale_length * scale_length * inv_T * s.k;
    h.Q     = rho_c * s.temperature *
              scale_length * scale_length * scale_length * inv_T;

    return h;
}

} // namespace WaveSem3D
