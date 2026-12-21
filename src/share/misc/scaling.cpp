#include "share/misc/scaling.hpp"
#include "share/io/IO.hpp"

#include <fmt/format.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <stdexcept>

namespace WaveSem3D
{

/**
 * @brief read the [scaling] block of config.yaml
 *
 * A missing file or a missing key leaves that factor at 1, so a config without
 * a [scaling] block gives identity scaling rather than an error.
 *
 * The one key that IS an error is `alpha_T`. It used to hold the thermal
 * expansion coefficient for the whole run; alpha is now a per-point heat model
 * property (MaterialHeat::xalpha_T), and its nondimensional scale is derived
 * from `temperature`. Ignoring a leftover key would be the worst outcome: a
 * user setting `alpha_T: 0` to switch the coupling off would get a fully
 * coupled run with no warning.
 */
MaterialScaling read_scaling_from_config()
{
    MaterialScaling s;
    bool stale_alpha = false;
    try {
        YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);
        YAML::Node sc = config["scaling"];
        if(sc) {
            if(sc["density"]) s.density = sc["density"].as<Real>();
            if(sc["modulus"]) s.modulus = sc["modulus"].as<Real>();
            if(sc["force"])   s.force   = sc["force"].as<Real>();
            if(sc["cv"])      s.cv      = sc["cv"].as<Real>();
            if(sc["k"])       s.k       = sc["k"].as<Real>();
            if(sc["G"])       s.G       = sc["G"].as<Real>();
            if(sc["temperature"]) s.temperature = sc["temperature"].as<Real>();
            stale_alpha = static_cast<bool>(sc["alpha_T"]);
        }
    }
    catch(const std::exception &) {
        // no config file / no [scaling] section: keep unit scaling (no-op)
    }

    // outside the try, which would otherwise swallow it
    if(stale_alpha) {
        throw std::runtime_error(
            "config.yaml error: scaling.alpha_T is no longer read. The thermal "
            "expansion coefficient is now the last field of each domain entry's heat "
            "model (\"3 0 rhocv k alpha\" or \"3 1 rhocv kx ky kz alpha\"); its scale "
            "is derived from scaling.temperature. Delete the key and move the value "
            "there.");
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
    h.alpha = 1 / s.temperature;

    return h;
}

/**
 * @brief stop unless the units suit the heat equation; see scaling.hpp for the rule
 *
 * @param s            the factors of the run (the database's density and modulus)
 * @param scale_length mesh.SCALE_LENGTH
 * @param coupled      also check what the thermo-mechanical coupling needs
 * @param who          name of the program, for the message
 */
void check_heat_units(const MaterialScaling &s, Real scale_length, bool coupled,
                      const std::string &who)
{
    const double time = scale_length * std::sqrt((double)s.density / s.modulus);
    const double force = (double)s.force * scale_length / s.modulus;
    const double energy = (double)s.density * s.cv * s.temperature * s.temperature / s.modulus;
    const double theta = s.temperature;
    auto off = [](double x) { return !(std::fabs(x - 1) <= 1e-5); };

    if(!off(time) && !(coupled && (off(force) || off(energy) || off(theta)))) return;

    std::string msg = fmt::format(
        "{}: the scaling factors of mesh.yaml and config.yaml are not consistent, and would "
        "give wrong results. Each of these must be 1 (to 1e-5):\n"
        "  time unit, scaling_length * sqrt(density / modulus)  = {:.6g}\n", who, time);
    if(coupled) {
        msg += fmt::format(
            "  force * scaling_length / modulus                     = {:.6g}\n"
            "  density * cv * temperature^2 / modulus               = {:.6g}\n"
            "  temperature                                          = {:.6g}\n",
            force, energy, theta);
    }
    throw std::runtime_error(msg + "See \"Units and scaling\" in docs/mesh.md; all factors "
                                   "equal to 1 always works.");
}

} // namespace WaveSem3D
