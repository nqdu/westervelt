#ifndef _WSEM_SCALING_H
#define _WSEM_SCALING_H

#include "numerical.hpp"

#include <string>

namespace WaveSem3D
{

// Nondimensionalization factors, read from config.yaml [scaling].
//
// This lives in `shared` rather than `database` because both the material
// database and the source machinery in `mesh` need it, and mesh cannot depend
// on database.
struct MaterialScaling {
    Real density     = 1;   // SCALE_RHO
    Real modulus     = 1;   // SCALE_MODULUS
    Real force       = 1;   // SCALE_FORCE
    Real cv          = 1;   // specific heat capacity, J/kg/K
    Real temperature = 1;   // temperature scale Theta, K (1 => theta is in K)
    Real k           = 1;   // extra multiplier on the *derived* conductivity
                            // scale, see heat_scales() -- not W/m/K
    Real G           = 6.67430e-11; // Newton's constant, m^3/kg/s^2, physical
                            // (nondimensionalized by the gravity solver with
                            // G' = G rho*^2 L^2 / M*)
};

// Load the [scaling] block from config.yaml. A missing file or missing key
// falls back to unit (no-op) scaling, so callers never need to guard.
MaterialScaling read_scaling_from_config();

// Derived nondimensionalization factors for the heat equation.
//
// The codebase's time scale is the one the wave solvers already use,
//     T = L / V,   V = sqrt(modulus / density),
// and dt is expressed in it. Requiring
//     rho*cv dtheta/dt = div(k grad theta) + s
// to keep its form under x = L x', t = T t', theta = Theta theta' then fixes the
// conductivity and source scales completely -- they are not free parameters:
//
//     SCALE_K = (rho cv)_s L^2 / T = cv_s * L * sqrt(density_s * modulus_s)
//     SCALE_Q = (rho cv)_s Theta L^3 / T
//             = cv_s * Theta * L^2 * sqrt(density_s * modulus_s)
//
// and the thermal expansion coefficient, which turns a temperature into a
// strain (gamma*theta = 3*kappa*alpha*theta is a stress), must scale as
//
//     SCALE_ALPHA = 1 / Theta
//
// scaling.k survives only as an explicit multiplier on SCALE_K for anyone who
// wants to override it; it is 1 in every shipped config.
struct HeatScaling {
    Real rhocv = 1;  // volumetric heat capacity, J/m^3/K
    Real k     = 1;  // thermal conductivity, W/m/K
    Real Q     = 1;  // point heat injection rate, W
    Real alpha = 1;  // thermal expansion coefficient, 1/K
};

// @param s            factors read from config.yaml [scaling]
// @param scale_length mesh.SCALE_LENGTH; it can be *derived* from the mesh
//        extent, so it must be passed in rather than re-read from mesh.yaml
HeatScaling heat_scales(const MaterialScaling &s, Real scale_length);

// Stops (std::runtime_error) unless the units are ones the heat equation is solved
// correctly in; `who` names the program in the message.
//
// The heat solver keeps dt, t0 and the source times in seconds, so the time unit
//     T = L sqrt(density/modulus)   must be 1.
// With `coupled`, the momentum and the heat equation exchange energy, which must be
// the same unit in both, and the temperature is not rescaled on input or output:
//     force L = modulus,   density cv temperature^2 = modulus,   temperature = 1.
// Each to 1e-5 relative, so that single-precision factors pass.
void check_heat_units(const MaterialScaling &s, Real scale_length, bool coupled,
                      const std::string &who);

} // namespace WaveSem3D

#endif // _WSEM_SCALING_H
