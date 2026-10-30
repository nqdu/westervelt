#include "cube2sph/cube2sph.hpp"
#include "share/mpi/mpi.hpp"

#include <fmt/base.h>

#include <cmath>
#include <algorithm>
#include <vector>

namespace WaveSem3D {

static int find_idom(double r0_m) {
    // PREM discontinuities in meters (from prem_discont, multiplied by 1000)
    const std::vector<double> discont = {
        6371.0e3, 6356.0e3, 6346.6e3, 6291.0e3, 6151.0e3,
        5971.0e3, 5771.0e3, 5701.0e3, 5600.0e3, 3630.0e3,
        3480.0e3, 1221.5e3
    };
    const int n = static_cast<int>(discont.size());

    // find i such that discont[i] >= r0 > discont[i+1]; index->idom = i+1 (1-based)
    for (int i = 0; i < n; ++i) {
        double upper = discont[i];
        double lower = (i + 1 < n) ? discont[i + 1] : 0.0;
        if (r0_m <= upper && r0_m > lower) return i + 1;
    }
    // if outside range: if r0_m > surface return 1, if below center return n
    if (r0_m > discont[0]) return 1;
    return n;
}

static double prem_density(double r0_m) {
    double r_km = r0_m / 1000.0;
    double x_prem = r_km / 6371.0;
    int idom = find_idom(r0_m);

    double ro_prem = 0.0;

    switch (idom) {
        case 1: // upper crust
            ro_prem = 2.6;
            break;
        case 2: // lower crust
            ro_prem = 2.9;
            break;
        case 3: // upper mantle
            ro_prem = 2.691  + 0.6924 * x_prem;
            break;
        case 4:
            ro_prem = 2.691  + 0.6924 * x_prem;
            break;
        case 5:
            ro_prem = 7.1089 - 3.8045 * x_prem;
            break;
        case 6:
            ro_prem = 11.2494 - 8.0298 * x_prem;
            break;
        case 7:
            ro_prem = 5.3197 - 1.4836 * x_prem;
            break;
        case 8:
            ro_prem = 7.9565 - 6.4761 * x_prem + 5.5283 * x_prem * x_prem - 3.0807 * x_prem * x_prem * x_prem;
            break;
        case 9:
            ro_prem = 7.9565 - 6.4761 * x_prem + 5.5283 * x_prem * x_prem - 3.0807 * x_prem * x_prem * x_prem;
            break;
        case 10:
            ro_prem = 7.9565 - 6.4761 * x_prem + 5.5283 * x_prem * x_prem - 3.0807 * x_prem * x_prem * x_prem;
            break;
        case 11: // outer core
            ro_prem = 12.5815 - 1.2638 * x_prem - 3.6426 * x_prem * x_prem - 5.5281 * x_prem * x_prem * x_prem;
            break;
        case 12: // inner core
            ro_prem = 13.0885 - 8.8381 * x_prem * x_prem;
            break;
        default:
            ro_prem = 0.0;
    }

    // prem_sub returns ro_prem * 1000. (kg/m^3)
    return ro_prem * 1000.0;
}

/**
 * @brief flattening f(r) inside the body, from Clairaut's equation with
 *        Radau's approximation, scaled to surface_flattening at r = R
 *
 *   eta(r) = 25/4 (1 - q(r))^2 - 1,   q(r) = int_0^r rho r'^4 dr' / (r^2 int_0^r rho r'^2 dr')
 *   f(r)   = f_surface exp(-int_r^R eta(r')/r' dr')
 *
 * on N points uniform in r/R from 0 (centre) to 1 (surface). At the centre
 * q -> 3/5 for any regular density, so eta -> 0 and
 * eta/r -> 0. The density is PREM's (radius scaled to the body's), so the
 * shape of the profile is the Earth's; only its surface value comes from
 * surface_flattening.
 */
void Cube2SphTransformer::create_ellipticity_profile_() {
    const int N = 640;
    const double dr = 1. / (N - 1.);
    normalized_radii.resize(N);
    flattening_profile.assign(N, 0.0);

    std::vector<double> eta(N), eta_over_r(N);
    for (int i = 0; i < N; ++i) normalized_radii[i] = i * dr;

    // q(r): running integrals of rho r^4 and rho r^2 from the centre. Each
    // interval is integrated exactly in r with the density at its midpoint, so
    // the first interval gives q = 3/5 as it should (a trapezoid rule gives 1
    // there, and eta/r then blows up at the centre); midpoints also never sit
    // on a density discontinuity.
    double num = 0., den = 0.;
    eta[0] = 0.;               // q -> 3/5 at the centre
    eta_over_r[0] = 0.;        // eta = O(r^2)
    for (int i = 1; i < N; ++i) {
        const double r0 = normalized_radii[i-1], r1 = normalized_radii[i];
        const double rho = prem_density(0.5 * (r0 + r1) * 6371.0 * 1000.0) / 1000.;
        num += rho * (std::pow(r1, 5) - std::pow(r0, 5)) / 5.;
        den += rho * (std::pow(r1, 3) - std::pow(r0, 3)) / 3.;
        const double q = num / (r1 * r1 * den);
        eta[i] = 25. / 4. * (1. - q) * (1. - q) - 1.;
        eta_over_r[i] = eta[i] / r1;
    }

    // Clairaut: integrate eta/r inward from the surface, where f = f_surface
    double integral = 0.;
    flattening_profile[N-1] = surface_flattening;
    for (int i = N - 2; i >= 0; --i) {
        integral += 0.5 * (eta_over_r[i] + eta_over_r[i+1]) * dr;
        flattening_profile[i] = surface_flattening * std::exp(-integral);
    }

    if(mpi::rank() == 0) {
        fmt::print("flattening profile: f = {:e} at the surface, {:e} at the centre\n",
                   flattening_profile[N-1], flattening_profile[0]);
    }
}

/**
 * @brief flattening at normalized radius r/R, linearly interpolated in the
 *        profile (0 when the mesh is not ellipsoidal)
 */
double Cube2SphTransformer::get_ellipticity(double r_norm)  const
{
    if (!ellipsoidal_mesh) return 0.0;

    // normalized_radii is uniform and increasing: 0 (centre) ... 1 (surface)
    const int N = static_cast<int>(normalized_radii.size());
    if (r_norm >= 1.0) return flattening_profile[N-1];
    if (r_norm <= 0.0) return flattening_profile[0];

    const double x = r_norm * (N - 1);
    const int idx = std::min(static_cast<int>(x), N - 2);
    const double t = x - idx;
    return (1. - t) * flattening_profile[idx] + t * flattening_profile[idx + 1];
}

} // namespace WaveSem3D