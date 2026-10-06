#include "cube2sph/cube2sph.hpp"

#include <fmt/base.h>

#include <cmath>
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

void Cube2SphTransformer::create_ellipticity_profile_() {
    // Create flattening profile for Earth ellipticity
    // Using PREM flattening values at discontinuities

    // create density files
    const int N = 640;
    normalized_radii.resize(N);
    flattening_earth.resize(N); 
    std::fill(flattening_earth.begin(), flattening_earth.end(), 0.0);
    std::vector<double> rho_vals(N),eta_val(N);
    for (int i = 0; i < N; ++i) {
        double r = i * 1.0 / (N - 1.);
        normalized_radii[i] = r;
        rho_vals[i] = prem_density(r * 6371.0 * 1000.0) / 1000.; // Convert to meters
    }

    // rho profile
    fmt::print("rho profile for ellipticity calculation:\n");
    for (int i = N-1; i >= 0; i -= 40) {
        fmt::print("r={:.6f} rho={:.2f} kg/m^3\n", normalized_radii[i]*6371, rho_vals[i]);
    }

    // compute eta_val 
    // \int^{r}_{0} rho(r') r'^4 dr / (r^2 \int^{r}_{0} rho(r') r'^2 dr)
    const double dr_norm = 1. / (N - 1.);
    for (int i = 0; i < N; ++i) {
        double r = normalized_radii[i];
        double num = 0.0;
        double den = 0.0;
        for (int j = 0; j <= i; ++j) {
            double rj = normalized_radii[j];
            num += rho_vals[j] * rj * rj * rj * rj * dr_norm;
            den += rho_vals[j] * rj * rj * dr_norm;
        }
        
        if (den != 0.0) {
            eta_val[i] = num / (r * r * den);
        } else {
            eta_val[i] = 1.0;
        }

        eta_val[i] = std::pow(1 - eta_val[i],2) * 25. / 4. - 1.;
    }

    // compute flattening profile
    // f = 1/298.257 * exp(-\int^{r}_{radius} eta(r')/r' dr')
    for (int i = 1; i < N-1; ++i) {
        double s = 0.;
        for(int j = i; j <= N - 1; j ++) {
            s += eta_val[j] / normalized_radii[j] * dr_norm;
        }
        flattening_earth[i] = s;
    }
    for (int i = 0; i < N; ++i) {
        flattening_earth[i] = flattening_earth_surface * std::exp(-flattening_earth[i]);
    }   

    fmt::print("flattening profile for ellipticity calculation:\n");
    for (int i = 0; i < N; i += 40) {
        fmt::print("r/R={:.6f} f={:.8e}\n", normalized_radii[i], 1./flattening_earth[i]);
    }
    fmt::print("flattening at surface ={} {}\n", 1./flattening_earth_surface, 1./flattening_earth[N-1]);
}

/**
 * @brief Get ellipticity at given normalized radius
 * 
 */
double Cube2SphTransformer::get_ellipticity(double r_norm)  const
{
    if (!enable_ellipticity) return 0.0;

    // linear interpolation
    if (r_norm >= 1.0) return flattening_earth[0];
    if (r_norm <= normalized_radii.back()) return flattening_earth.back();

    // find index
    int idx = 0;
    int N = static_cast<int>(normalized_radii.size());
    for (int i = 0; i < N - 1; ++i) {
        if (r_norm <= normalized_radii[i] && r_norm > normalized_radii[i + 1]) {
            idx = i;
            break;
        }
    }

    // linear interpolation
    double r1 = normalized_radii[idx];
    double r2 = normalized_radii[idx + 1];
    double f1 = flattening_earth[idx];
    double f2 = flattening_earth[idx + 1];

    double f_interp = f1 + (f2 - f1) * (r_norm - r1) / (r2 - r1);
    return f_interp;    
}

} // namespace WaveSem3D