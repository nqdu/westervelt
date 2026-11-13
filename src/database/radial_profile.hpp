#ifndef _WSEM_DATABASE_RADIAL_PROFILE_HPP_
#define _WSEM_DATABASE_RADIAL_PROFILE_HPP_

#include <algorithm>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace WaveSem3D {

/**
 * @brief A 1-D radial model: rows "r rho vp vs [Qkappa Qmu]", radii increasing.
 *
 * Comments ('#') and blank lines are ignored. The two attenuation columns are
 * optional, but a file either has them on every row or on none.
 *
 * A discontinuity is written as two rows at the same radius, the values below
 * it first. Which of the two a point ON the discontinuity gets cannot be
 * decided from its radius, and on a curved element a GLL point near an
 * interface can even sit slightly on the wrong side of it; clamp() settles
 * both by pulling the radius just inside the radial range of the element the
 * point belongs to. This is what SPECFEM3D_GLOBE's get_model does with the
 * radii of the element's layer.
 *
 * element_radius() applies that clamp ONLY when it decides a side, i.e. when a
 * discontinuity lies between the point's radius and the clamped one. Away from
 * discontinuities the corner range is not the layer: on a mesh with straight
 * edges a face node sags below the sphere through the face corners, so one of
 * the two elements sharing it would clamp it and the other would not, giving
 * the same node two different values inside a smooth layer.
 */
struct RadialProfile {
    std::vector<double> r, rho, vp, vs, qkappa, qmu;
    bool has_q = false;

    int size() const { return static_cast<int>(r.size()); }

    void read(std::istream &in, const std::string &label)
    {
        std::string line;
        bool first = true;
        while(std::getline(in, line)) {
            const size_t ic = line.find('#');
            if(ic != std::string::npos) line.erase(ic);
            std::istringstream iss(line);
            double v[6];
            int n = 0;
            while(n < 6 && (iss >> v[n])) n ++;
            if(n == 0) continue;
            if(n != 4 && n != 6) {
                throw std::runtime_error("RadialProfile: " + label +
                    " has a row that is neither 'r rho vp vs' nor 'r rho vp vs Qkappa Qmu'");
            }
            if(first) { has_q = (n == 6); first = false; }
            if(has_q != (n == 6)) {
                throw std::runtime_error("RadialProfile: " + label +
                    " mixes rows with and without the Qkappa Qmu columns");
            }
            if(!r.empty() && v[0] < r.back()) {
                throw std::runtime_error("RadialProfile: radii in " + label +
                                         " must not decrease");
            }
            r.push_back(v[0]); rho.push_back(v[1]);
            vp.push_back(v[2]); vs.push_back(v[3]);
            if(has_q) { qkappa.push_back(v[4]); qmu.push_back(v[5]); }
        }
        if(size() < 2) {
            throw std::runtime_error("RadialProfile: " + label +
                                     " needs at least two rows 'r rho vp vs'");
        }
    }

    /// radius pulled just inside [rmin, rmax], the radial range of an element
    static double clamp(double radius, double rmin, double rmax)
    {
        const double eps = 1.0e-6;
        const double lo = rmin * (1.0 + eps), hi = rmax * (1.0 - eps);
        if(lo >= hi) return 0.5 * (rmin + rmax);
        return std::min(std::max(radius, lo), hi);
    }

    /// true when a discontinuity (two rows at one radius) lies in [a, b]
    bool discontinuity_between(double a, double b) const
    {
        for(int i = 0; i + 1 < size(); i ++) {
            if(r[i] == r[i+1] && r[i] >= a && r[i] <= b) return true;
        }
        return false;
    }

    /// the radius a point of an element with corner range [rmin, rmax] is
    /// evaluated at: clamp() if that decides the side of a discontinuity,
    /// otherwise the point's own radius
    double element_radius(double radius, double rmin, double rmax) const
    {
        const double c = clamp(radius, rmin, rmax);
        return discontinuity_between(std::min(radius, c), std::max(radius, c)) ? c : radius;
    }

    /// linear interpolation of one column, clamped to the tabulated range
    double interp(const std::vector<double> &v, double radius) const
    {
        if(radius <= r.front()) return v.front();
        if(radius >= r.back()) return v.back();
        const int hi = static_cast<int>(std::upper_bound(r.begin(), r.end(), radius) - r.begin());
        const int lo = hi - 1;
        const double t = (radius - r[lo]) / (r[hi] - r[lo]);
        return v[lo] * (1.0 - t) + v[hi] * t;
    }
};

} // namespace WaveSem3D

#endif
