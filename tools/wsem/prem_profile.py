#!/usr/bin/env python3
"""Write a 1-D PREM density profile for the gravity benchmark.

Radii are km (matching the mesh coordinates), density kg/m^3. The density uses
the standard PREM polynomials (the same coefficients as src/cube2sph/prem.cpp).
Velocities are a piecewise approximation (only density enters the reference
gravity; vp/vs just have to be positive for the database/CFL checks).

Rows: r_km rho vp_kms vs_kms. Each discontinuity is written as two rows at its
radius, the value below it first (the format of src/database/radial_profile.hpp).
Without them a jump falls between two samples and is ramped over one sample
spacing (16 km): a fluid layer with such a ramp at its boundary is not in
hydrostatic balance, and xfwd_grav0 warns about it.
"""

import sys

R = 6371.0


def prem_rho(r):
    """PREM density in kg/m^3 at radius r (km)."""
    x = r / R
    if r > 6356.0:
        return 2.6
    if r > 6346.6:
        return 2.9
    if r > 6291.0:
        return 2.691 + 0.6924 * x
    if r > 6151.0:
        return 2.691 + 0.6924 * x
    if r > 5971.0:
        return 7.1089 - 3.8045 * x
    if r > 5771.0:
        return 11.2494 - 8.0298 * x
    if r > 5701.0:
        return 5.3197 - 1.4836 * x
    if r > 5600.0:
        return 7.9565 - 6.4761*x + 5.5283*x*x - 3.0807*x*x*x
    if r > 3630.0:
        return 7.9565 - 6.4761*x + 5.5283*x*x - 3.0807*x*x*x
    if r > 3480.0:
        return 7.9565 - 6.4761*x + 5.5283*x*x - 3.0807*x*x*x
    if r >= 1221.5:
        return 12.5815 - 1.2638*x - 3.6426*x*x - 5.5281*x*x*x
    return 13.0885 - 8.8381 * x * x


def prem_vel(r):
    """Approximate PREM vp, vs in km/s at radius r (km)."""
    if r > 6346.6:          # crust
        return 5.8, 3.2
    if r > 5600.0:          # upper/lower mantle
        return 13.7, 7.3
    if r > 3480.0:          # lower mantle
        return 13.7, 7.3
    if r >= 1221.5:         # outer core (fluid)
        return 8.0, 0.0
    return 11.0, 3.5        # inner core


# radii where prem_rho or prem_vel may jump
BREAKS = (1221.5, 3480.0, 3630.0, 5600.0, 5701.0, 5771.0, 5971.0, 6151.0, 6291.0,
          6346.6, 6356.0)


def row(r, side=0.0):
    """values at r, or just below (side < 0) or above (side > 0) it"""
    rr = r * (1.0 + 1e-9 * side)
    vp, vs = prem_vel(rr)
    return (prem_rho(rr) * 1000.0, vp, vs)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "prem.dat"
    r0 = float(sys.argv[2]) if len(sys.argv) > 2 else 1221.5
    r1 = 6371.0
    n = 400
    rows = [(r0 + (r1 - r0) * i / (n - 1), row(r0 + (r1 - r0) * i / (n - 1))) for i in range(n)]
    njump = 0
    for rb in BREAKS:
        below, above = row(rb, -1.0), row(rb, 1.0)
        if not r0 < rb < r1 or max(abs(a - b) / max(abs(a), 1.0) for a, b in zip(below, above)) < 1e-5:
            continue
        # a sample closer than 1 m would only repeat the value of one side
        rows = [x for x in rows if abs(x[0] - rb) > 1e-3]
        rows += [(rb, below), (rb, above)]
        njump += 1
    rows.sort(key=lambda x: x[0])      # stable: below stays before above
    with open(out, "w") as f:
        f.write("# PREM 1-D profile: r(km) rho(kg/m^3) vp(km/s) vs(km/s)\n")
        for r, (rho, vp, vs) in rows:
            f.write(f"{r:.6e} {rho:.6e} {vp:.6e} {vs:.6e}\n")
    print(f"wrote {out}: {len(rows)} rows, {njump} discontinuities, rho "
          f"{prem_rho(r0)*1000:.0f}..{prem_rho(r1)*1000:.0f} kg/m^3")


if __name__ == "__main__":
    main()
