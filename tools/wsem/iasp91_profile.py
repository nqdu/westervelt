#!/usr/bin/env python3
"""Write IASP91 as a 1-D radial profile, exactly as SPECFEM3D_GLOBE defines it.

The polynomials, the PREM-derived density and the Q values are those of
SPECFEM3D_GLOBE's src/meshfem3D/model_iasp91.f90 (MODEL = 1D_iasp91), with the
radii of src/shared/get_model_parameters.F90, so a run on this profile uses the
same model as a SPECFEM run. The crust has two layers (ONE_CRUST = .false.).

Output rows are "r rho vp vs Qkappa Qmu" (km, kg/m^3, km/s), radii increasing.
Every discontinuity appears twice, once with the values below it and once with
the values above it; the 1-D reader picks the side by the element a point
belongs to.

SPECFEM3D_GLOBE applies shear attenuation only, so by default Qkappa is written
as a value large enough to switch bulk attenuation off; --bulk-q writes the
model's nominal Qkappa instead.

Usage: iasp91_profile.py <out.dat> [--samples N] [--bulk-q | --elastic]
"""

from __future__ import annotations

import argparse

import numpy as np

R_EARTH = 6371.0

# layer boundaries, km (get_model_parameters.F90, REFERENCE_MODEL_IASP91)
RICB, RCMB, RTOPDDOUBLEPRIME = 1217.0, 3482.0, 3631.0
R771, R670, R400, R220, R120 = 5611.0, 5711.0, 5961.0, 6161.0, 6251.0
RMOHO, RMIDDLE_CRUST = 6336.0, 6351.0

Q_INFINITE = 1.0e9


def _mantle_rho(x):
    return 7.9565 - 6.4761*x + 5.5283*x*x - 3.0807*x*x*x


def _lid_rho(x):
    x1, x2 = R120 / R_EARTH, RMOHO / R_EARTH
    return 3.3713 + (3.3198 - 3.3713) * (x - x1) / (x2 - x1)


# (r_bottom, r_top, rho(x), vp(x), vs(x), Qkappa, Qmu), x = r / R_EARTH
LAYERS = [
    (0.0, RICB,
     lambda x: 13.0885 - 8.8381*x*x,
     lambda x: 11.24094 - 4.09689*x**2,
     lambda x: 3.56454 - 3.45241*x**2, 1327.7, 84.6),
    (RICB, RCMB,
     lambda x: 12.5815 - 1.2638*x - 3.6426*x*x - 5.5281*x*x*x,
     lambda x: 10.03904 + 3.75665*x - 13.67046*x**2,
     lambda x: 0.0*x, 57827.0, 0.0),
    (RCMB, RTOPDDOUBLEPRIME, _mantle_rho,
     lambda x: 14.49470 - 1.47089*x,
     lambda x: 8.16616 - 1.58206*x, 57827.0, 312.0),
    (RTOPDDOUBLEPRIME, R771, _mantle_rho,
     lambda x: 25.1486 - 41.1538*x + 51.9932*x**2 - 26.6083*x**3,
     lambda x: 12.9303 - 21.2590*x + 27.8988*x**2 - 14.1080*x**3, 57827.0, 312.0),
    (R771, R670, _mantle_rho,
     lambda x: 25.96984 - 16.93412*x,
     lambda x: 20.76890 - 16.53147*x, 57827.0, 312.0),
    (R670, R400,
     lambda x: 5.3197 - 1.4836*x,
     lambda x: 29.38896 - 21.40656*x,
     lambda x: 17.70732 - 13.50652*x, 57827.0, 143.0),
    (R400, R220,
     lambda x: 7.1089 - 3.8045*x,
     lambda x: 30.78765 - 23.25415*x,
     lambda x: 15.24213 - 11.08552*x, 57827.0, 143.0),
    (R220, R120,
     lambda x: 2.6910 + 0.6924*x,
     lambda x: 25.41389 - 17.69722*x,
     lambda x: 5.75020 - 1.27420*x, 57827.0, 80.0),
    (R120, RMOHO, _lid_rho,
     lambda x: 8.78541 - 0.74953*x,
     lambda x: 6.706231 - 2.248585*x, 57827.0, 600.0),
    (RMOHO, RMIDDLE_CRUST,
     lambda x: 2.92 + 0.0*x, lambda x: 6.5 + 0.0*x, lambda x: 3.75 + 0.0*x,
     57827.0, 600.0),
    (RMIDDLE_CRUST, R_EARTH,
     lambda x: 2.72 + 0.0*x, lambda x: 5.8 + 0.0*x, lambda x: 3.36 + 0.0*x,
     57827.0, 600.0),
]


def profile(samples=40, bulk_q=False):
    """Rows (r, rho, vp, vs, Qkappa, Qmu), `samples` intervals per layer."""
    rows = []
    for r0, r1, rho, vp, vs, qk, qmu in LAYERS:
        r = np.linspace(r0, r1, samples + 1)
        x = r / R_EARTH
        qk = qk if bulk_q else Q_INFINITE
        # a fluid has no shear modulus to attenuate
        qmu = qmu if qmu > 0.0 else Q_INFINITE
        rows.append(np.stack([r, 1000.0*rho(x), vp(x), vs(x),
                              np.full_like(r, qk), np.full_like(r, qmu)], axis=1))
    return np.concatenate(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--samples", type=int, default=40,
                    help="intervals per layer (the polynomials are at most cubic)")
    ap.add_argument("--elastic", action="store_true",
                    help="write only 'r rho vp vs': no attenuation")
    ap.add_argument("--bulk-q", action="store_true",
                    help="write the model's nominal Qkappa instead of switching "
                         "bulk attenuation off")
    args = ap.parse_args()

    rows = profile(args.samples, args.bulk_q)
    with open(args.out, "w") as f:
        f.write("# IASP91 as in SPECFEM3D_GLOBE (model_iasp91.f90): "
                "r(km) rho(kg/m^3) vp(km/s) vs(km/s)"
                + ("" if args.elastic else " Qkappa Qmu") + "\n")
        np.savetxt(f, rows[:, :4] if args.elastic else rows, fmt="%.9e")
    print(f"iasp91_profile: wrote {len(rows)} samples to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
