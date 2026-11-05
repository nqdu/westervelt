#!/usr/bin/env python3
"""Write the input deck of the SPECFEM3D_GLOBE point_force benchmark.

Reads DATA/FORCESOLUTION and DATA/STATIONS, copied unchanged from
specfem3d_globe/EXAMPLES/point_force/DATA, and writes DATA/source.in,
DATA/receivers.in, DATA/stations.json and DATA/config.yaml. Every convention
below was read off the SPECFEM3D_GLOBE source, not assumed:

  * latitudes are geographic and are converted to geocentric even though
    ELLIPTICITY is off, because ASSUME_PERFECT_SPHERE = .false.
    (rthetaphi_xyz.f90: theta = pi/2 - atan((1-f)^2 tan(lat)), f = 1/299.8);
  * x = r sin(theta) cos(phi), y = r sin(theta) sin(phi), z = r cos(theta),
    which is also the frame of the exported mesh, with the rotation axis on z;
  * without TOPOGRAPHY a station sits at r = R - burial, the elevation column
    is not used (locate_receivers.f90);
  * the force direction vector is normalised (setup_sources_receivers.f90), so
    'factor force source' is the magnitude of the force;
  * the Gaussian has half duration hdur / 1.628 and the run starts at
    t = -1.5 hdur; SeisOBS.cpp does both the same way from f0 = 1 / hdur;
  * the day is 24 h, so Omega = 2 pi / 86400 (constants.h).

Units here are km, kg/m^3 and km/s, so a modulus is in 1e6 Pa, a force in
1e12 N, and the displacement comes out in km.

Usage: prepare.py [--nstep N] [--no-gravity] [--no-rotation] [--no-attenuation]
                  [--solve-tolerance TOL]
"""

import argparse
import json
import math

R_EARTH = 6371.0
ONE_MINUS_F_SQUARED = (1.0 - 1.0 / 299.8) ** 2
FORCE_UNIT = 1.0e12                    # N
OMEGA = 2.0 * math.pi / 86400.0        # rad/s
DT, NSTEP = 0.13, 1600                 # REF_SEIS/output_solver.txt

# the stations REF_SEIS has traces for
REFERENCE_STATIONS = ["X0", "FLAGST", "WINSLOW", "PHOENIX", "TUC", "ANMO",
                      "PFO", "COR", "RSSD", "HRV"]


def frame(lat, lon):
    """Unit vectors (east, north, up) at a geographic latitude and longitude."""
    theta = math.pi / 2 - math.atan(ONE_MINUS_F_SQUARED * math.tan(math.radians(lat)))
    phi = math.radians(lon)
    st, ct, sp, cp = math.sin(theta), math.cos(theta), math.sin(phi), math.cos(phi)
    up = (st * cp, st * sp, ct)
    north = (-ct * cp, -ct * sp, st)
    east = (-sp, cp, 0.0)
    return east, north, up


def read_force(path):
    val = {}
    with open(path) as f:
        for line in f:
            if ":" in line:
                key, rest = line.split(":", 1)
                val[key.strip()] = rest.split("!")[0].strip().replace("d", "e")
    return {k: float(v) for k, v in val.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nstep", type=int, default=NSTEP)
    ap.add_argument("--no-gravity", action="store_true")
    ap.add_argument("--no-rotation", action="store_true")
    ap.add_argument("--no-attenuation", action="store_true")
    ap.add_argument("--solve-tolerance", type=float, default=1.0e-6,
                    help="relative tolerance of the gravity Poisson solves")
    args = ap.parse_args()

    # ---- source -------------------------------------------------------------
    fs = read_force("DATA/FORCESOLUTION")
    if fs["source time function"] != 0 or fs["time shift"] != 0.0:
        raise SystemExit("only the Gaussian source time function with no time "
                         "shift is set up here")
    east, north, up = frame(fs["latitude"], fs["longitude"])
    r = R_EARTH - fs["depth"]
    n = (fs["component dir vect source E"], fs["component dir vect source N"],
         fs["component dir vect source Z_UP"])
    direction = [n[0] * east[i] + n[1] * north[i] + n[2] * up[i] for i in range(3)]
    with open("DATA/source.in", "w") as f:
        f.write("1  # no. of sources\n")
        f.write("%.9f %.9f %.9f  # xs ys zs, km\n" % tuple(r * u for u in up))
        f.write("%.12g  # 1 / half duration, 1/s\n" % (1.0 / fs["half duration"]))
        f.write("0.0  # time shift\n")
        f.write("%.9g  # force in 1e12 N\n" % (fs["factor force source"] / FORCE_UNIT))
        f.write("1  # single force\n")
        f.write("%.12f %.12f %.12f  # direction, normalised by the solver\n" % tuple(direction))
        f.write("1  # Gaussian\n")

    # ---- receivers ----------------------------------------------------------
    stations = {}
    with open("DATA/STATIONS") as f:
        for line in f:
            p = line.split()
            if len(p) < 6 or p[0] not in REFERENCE_STATIONS:
                continue
            sta, net, lat, lon, burial = p[0], p[1], float(p[2]), float(p[3]), float(p[5])
            e, nn, u = frame(lat, lon)
            rr = R_EARTH - burial / 1000.0
            stations[f"{net}.{sta}"] = {"xyz": [rr * c for c in u],
                                        "east": e, "north": nn, "up": u}
    with open("DATA/receivers.in", "w") as f:
        f.write(f"{len(stations)}\n")
        for name, s in stations.items():
            net, sta = name.split(".")
            f.write("%s %s %.9f %.9f %.9f\n" % (net, sta, *s["xyz"]))
    with open("DATA/stations.json", "w") as f:
        json.dump(stations, f, indent=1)

    # ---- config -------------------------------------------------------------
    profile = "iasp91_elastic.dat" if args.no_attenuation else "iasp91.dat"
    omega = 0.0 if args.no_rotation else OMEGA
    with open("DATA/config.yaml", "w") as f:
        f.write(CONFIG.format(profile=profile,
                              gravity="false" if args.no_gravity else "true",
                              omega=omega, dt=DT, nstep=args.nstep,
                              tol=args.solve_tolerance))
    print(f"prepare: {len(stations)} stations, nstep = {args.nstep}, "
          f"gravity = {not args.no_gravity}, rotation = {not args.no_rotation}, "
          f"attenuation = {not args.no_attenuation}")


CONFIG = """\
# SPECFEM3D_GLOBE EXAMPLES/point_force, written by prepare.py -- do not edit.
#
# external_material.dat lists types [1 solid, 0 fluid, 3 gravity], so tag 0 is
# the crust, mantle and inner core, tag 1 the outer core and tag 2 the vacuum.
materials:
  domain:
    - {{tag: 0, fileorstr: "{profile}", type: "1d"}}
    - {{tag: 1, fileorstr: "{profile}", type: "1d"}}
    - {{tag: 2, type: "gravity"}}
  pml: {{f0: 0.3, order: 2, k0: 1.0, k1: 0.0}}
  sponge: {{f0: 0.4, order: 2}}
  # 3 standard linear solids over SPECFEM3D_GLOBE's own absorption band for this
  # mesh, 138.99 - 7816.19 s (REF_SEIS/output_mesher.txt), fitted with
  #   tools/wsem/attenuation/fit_sls.py --fmin 1.2793957e-4 --fmax 7.1945733e-3 --N 3
  # The automatic model would instead take the band from this code's own
  # resolution estimate, which is not SPECFEM's. IASP91 is quoted at 1 Hz.
  attenuation:
    freq_ref: 1.
    user_att: true
    freq_range: [0.00012793957, 0.0071945733]
    solid:
      w_sls:   [0.001072855418, 0.007847750558, 0.05044436254]
      tau_sls: [1.646113007, 1.115525868, 1.533351599]
    fluid:
      w_sls:   [0.001072855418, 0.007847750558, 0.05044436254]
      tau_sls: [1.646113007, 1.115525868, 1.533351599]
scaling: {{density: 1., modulus: 1., force: 1.0, G: 6.67430e-11}}
gravity:
  enabled: {gravity}
  solve_tolerance: {tol:.3e}
  max_iterations: 4000
  fixed_surface: "fixed_gravity"
  reference_file: "gravity_field_point_force"
source: {{format: "ascii", filename: "source.in", use_external_stf: false, stf_file: "stf.h5", nt_chunk: 0}}
receivers: {{format: "ascii", filename: "receivers.in"}}
simulation:
  dt: {dt}
  nstep: {nstep}
  it_begin: 0
  longtime_checkpointing: false
  rotation: [0.0, 0.0, {omega:.12e}]
  time_scheme: "Newmark"
  stability_check_interval: 100
  print_source_time_func: false
  boundary_conditions: {{nt_dump: 50, disabled_bcs: []}}
seismograms:
  format: "h5"
  nt_chunk: 0
  fields: {{displacement: true, velocity: false, acceleration: false, strain: false, pressure: false}}
snapshots: {{enabled: false, save_type: "h5", interval: 50, high_resolution: false, fields: ["displ_norm"]}}
adjoint: {{save_state: {{type: "none", points_per_period: 8, kernel_f0: 5.0, nt_dump: 10}}, adj_sources: {{filename: "adj_sources.h5"}}}}
green_db: {{enabled: false, type: "strain"}}
"""

if __name__ == "__main__":
    main()
