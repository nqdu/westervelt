#!/usr/bin/env python3
"""Write the westervelt inputs of the visco_injection example into DATA/.

Reads the model and attenuation that AxiSEM also uses (step 1):
    model/ak135.txt               depth profile of the smoothed ak135 (vp, vs, rho
                                  and 1/Q smoothed), from `axisemlib smooth --smooth-att`
    model/external_sls_coefs.dat  the SLS model AxiSEM reads (EXTERNAL_SLS_COEFS_FILE)
    stations/STATIONS             AxiSEM stations (geographic latitude)
and writes
    DATA/mesh.yaml, DATA/config.yaml, DATA/source.in (no point source),
    DATA/receivers.in.geo, DATA/mesh_files/interface_top.dat,
    DATA/tomo_files/ak135_smooth.xyz

Units: SI on input (m, kg/m^3, m/s), so that mesh.h5 holds metres, as AxiSEMLib
expects. Internally scaling_length 1000 m, density 1000 kg/m^3 and modulus 1e9 Pa,
which keeps the time unit at 1 s (needed by the SLS frequencies in rad/s), and
force 1e6 N, which makes the displacement unit force * L^2 / modulus = 1000 m. The
BC_FIELD files are therefore in km (u), km/s^2 (a) and GPa (traction); see
step5_scale_bc_fields.py. (No point source uses the force unit.)

The chunk covers lat 40-50 N, lon 130-110 W to 400 km depth: the widths of the
gnomonic chunk are those that contain the whole lat/lon box (chunk_size()).
"""
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# region and discretization
LAT, LON = (40.0, 50.0), (-130.0, -110.0)
DEPTH = 400.0e3                    # m
R_EARTH = 6371.0e3                 # m, the radius of AxiSEM's ak135
FLATTENING = 0.0033528106647474805 # WGS-84, the value axisemlib prepare uses
T_MIN = 3.8                        # s, shortest period to resolve
NGLL = 5
PML = 4                            # elements, sides and bottom
LENGTH_UNIT, RHO_UNIT, MOD_UNIT = 1000.0, 1000.0, 1.0e9
FORCE_UNIT = MOD_UNIT / LENGTH_UNIT  # displacement unit force*L^2/modulus = L


def geocentric_colat(lat):
    return 90.0 - np.degrees(np.arctan((1 - FLATTENING) ** 2 * np.tan(np.radians(lat))))


def rot_matrix(theta, phi, G=0.0):
    """get_rot_matrix() of src/share/misc/transform.cpp (angles in degrees)"""
    th, ph, G = np.radians([theta, phi, G])
    c, s = np.cos, np.sin
    return np.array([
        [-s(G) * s(ph) + c(G) * c(ph) * c(th), -s(G) * c(ph) * c(th) - s(ph) * c(G), s(th) * c(ph)],
        [s(G) * c(ph) + s(ph) * c(G) * c(th), -s(G) * s(ph) * c(th) + c(G) * c(ph), s(ph) * s(th)],
        [-s(th) * c(G), s(G) * s(th), c(th)]])


def chunk_size(lat0, lon0):
    """cube coordinates (xi, eta) of the lat/lon box edges, for a chunk at (lat0, lon0)"""
    n = 801
    lat = np.r_[np.linspace(*LAT, n), np.full(n, LAT[1]), np.linspace(*LAT[::-1], n), np.full(n, LAT[0])]
    lon = np.r_[np.full(n, LON[0]), np.linspace(*LON, n), np.full(n, LON[1]), np.linspace(*LON[::-1], n)]
    th, ph = np.radians(geocentric_colat(lat)), np.radians(lon)
    p = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
    q = p @ rot_matrix(geocentric_colat(lat0), lon0)          # A^T p, back to the pole
    xi = R_EARTH * np.arctan(q[:, 1] / q[:, 2])
    eta = R_EARTH * np.arctan(-q[:, 0] / q[:, 2])
    return np.abs(xi).max(), np.abs(eta).max()


def read_profile():
    d = np.loadtxt(HERE / "model/ak135.txt")        # -depth_km vp vs rho qka qmu (SI)
    depth = -d[:, 0] * 1e3
    order = np.argsort(depth, kind="stable")
    return depth[order], d[order, 1:]


def read_sls():
    f, coef, head = [], [], {}
    for line in open(HERE / "model/external_sls_coefs.dat"):
        line = line.split("#")[0].split()
        if not line:
            continue
        if line[0].isalpha() or "_" in line[0]:
            head[line[0]] = float(line[1])
        else:
            f.append(float(line[0])); coef.append(float(line[1]))
    return head, np.array(f), np.array(coef)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dt", type=float, default=0.05, help="time step [s]")
    ap.add_argument("--nstep", type=int, default=7200, help="number of time steps (t0_injection to t0_injection + 360 s)")
    a = ap.parse_args()

    # chunk centre: longitude in the middle, latitude so the chunk is smallest
    lon0 = 0.5 * (LON[0] + LON[1])
    lats = np.arange(44.0, 46.0001, 0.05)
    areas = [np.prod(chunk_size(l, lon0)) for l in lats]
    lat0 = float(np.round(lats[int(np.argmin(areas))], 2))
    hx, hy = chunk_size(lat0, lon0)
    hx, hy = np.ceil(hx / 5e3) * 5e3, np.ceil(hy / 5e3) * 5e3   # round up to 5 km

    # element size: westervelt resolves T = h / (NGLL - 1) / vs_min * 5
    depth, prof = read_profile()
    vs_min = prof[depth <= DEPTH, 1].min()
    h_max = T_MIN * vs_min * (NGLL - 1) / 5.0
    nx, ny, nz = (int(np.ceil(2 * hx / h_max)), int(np.ceil(2 * hy / h_max)),
                  int(np.ceil(DEPTH / h_max)))
    h = max(2 * hx / nx, 2 * hy / ny, DEPTH / nz)
    print(f"chunk centre ({lat0}, {lon0}), half widths {hx/1e3:.0f} x {hy/1e3:.0f} km, "
          f"depth {DEPTH/1e3:.0f} km")
    print(f"vs_min {vs_min:.1f} m/s -> h <= {h_max/1e3:.2f} km; {nx} x {ny} x {nz} = "
          f"{nx*ny*nz} elements of {h/1e3:.2f} km, resolved period {h/(NGLL-1)/vs_min*5:.2f} s")

    data = HERE / "DATA"
    (data / "mesh_files").mkdir(parents=True, exist_ok=True)
    (data / "tomo_files").mkdir(parents=True, exist_ok=True)

    # flat free surface at gamma = 0 (radius R_EARTH)
    with open(data / "mesh_files/interface_top.dat", "w") as fo:
        fo.write(f"{-2*hx:f} {2*hx:f} {-2*hy:f} {2*hy:f}\n2 2\n" + "0.0\n" * 4)

    # 1-D model on the box: depends on gamma only (the box is bent afterwards)
    zg = np.linspace(-DEPTH - 20e3, 0.0, int((DEPTH + 20e3) / 500.0) + 1)
    vals = np.array([np.interp(-z, depth, prof[:, k]) for k in range(5) for z in zg]).reshape(5, -1)
    vp, vs, rho, qk, qm = vals
    with open(data / "tomo_files/ak135_smooth.xyz", "w") as fo:
        fo.write(f"{-2*hx:f} {2*hx:f} {-2*hy:f} {2*hy:f} {zg[0]:f} {zg[-1]:f}\n")
        fo.write(f"2 2 {zg.size}\n1 1\n")
        for iz, z in enumerate(zg):
            for y in (-2 * hy, 2 * hy):
                for x in (-2 * hx, 2 * hx):
                    fo.write(f"{x:.1f} {y:.1f} {z:.1f} {rho[iz]:.4f} {vp[iz]:.4f} {vs[iz]:.4f} "
                             f"{qk[iz]:.3f} {qm[iz]:.3f}\n")

    (data / "mesh.yaml").write_text(f"""# visco_injection: lat {LAT[0]:g}-{LAT[1]:g}, lon {LON[0]:g}-{LON[1]:g}, {DEPTH/1e3:g} km deep
# (written by step2_prepare_westervelt.py). Box in cube coordinates (xi along
# longitude, eta along latitude, gamma up), in metres; xcube2sph bends it.
external: false
grid:
  scaling_length: {LENGTH_UNIT:g}   # internal length unit: km (mesh.h5 keeps metres)
  bounds:
    x_min: {-hx:.1f}
    x_max: {hx:.1f}
    y_min: {-hy:.1f}
    y_max: {hy:.1f}
    z_min: {-DEPTH:.1f}
  elements:
    nx: {nx}
    ny: {ny}
layers:
  enable_doubling: false
  list:
    - interface_file: "./DATA/mesh_files/interface_top.dat"
      nz: {nz}
materials:
  - type: 1
domain:
  - material_tag: 0
    index_range:
      x: [0, {nx-1}]
      y: [0, {ny-1}]
      z: [0, {nz-1}]
boundaries:
  abc_type: "PML"
  abs_thickness:
    x: [{PML}, {PML}]
    y: [{PML}, {PML}]
    z: [{PML}, 0]
physical_groups:
  discontinuity:              # on the inner side of the PML
    enabled: true
    location:
      x: [{PML}, {PML}]
      y: [{PML}, {PML}]
      z: [{PML}, 0]
    extrapolation: false
  prescribed_free_surface:
    enabled: false
""")

    head, f_p, coef = read_sls()
    w = ", ".join(f"{2*np.pi*x:.17g}" for x in f_p)
    tau = ", ".join(f"{x:.17g}" for x in coef)
    (data / "config.yaml").write_text(f"""# visco_injection (written by step2_prepare_westervelt.py)
materials:
  domain:
    - tag: 0
      fileorstr: "./tomo_files/ak135_smooth.xyz"
      type: "tomo"
  pml:
    f0: {1.0/T_MIN:.4f}
    order: 2
    k0: 1.0
    k1: 0.0
  sponge:
    f0: 0.2
    order: 2
  attenuation:
    # the SLS model AxiSEM reads (model/external_sls_coefs.dat):
    # w_sls = 2 pi f_p, tau_sls = its Q-independent coefficients
    freq_ref: {head['F_REFERENCE']:g}
    user_att: true
    freq_range: [{head['F_MIN']:g}, {head['F_MAX']:g}]
    solid:
      w_sls:   [{w}]
      tau_sls: [{tau}]
    fluid:
      w_sls:   [{w}]
      tau_sls: [{tau}]

cube2sph:
  enabled: true
  central_lat: {lat0}
  central_lon: {lon0}
  radius: {R_EARTH:.1f}
  rot_angle: 0.0
  surface_flattening: {FLATTENING!r}
  ellipsoidal_mesh: false

scaling:              # time unit = 1000 * sqrt(1000 / 1e9) = 1 s
  density: {RHO_UNIT:g}
  modulus: {MOD_UNIT:g}
  force: {FORCE_UNIT:g}      # displacement unit force * L^2 / modulus = 1000 m (BC_FIELD in km)

source:
  format: "ascii"
  filename: "source.in"
  use_external_stf: false
  stf_file: "stf.h5"
  nt_chunk: 0

receivers:
  format: "ascii"
  filename: "receivers.in"

simulation:
  dt: {a.dt:g}
  nstep: {a.nstep}
  it_begin: 0
  save_restart: false
  time_scheme: "Newmark"
  stability_check_interval: 500
  print_source_time_func: false
  boundary_conditions:
    nt_dump: 50
    disabled_bcs: []

adjoint:
  save_state:
    type: "none"
  enable_preconditioner: false
  adj_sources:
    filename: "adj_sources.h5"

seismograms:
  format: "h5"
  nt_chunk: 0
  fields:
    displacement: true
    velocity: false
    acceleration: false
    strain: false
    pressure: false

snapshots:
  enabled: false
  save_type: "h5"
  interval: 200
  high_resolution: false
  fields: ["displ_norm"]

green_db:
  enabled: false
  type: "strain"
""")

    (data / "source.in").write_text("# SOURCE INPUT FILES\n# No point source: the wavefield enters through the "
                                    "discontinuity surface (BC_FIELD/).\n0  # no. of source\n")

    # receivers: AxiSEM STATIONS "STA NET lat lon elev bur" -> "NET STA lon lat depth"
    st = [l.split() for l in open(HERE / "stations/STATIONS") if l.strip()]
    with open(data / "receivers.in.geo", "w") as fo:
        fo.write(f"{len(st)}\n")
        for s in st:
            fo.write(f"{s[1]} {s[0]} {float(s[3]):.6f} {float(s[2]):.6f} {float(s[5]):.1f}\n")
    print(f"wrote DATA/ ({len(st)} receivers, dt {a.dt}, nstep {a.nstep})")


if __name__ == "__main__":
    main()
