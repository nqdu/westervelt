"""Shared definition of the typhoon_cart model.

Everything that the mesher, the material database and the boundary-field
generator have to agree on lives here, so the three of them cannot drift apart:
the box and its element counts, where the PML sits, the 1-D PREM background with
its quality factors, the Q taper that switches attenuation off before the
absorbing layer, and the spatial taper applied to the prescribed surface load.

Units throughout are the solver's own: km, g/cm^3, km/s, s -- see the module
docstring of ``make_bc_fields.py`` for why that makes a pressure come out in GPa.

Import it from either subdirectory with::

    import sys, os
    sys.path.insert(0, <the EXAMPLES/typhoon_cart directory>)
    import typhoon_setup as ts
"""

from __future__ import annotations

import os

import numpy as np

# ---------------------------------------------------------------- geometry

#: horizontal extent (km) and element counts; the coast is at x = COAST_X
XMIN, XMAX = -200.0, 200.0
YMIN, YMAX = -200.0, 200.0
NX, NY = 40, 40
COAST_X = 0.0

#: vertical layering, bottom to top. The solid layer carries the crust/LID/
#: asthenosphere; the top layer is 4 km of water on the +x side of the coast and
#: an equally thick block of rock (the land) on the -x side.
ZMIN = -100.0
Z_SEAFLOOR = -4.0
ZTOP = 0.0
NZ_SOLID = 12          # z_min .. z_seafloor
NZ_TOP = 2             # z_seafloor .. 0

#: absorbing layer thickness, in elements, per side. z_max is 0 -- that side is
#: the free surface the typhoon drives.
ABS_NX = (2, 2)
ABS_NY = (2, 2)
ABS_NZ = (2, 0)

#: material tags, matching the ``materials:`` list of DATA/mesh.yaml
TAG_OCEAN = 0          # acoustic
TAG_SOLID = 1          # elastic

#: the value the database itself uses for "no attenuation"
#: (src/database/interp_model.cpp), and the floor xgen_database warns below
#: (src/database/create_databases.cpp)
Q_NONE = 9999.0
Q_PML_WARN = 250.0


def dx() -> float:
    return (XMAX - XMIN) / NX


def dy() -> float:
    return (YMAX - YMIN) / NY


def element_edges_x() -> np.ndarray:
    return np.linspace(XMIN, XMAX, NX + 1)


def element_edges_y() -> np.ndarray:
    return np.linspace(YMIN, YMAX, NY + 1)


def element_edges_z() -> np.ndarray:
    """Every vertical element boundary, bottom to top.

    The mesher spaces a layer's elements evenly between its two interfaces, so
    this is exactly where the element faces land -- which is what lets the Q
    taper and the PML edge be put on tomography grid nodes.
    """
    lower = np.linspace(ZMIN, Z_SEAFLOOR, NZ_SOLID + 1)
    upper = np.linspace(Z_SEAFLOOR, ZTOP, NZ_TOP + 1)
    return np.concatenate([lower, upper[1:]])


def pml_inner_edges() -> dict:
    """Physical coordinate of the inner face of each absorbing layer."""
    return {
        "xmin": XMIN + ABS_NX[0] * dx(),
        "xmax": XMAX - ABS_NX[1] * dx(),
        "ymin": YMIN + ABS_NY[0] * dy(),
        "ymax": YMAX - ABS_NY[1] * dy(),
        "zmin": ZMIN + ABS_NZ[0] * (Z_SEAFLOOR - ZMIN) / NZ_SOLID,
    }


# ------------------------------------------------------------ PREM + its Q

# PREM (Dziewonski & Anderson, 1981), isotropic, top 220 km. Radii in km;
# rho in g/cm^3, velocities in km/s. Q_kappa is 57823 throughout this depth
# range; Q_mu drops to 80 in the low-velocity zone below 80 km depth, which is
# what makes the taper of this section necessary rather than decorative.
R_EARTH = 6371.0
QKAPPA_MANTLE = 57823.0


def prem_solid(depth_km):
    """Isotropic PREM rho, vp, vs, Qkappa, Qmu for solid rock at a depth (km).

    The ocean layer is deliberately *not* returned here: under the land the rock
    reaches the surface, so depths shallower than the upper/lower-crust boundary
    take the upper-crust values.
    """
    d = np.asarray(depth_km, dtype=float)
    r = R_EARTH - d
    x = r / R_EARTH

    rho = np.empty_like(d)
    vp = np.empty_like(d)
    vs = np.empty_like(d)
    qmu = np.empty_like(d)

    upper_crust = d < 15.0
    lower_crust = (d >= 15.0) & (d < 24.4)
    lid = (d >= 24.4) & (d < 80.0)
    lvz = d >= 80.0

    rho[upper_crust], vp[upper_crust], vs[upper_crust] = 2.600, 5.800, 3.200
    rho[lower_crust], vp[lower_crust], vs[lower_crust] = 2.900, 6.800, 3.900

    # LID and LVZ share PREM's polynomials in x = r/R; only Q_mu differs
    poly = lid | lvz
    rho[poly] = 2.6910 + 0.6924 * x[poly]
    vp[poly] = 4.1875 + 3.9382 * x[poly]
    vs[poly] = 2.1519 + 2.3481 * x[poly]

    qmu[upper_crust | lower_crust | lid] = 600.0
    qmu[lvz] = 80.0

    qkappa = np.full_like(d, QKAPPA_MANTLE)
    return rho, vp, vs, qkappa, qmu


def prem_ocean(depth_km):
    """PREM sea water: rho, vp, Qkappa. Depth-independent over 4 km."""
    d = np.asarray(depth_km, dtype=float)
    rho = np.full_like(d, 1.020)
    vp = np.full_like(d, 1.450)
    qkappa = np.full_like(d, QKAPPA_MANTLE)
    return rho, vp, qkappa


# ------------------------------------------------------------- the Q taper

#: how many element rows of the *physical* domain the taper spans, measured
#: inwards from each absorbing layer's inner face. xgen_database asks for "a
#: couple of elements before the layer"; two is that.
Q_TAPER_ELEMENTS = 2


def _ramp(value, start, stop):
    """Linear 0 -> 1 as ``value`` goes from ``start`` to ``stop``, clamped."""
    t = (np.asarray(value, dtype=float) - start) / (stop - start)
    return np.clip(t, 0.0, 1.0)


def q_taper_weight(x, y, z):
    """Weight in [0, 1]: 0 where the model's own Q applies, 1 where Q = 9999.

    One ramp per absorbing side, combined with a maximum so that a corner --
    where two or three layers meet -- is fully tapered rather than partially.
    The z_max side carries no absorbing layer and so contributes no ramp.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    edge = pml_inner_edges()
    hx, hy = dx(), dy()
    hz = (Z_SEAFLOOR - ZMIN) / NZ_SOLID
    n = Q_TAPER_ELEMENTS

    w = np.zeros(np.broadcast(x, y, z).shape, dtype=float)
    w = np.maximum(w, _ramp(-x, -(edge["xmin"] + n * hx), -edge["xmin"]))
    w = np.maximum(w, _ramp(x, edge["xmax"] - n * hx, edge["xmax"]))
    w = np.maximum(w, _ramp(-y, -(edge["ymin"] + n * hy), -edge["ymin"]))
    w = np.maximum(w, _ramp(y, edge["ymax"] - n * hy, edge["ymax"]))
    w = np.maximum(w, _ramp(-z, -(edge["zmin"] + n * hz), -edge["zmin"]))
    return w


def taper_q(q, x, y, z):
    """Raise ``q`` towards Q_NONE over the taper zone and inside the PML.

    The target is ``max(q, Q_NONE)``, never Q_NONE itself: PREM's Q_kappa is
    57823, well above the no-attenuation value, and ramping *down* to 9999 would
    add attenuation to the absorbing layer rather than remove it.

    The interpolation the database applies to a tomography file is trilinear in
    Q itself, so the ramp is written linear in Q as well -- with grid nodes on
    the ramp's breakpoints the file then reproduces it exactly.
    """
    w = q_taper_weight(x, y, z)
    target = np.maximum(q, Q_NONE)
    return q + (target - q) * w


# --------------------------------------------------------- the load taper

#: element rows before each PML inner face over which the prescribed surface
#: pressure is brought to zero. The free surface runs over the PML columns too,
#: so without this the absorbing layer would be driven directly.
LOAD_TAPER_ELEMENTS = 3


def load_taper(x, y):
    """Cosine window in [0, 1] applied to the prescribed surface pressure."""
    edge = pml_inner_edges()
    hx, hy = dx(), dy()
    n = LOAD_TAPER_ELEMENTS

    # 1 in the interior, 0 at the PML inner face
    s = np.ones(np.broadcast(np.asarray(x), np.asarray(y)).shape, dtype=float)
    s = np.minimum(s, 1.0 - _ramp(-x, -(edge["xmin"] + n * hx), -edge["xmin"]))
    s = np.minimum(s, 1.0 - _ramp(x, edge["xmax"] - n * hx, edge["xmax"]))
    s = np.minimum(s, 1.0 - _ramp(-y, -(edge["ymin"] + n * hy), -edge["ymin"]))
    s = np.minimum(s, 1.0 - _ramp(y, edge["ymax"] - n * hy, edge["ymax"]))
    return 0.5 * (1.0 - np.cos(np.pi * s))


# ------------------------------------------------------------- the storm

#: Holland-vortex parameters, as keyword arguments for
#: ``holland_model.micro_seis_pa``. See README.md: t_grow is compressed from the
#: hours a real cyclone takes so that the load radiates at a frequency the
#: domain and the PML can represent. Everything else is realistic.
STORM = dict(
    pmin_hpa=920.0,
    pn_hpa=1005.0,
    rmax_km=40.0,
    b=2.0,
    v_ms=-10.0,
    t_grow_s=20.0,
    x0_km=80.0,      # centre sits over the ocean, two rmax from the coast
    y0_km=0.0,
)

#: Pa -> the solver's pressure unit. With km, g/cm^3 and s the natural unit of
#: chi.. is km^2 (g/cm^3) / s^2 = 1 GPa, so a pressure in Pa is scaled by 1e-9.
PA_TO_CODE = 1.0e-9



def local_frame(xi, eta, gama, cube_cfg, delta=1.0e-3):
    """The chunk's own axes at a cube point, as rows ``(e_xi, e_eta, e_r)``.

    Seismogram components are written in the mesh's own frame. On a spherical
    chunk that is geocentric -- BHZ is not "up" -- so anything that wants
    "vertical" or "coast-normal" has to rotate first. The axes come from
    differentiating the cube2sph map numerically, which keeps this exact
    whatever the centre and rotation angle are.

    ``cube_cfg = None`` (a Cartesian run) returns the identity, so the same
    reading code and the same thresholds serve both cases.
    """
    if cube_cfg is None:
        return np.eye(3)

    radius = float(cube_cfg["radius"])
    rot = _rot_matrix(central_colat(cube_cfg),
                      float(cube_cfg["central_lon"]),
                      float(cube_cfg["rot_angle"]))

    def point(a, b, c):
        x, y, z = cube2sph(np.array([a]), np.array([b]), np.array([c]), radius)
        return rot @ np.array([x[0], y[0], z[0]])

    def unit(v):
        return v / np.linalg.norm(v)

    return np.array([
        unit(point(xi + delta, eta, gama) - point(xi - delta, eta, gama)),
        unit(point(xi, eta + delta, gama) - point(xi, eta - delta, gama)),
        unit(point(xi, eta, gama)),
    ])

# ---------------------------------------------------------------- stations

#: A profile along y = 0 crossing the coast at x = 0, in CUBE coordinates (km).
#: The spherical case maps these through cube2sph, so the same station stands at
#: the same place relative to the coast and the storm in both examples, and
#: check_typhoon.py's thresholds carry over unchanged.
#:
#:   LAND*  on the free surface, west of the coast (elastic, Neumann-loaded)
#:   OBS*   200 m below the seafloor (elastic side of the coupling surface)
#:   HYD*   in the water column (acoustic; these give the pressure channel)
STATIONS = [
    ("XX", "LAND150", -150.0, 0.0, 0.0),
    ("XX", "LAND110", -110.0, 0.0, 0.0),
    ("XX", "LAND070", -70.0, 0.0, 0.0),
    ("XX", "LAND030", -30.0, 0.0, 0.0),
    ("XX", "LAND010", -10.0, 0.0, 0.0),
    ("XX", "OBS010", 10.0, 0.0, Z_SEAFLOOR - 0.2),
    ("XX", "OBS040", 40.0, 0.0, Z_SEAFLOOR - 0.2),
    ("XX", "OBS080", 80.0, 0.0, Z_SEAFLOOR - 0.2),
    ("XX", "OBS120", 120.0, 0.0, Z_SEAFLOOR - 0.2),
    ("XX", "OBS150", 150.0, 0.0, Z_SEAFLOOR - 0.2),
    ("XX", "HYD040", 40.0, 0.0, -2.0),
    ("XX", "HYD080", 80.0, 0.0, -2.0),
    ("XX", "HYD080S", 80.0, 0.0, -0.2),
]


# ----------------------------------------------------------------- config

def example_dir() -> str:
    # deliberately abspath and not realpath: the spherical case reaches this
    # module through a symlink, and must still resolve DATA/ in ITS own directory
    return os.path.dirname(os.path.abspath(__file__))


def read_config(config_path=None):
    import yaml

    if config_path is None:
        config_path = os.path.join(example_dir(), "DATA", "config.yaml")
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


# ------------------------------------------------- the cube-to-sphere map

def central_colat(cube_cfg):
    """Geocentric colatitude (degrees) of the chunk centre.

    central_lat is geodetic, and xcube2sph converts it with the reference
    body's surface flattening (cube2sph.surface_flattening, the Earth's
    1/298.257 by default): theta = pi/2 - atan((1 - f)^2 tan(lat)). Matches
    lat2geocentric_colat() in src/cube2sph/utils.cpp.
    """
    f = float(cube_cfg.get("surface_flattening", 1.0 / 298.257))
    lat = np.deg2rad(float(cube_cfg["central_lat"]))
    return 90.0 - np.rad2deg(np.arctan((1.0 - f) ** 2 * np.tan(lat)))


def _rot_matrix(colat_deg, lon_deg, rot_deg):
    """The rotation ``get_rot_matrix`` builds in src/share/misc/transform.cpp.

    Rows/columns transcribed from that function, so the inverse below undoes
    exactly what ``xcube2sph`` applied.
    """
    th = np.deg2rad(colat_deg)
    ph = np.deg2rad(lon_deg)
    g = np.deg2rad(rot_deg)
    st, ct, sp, cp, sg, cg = (np.sin(th), np.cos(th), np.sin(ph),
                              np.cos(ph), np.sin(g), np.cos(g))
    return np.array([
        [-sg * sp + cg * cp * ct, -sg * cp * ct - sp * cg, st * cp],
        [sg * cp + sp * cg * ct, -sg * sp * ct + cg * cp, sp * st],
        [-st * cg, sg * st, ct],
    ])


def cube2sph(xi, eta, gama, radius):
    """Forward map of ``cube2sph()`` in src/share/misc/transform.cpp."""
    txi = np.tan(xi / radius)
    teta = np.tan(eta / radius)
    r = np.sqrt(1.0 + txi ** 2 + teta ** 2)
    z = (radius + gama) / r
    return -z * teta, z * txi, z


def sph2cube(x, y, z, cube_cfg):
    """Invert ``xcube2sph``: spherical Cartesian -> the original cube box.

    Returns ``(xi, eta, gama)`` in km, the coordinates ``mesh.yaml`` is written
    in -- which is what lets the spherical case reuse the Cartesian case's
    storm position, load taper and Q taper unchanged.

    The rotation is orthogonal, so it is undone with a transpose. Ellipticity is
    not inverted here; the spherical example leaves it off.
    """
    radius = float(cube_cfg["radius"])
    colat = central_colat(cube_cfg)
    rot = _rot_matrix(colat, float(cube_cfg["central_lon"]),
                      float(cube_cfg["rot_angle"]))

    v = np.stack([np.ravel(x), np.ravel(y), np.ravel(z)])
    xc, yc, zc = rot.T @ v                       # back to the north-pole frame

    eta = radius * np.arctan(-xc / zc)
    xi = radius * np.arctan(yc / zc)
    r = np.sqrt(1.0 + np.tan(xi / radius) ** 2 + np.tan(eta / radius) ** 2)
    gama = zc * r - radius
    return (xi.reshape(np.shape(x)), eta.reshape(np.shape(x)),
            gama.reshape(np.shape(x)))


def read_time_stepping(config_path=None):
    """(nstep, dt) from DATA/config.yaml -- the single source of truth."""
    import yaml

    if config_path is None:
        config_path = os.path.join(example_dir(), "DATA", "config.yaml")
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    sim = cfg["simulation"]
    return int(sim["nstep"]), float(sim["dt"])
