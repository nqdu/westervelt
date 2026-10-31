"""Explicit Python interface for the FK coupling solver.

This module wraps the compiled FK core (libfk.cpython-312-darwin.so) and
writes the whole interface out explicitly:

- ``fk_core()``: the low-level pybind11 entry point (flat point lists).
- ``fk()``: flat point lists (any shape, flattened to npt points) with an
  explicit per-point elastic/fluid classification ``is_point_el``.
- ``fk_bc()``: surface-grouped geometry (npts, NGLL2) as used for the
  boundary-condition / injection workflow; the el/ac classification is derived
  from the mean z of each surface against the 1-D model (or overridden).
- ``read_fk_model()``: parses an fk_model input file.

Returned time series are float32, row-major, sampled at the simulation time
steps (NSTEP * dt), with time array ``t = arange(nstep) * dt + t0``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

__all__ = ["fk_core", "fk", "fk_bc", "read_fk_model", "is_elastic_surface"]

# matches THRESHOLD_VS in the FK solver
_VS_FLUID_THRESHOLD = 1.0e-6


def _extension_dirs():
    """Where libfk*.so may live, in search order.

    ``wsem/lib`` is where ``wsem/_internal/CMakeLists.txt`` puts it; the package
    directory itself and a sibling ``fk/`` are the older locations, kept so an
    existing checkout or build keeps working.
    """
    here = Path(__file__).resolve().parent
    return (here / "lib", here, here.parent / "fk")


def _load_extension():
    tried = []
    for directory in _extension_dirs():
        tried.append(str(directory))
        for candidate in sorted(directory.glob("libfk*.so")):
            spec = importlib.util.spec_from_file_location("libfk", candidate)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules["libfk"] = module
            spec.loader.exec_module(module)
            return module
    raise ImportError(
        "no compiled FK core module (libfk*.so) found in "
        + " or ".join(tried)
        + "; build it with tools/wsem/_internal/CMakeLists.txt (see the README "
        "there), using the same python that imports wsem")


_CORE = _load_extension()


def fk_core(x, y, z, norm, rho, vp, vs, h, is_point_el, point_loc, incident,
            phi_deg, theta_deg, x0, y0, z0, t0, dt, nstep, freq_max,
            freq_sampling, time_window, amplitude, z_ref, disp, attenuation=None, derivatives=False):
    """FK coupling core solve on a flat list of points.

    Parameters
    ----------
    x, y, z : array_like
        point coordinates, (npt,), converted to double
    norm : array_like
        face normals, (npt, 3)
    rho, vp, vs, h : array_like
        1-D model (nlayer,), the last layer is the half space
    is_point_el : array_like
        per-point elastic (True) / acoustic (False), (npt,)
    point_loc : array_like or None
        optional per-point layer override (1-based), (npt,); where
        point_loc[i] > 0, that point uses layer point_loc[i] directly instead
        of the depth scan. None (default) disables the override.
    incident : int
        1 == P wave, 2 == SV wave
    phi_deg, theta_deg : float
        azimuth and take-off angle of the wavefront (degrees)
    x0, y0, z0, t0 : float
        wavefront origin coordinates and physical start of the returned time window
    dt : float
        simulation time step (s)
    nstep : int
        number of simulation time steps
    freq_max : float
        maximum frequency (Hz)
    freq_sampling : float
        FK storage sampling rate (Hz)
    time_window : float
        FK time window length (s)
    amplitude : float
        amplitude factor
    z_ref : float
        z of the top of the lower half-space
    derivatives : bool, optional
        append spectrally differentiated acceleration to the low-level tuple;
        fk() and fk_bc() always return that acceleration in their output dict.
    disp : bool
        print progress

    Returns
    -------
    (displ, traction, pressure, sigma0) :
        displacement/traction (nstep, npt, 3) and pressure (nstep, npt, 1),
        all float32, plus the numerical complex-frequency damping rate sigma0.
    """
    if point_loc is None:
        point_loc = np.zeros(0, dtype=np.int32)
    else:
        point_loc = np.asarray(point_loc, dtype=np.int32).ravel()
    return _CORE.fk_core(x, y, z, norm, rho, vp, vs, h, is_point_el, point_loc,
                         incident, phi_deg, theta_deg, x0, y0, z0, t0, dt,
                         nstep, freq_max, freq_sampling, time_window,
                         amplitude, z_ref, disp, attenuation or {}, derivatives)


def _cumtrapz(x, dt):
    """cumulative trapezoid integral, x: (nstep, ...), returns (nstep, ...)"""
    out = np.zeros_like(x)
    np.cumsum((x[1:] + x[:-1]) * 0.5 * dt, axis=0, out=out[1:])
    return out


def _expand_classification(is_point_el, npt):
    is_point_el = np.asarray(is_point_el, dtype=bool)
    if is_point_el.ndim == 0:
        is_point_el = np.full(npt, is_point_el)
    return np.broadcast_to(is_point_el, (npt,)).astype(bool)


def _angle_params(back_azimuth, azimuth, takeoff):
    """converts fk_model-style angles to the FK azimuth phi (deg) and take-off theta (deg)"""
    if back_azimuth is not None and azimuth is not None:
        raise ValueError("give either back_azimuth or azimuth, not both")
    if back_azimuth is not None:
        phi_deg = -back_azimuth - 90.0
    elif azimuth is not None:
        phi_deg = 90.0 - azimuth
    else:
        phi_deg = 0.0
    return phi_deg, takeoff


def is_elastic_surface(z_mean, vs, h, z_ref=0.0, threshold=_VS_FLUID_THRESHOLD):
    """classifies surfaces by their mean z against the 1-D model.

    A surface is acoustic when its mean height (in the FK reference frame,
    i.e. z - z_ref, z = 0 at the top of the lower half-space) lies inside the
    fluid layers at the top of the model.
    """
    vs = np.asarray(vs)
    h = np.asarray(h)
    z_mean = np.asarray(z_mean) - z_ref

    # topmost fluid layer (scanning from the bottom, as in the FK solver)
    ilayer_ac = 0
    for j in range(len(vs) - 1, -1, -1):
        if vs[j] < threshold:
            ilayer_ac = j + 1
            break

    if ilayer_ac == 0:
        return np.ones(np.shape(z_mean), dtype=bool)

    # height of the bottom of the fluid layers in the FK frame
    fluid_bottom = float(np.sum(h[ilayer_ac:]))
    return z_mean <= fluid_bottom


def _layer_of(z_mean, h, z_ref=0.0):
    """1-based FK layer index for each height (same depth scan as the FK core).

    z_mean : array_like, height(s) before the z_ref shift
    h : array_like, layer thicknesses (nlayer,); the last layer is the half space
    """
    h = np.asarray(h)
    nlayer = h.size
    zz = np.asarray(z_mean, dtype=np.float64) - z_ref
    ilayer = np.full(zz.shape, nlayer, dtype=np.int32)
    assigned = np.zeros(zz.shape, dtype=bool)
    for j in range(nlayer - 1, 0, -1):
        s = float(np.sum(h[j - 1:nlayer - 1]))
        mask = (~assigned) & (zz <= s)
        ilayer[mask] = j
        assigned |= mask
    return ilayer


def _run_core(x, y, z, norm, rho, vp, vs, h, is_point_el, kwargs):
    # accept any float32/float64 (or integer) input; the C++ binding
    # auto-converts everything to double
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    z = np.asarray(z).ravel()
    norm = np.asarray(norm).reshape(-1, 3)
    rho = np.asarray(rho).ravel()
    vp = np.asarray(vp).ravel()
    vs = np.asarray(vs).ravel()
    h = np.asarray(h).ravel()

    npt = x.size
    if not (y.size == npt and z.size == npt and norm.shape[0] == npt):
        raise ValueError(f"x, y, z, norm must have {npt} points")
    if not (rho.size == vp.size == vs.size == h.size):
        raise ValueError("rho, vp, vs, h must have the same length")
    if rho.size < 1:
        raise ValueError("model must have at least one layer")
    is_el = _expand_classification(is_point_el, npt)

    incident = kwargs.get("incident", "p")
    if isinstance(incident, str):
        incident = incident.strip().lower()
        incident = 1 if incident in ("p", "1") else 2
    incident = int(incident)

    back_azimuth = kwargs.get("back_azimuth")
    azimuth = kwargs.get("azimuth")
    takeoff = kwargs.get("takeoff", 0.0)
    phi_deg, theta_deg = _angle_params(back_azimuth, azimuth, takeoff)

    point_loc = kwargs.get("point_loc")
    if point_loc is not None:
        point_loc = np.asarray(point_loc, dtype=np.int32).ravel()
        if point_loc.size != npt:
            raise ValueError(f"point_loc must have {npt} points")

    displ, traction, pressure, sigma0, accel = fk_core(
        x, y, z, norm, rho, vp, vs, h, is_el, point_loc, incident, phi_deg,
        theta_deg,
        kwargs.get("x0", 0.0), kwargs.get("y0", 0.0), kwargs.get("z0", 0.0),
        kwargs.get("t0", 0.0), kwargs.get("dt", 0.05), int(kwargs.get("nstep", 2000)),
        kwargs.get("freq_max", 0.25), kwargs.get("freq_sampling", 10.0),
        kwargs.get("time_window", 100.0), kwargs.get("amplitude", 1.0),
        kwargs.get("z_ref", 0.0), bool(kwargs.get("disp", True)),
        kwargs.get("attenuation"), derivatives=True)

    nstep = displ.shape[0]
    dt = kwargs.get("dt", 0.05)
    t0 = kwargs.get("t0", 0.0)
    time = (np.arange(nstep, dtype=np.float64) * dt) + t0

    # acoustic potential: chi_dotdot = -P, chi_dot = -int P dt,
    # chi = -int int P dt (P = -chi_dotdot)
    pressure1 = pressure[:, :, 0]
    chi_dot = -_cumtrapz(pressure1, dt)
    chi = _cumtrapz(chi_dot, dt)

    return {
        "time": time,
        "displ": displ,          # (nstep, npt, 3)
        "accel": accel,          # (nstep, npt, 3)
        "traction": traction,    # (nstep, npt, 3), zero for acoustic points
        "pressure": pressure,    # (nstep, npt, 1), zero for elastic points
        "chi_dotdot": (-pressure1)[:, :, None],
        "chi_dot": chi_dot[:, :, None],
        "chi": chi[:, :, None],
        "sigma0": sigma0,
    }


def fk(x, y, z, norm, rho, vp, vs, h, is_point_el, **kwargs):
    """FK synthetics at a flat list of points.

    Parameters
    ----------
    x, y, z : array_like
        point coordinates, shape (npt,) (any shape is flattened)
    norm : array_like
        face normals, shape (npt, 3)
    rho, vp, vs, h : array_like
        1-D model: density, P velocity, S velocity, thickness (nlayer,);
        the last layer is the homogeneous half space
    is_point_el : array_like
        per-point elastic (True) / acoustic (False) classification, (npt,)

    Keyword parameters (from the fk_model input file)
    ------------------------------------------------
    point_loc : array_like, optional
        per-point layer override (1-based), (npt,); where point_loc[i] > 0,
        that point uses layer point_loc[i] directly instead of the internal
        depth scan
    incident : str, 'p' or 'sv'
    back_azimuth : float, degrees (phi = -back_azimuth - 90)
    azimuth : float, degrees (phi = 90 - azimuth); alternative to back_azimuth
    takeoff : float, degrees
    x0, y0, z0 : origin of the wavefront
    t0 : physical start of the time window (s)
    dt : simulation time step (s)
    nstep : number of simulation time steps
    freq_max : maximum frequency (Hz); Tg = 1/freq_max
    freq_sampling : FK storage sampling rate (Hz)
    time_window : FK time window length (s)
    amplitude : amplitude factor
    z_ref : z of the top of the lower half-space (Z_REF_for_FK); z is
            converted to the FK frame as z - z_ref
    attenuation : dict, optional
        model: 'kjartansson' (default) or 'sls'. qkappa/qmu arrays have
        nlayer entries (infinity means lossless); freq_ref is in Hz.
        Kjartansson uses alpha = 2*atan(1/Q)/pi and
        M/M0 = (i*omega/omega0)**alpha / cos(pi*alpha/2), with M0 the
        real storage modulus at omega0 (reference velocities define storage
        moduli, not exact dissipative phase velocities). Fluid compliance is
        its reciprocal.
        The retained 'sls' model additionally uses freq_range ([fmin,fmax],
        Hz), w_solid/tau_solid and w_fluid/tau_fluid. w arrays are angular
        frequencies (rad/s); tau arrays are positive Q=1 reference strengths,
        corrected and normalized exactly as in SEM. SLS arrays are ignored
        by the Kjartansson model.
        Horizontal slowness uses reference velocity; incident amplitude is
        specified at z_ref, the top of the bottom half-space.
    disp : bool, print progress

    Returns
    -------
    dict with keys: time (nstep,), displ/accel/traction (nstep, npt, 3),
    pressure/chi/chi_dot/chi_dotdot (nstep, npt, 1), sigma0.
    """
    out = _run_core(x, y, z, norm, rho, vp, vs, h, is_point_el, kwargs)
    out["is_point_el"] = _expand_classification(is_point_el, np.asarray(x).size).reshape(
        np.asarray(x).shape)
    return out


def fk_bc(x, y, z, norm, rho, vp, vs, h, **kwargs):
    """FK synthetics on surface-grouped boundary points.

    Parameters
    ----------
    x, y, z : array_like
        point coordinates, shape (npts, NGLL2)
    norm : array_like
        face normals, shape (npts, NGLL2, 3)
    rho, vp, vs, h : array_like
        1-D model (nlayer,); the last layer is the homogeneous half space
    is_elastic : array_like, optional
        per-surface elastic (True) / acoustic (False) classification (npts,);
        when not given, each surface is classified from its mean z against the
        1-D model
    **kwargs : same keyword parameters as fk(); if point_loc is not given, it
        is derived per surface from the mean z of each face (like is_elastic)

    Returns
    -------
    dict with keys: time (nstep,), displ/accel/traction (nstep, npts, NGLL2, 3),
    pressure/chi/chi_dot/chi_dotdot (nstep, npts, NGLL2, 1),
    is_elastic (npts,), sigma0.
    """
    x = np.asarray(x)
    z = np.asarray(z)
    y = np.asarray(y)
    if x.ndim != 2:
        raise ValueError("fk_bc: x, y, z must have shape (npts, NGLL2)")
    npts, ngll2 = x.shape
    if y.shape != (npts, ngll2) or z.shape != (npts, ngll2):
        raise ValueError("fk_bc: x, y, z must have the same shape")
    norm = np.asarray(norm)
    if norm.shape != (npts, ngll2, 3):
        raise ValueError("fk_bc: norm must have shape (npts, NGLL2, 3)")

    vs = np.asarray(vs, dtype=np.float64).ravel()
    h = np.asarray(h, dtype=np.float64).ravel()
    z_ref = kwargs.get("z_ref", 0.0)

    z_mean = np.mean(z, axis=1)

    is_elastic = kwargs.pop("is_elastic", None)
    if is_elastic is None:
        is_elastic = is_elastic_surface(z_mean, vs, h, z_ref)
    is_elastic = np.asarray(is_elastic, dtype=bool)
    if is_elastic.shape != (npts,):
        raise ValueError("is_elastic must have shape (npts,)")

    # per-point flags (all GLL points of a surface share its classification)
    is_point_el = np.repeat(is_elastic, ngll2)

    # per-surface layer, from the face center z, shared by all its GLL points
    if kwargs.get("point_loc") is None:
        surface_layer = _layer_of(z_mean, h, z_ref)
        kwargs["point_loc"] = np.repeat(surface_layer, ngll2)

    out = _run_core(x, y, z, norm, rho, vp, vs, h, is_point_el, kwargs)

    # regroup the flat arrays into the surface structure
    nstep = out["time"].size
    for key in ("displ", "accel", "traction"):
        out[key] = out[key].reshape(nstep, npts, ngll2, 3)
    for key in ("pressure", "chi", "chi_dot", "chi_dotdot"):
        out[key] = out[key].reshape(nstep, npts, ngll2, 1)
    out["is_elastic"] = is_elastic
    out.pop("is_point_el", None)
    return out


def read_fk_model(path):
    """parses an fk_model input file and returns (model, params).

    model : dict with arrays rho, vp, vs, h (nlayer,) and ztop
    params : dict with incident, back_azimuth, takeoff, x0, y0, z0, t0, dt,
             nstep, freq_max, freq_sampling, time_window, amplitude
    """
    rho, vp, vs, ztop = [], [], [], []
    params = {}
    attenuation = {}
    nlayer = None
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line:
                continue
            tok = line.split()
            if tok[0] == "NLAYER":
                nlayer = int(tok[1])
            elif tok[0] == "LAYER":
                _, il, r, a, b, zt = tok[:6]
                rho.append(float(r))
                vp.append(float(a))
                vs.append(float(b))
                ztop.append(float(zt))
            elif tok[0] == "ATTENUATION_MODEL":
                name = tok[1].lower()
                if name not in ("kjartansson", "sls"):
                    raise ValueError("ATTENUATION_MODEL must be kjartansson or sls")
                attenuation["model"] = name
            elif tok[0] in ("QKAPPA", "QMU", "W_SOLID", "TAU_SOLID", "W_FLUID", "TAU_FLUID"):
                attenuation[tok[0].lower()] = list(map(float, tok[1:]))
            elif tok[0] == "FREQ_REF":
                attenuation["freq_ref"] = float(tok[1])
            elif tok[0] == "FREQ_RANGE":
                attenuation["freq_range"] = list(map(float, tok[1:3]))
            elif tok[0] == "INCIDENT_WAVE":
                params["incident"] = tok[1].lower()
            elif tok[0] == "BACK_AZIMUTH":
                params["back_azimuth"] = float(tok[1])
            elif tok[0] == "AZIMUTH":
                params["azimuth"] = float(tok[1])
            elif tok[0] == "TAKE_OFF":
                params["takeoff"] = float(tok[1])
            elif tok[0] == "ORIGIN_WAVEFRONT":
                params["x0"], params["y0"], params["z0"] = map(float, tok[1:4])
            elif tok[0] == "ORIGIN_TIME":
                params["t0"] = float(tok[1])
            elif tok[0] == "NSTEP":
                params["nstep"] = int(tok[1])
            elif tok[0] == "deltat":
                params["dt"] = float(tok[1])
            elif tok[0] == "FREQUENCY_MAX":
                params["freq_max"] = float(tok[1])
            elif tok[0] == "FREQUENCY_SAMPLING":
                params["freq_sampling"] = float(tok[1])
            elif tok[0] == "TIME_WINDOW":
                params["time_window"] = float(tok[1])
            elif tok[0] == "AMPLITUDE":
                params["amplitude"] = float(tok[1])
    if nlayer is None:
        raise ValueError("no NLAYER found in " + path)
    rho = np.asarray(rho, dtype=np.float64)
    vp = np.asarray(vp, dtype=np.float64)
    vs = np.asarray(vs, dtype=np.float64)
    ztop = np.asarray(ztop, dtype=np.float64)
    if len(rho) != nlayer:
        raise ValueError(f"expected {nlayer} LAYER entries, found {len(rho)}")
    # thickness of each layer; the half space (last layer) has thickness 0
    h = np.concatenate([ztop[:-1] - ztop[1:], [0.0]])
    model = {"rho": rho, "vp": vp, "vs": vs, "h": h, "ztop": ztop,
             "z_ref": ztop[-1]}
    if attenuation:
        params["attenuation"] = attenuation
    return model, params
