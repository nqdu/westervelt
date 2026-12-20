#!/usr/bin/env python3
"""
Table of the normalized Prony strengths a_l^0(y) of a power-law fluid,
Westervelt.pdf section 3.1.

For fixed band [fmin, fmax], reference frequency f_ref and poles w_l (13), the
normalized fit (18) depends on the exponent y only. This script solves it for a
list of exponents with fit_powerlaw.fit_normalized() -- the very routine
fit_powerlaw.py uses for one exponent -- and stores the result as an HDF5 table.

Output file
-----------
    y             (n,)          exponents, ascending, each in (0, 2]
    a             (n, n_mech)   a_l^0(y) >= 0, row i for y[i], column l for w_sls[l]
    w_sls         (n_mech,)     poles w_l in rad/s, ascending; the same for every y
    rel_residual  (n,)          |residual| / |target| of the fit (18) at y[i]

    attributes: fmin, fmax, fref [Hz], n_mech, pad_decades, pole_pad_decades, nf

The physical strengths are a_l = gamma eps0 a_l^0, eps0 = alpha0 c0 / w0 (19), with
gamma from the calibration at w_c: fit_powerlaw.restore() applies it, (22)-(25).
Changing the band, f_ref, the poles or either padding needs a new table.

The fit is a non-negative least squares, so a mechanism can be exactly zero over a
range of y and switch on at some y: a_l^0(y) is continuous but not smooth there.
Between the tabulated exponents use an interpolant that keeps a_l^0 >= 0, e.g.
scipy.interpolate.PchipInterpolator(y, a), and take d a_l^0 / dy from that same
interpolant (section 3.1). A smooth fit or a cubic spline can go negative next to a
zero entry. Keep the zero entries: their derivative need not vanish.

Usage
-----
    python powerlaw_table.py --fmin 2 --fmax 40 --fref 10 --N 8 \\
        --ymin 1.0 --ymax 2.0 --ny 41 -o a0_table.h5
    python powerlaw_table.py --fmin 2 --fmax 40 --fref 10 --N 8 --y 1.0 1.1 1.5 2.0
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np

try:
    from .fit_powerlaw import fit_normalized, largest_eps0
except ImportError:          # run as a script from this directory
    from fit_powerlaw import fit_normalized, largest_eps0


def build_table(fmin, fmax, fref, n_mech, y, pad_decades=0.0, pole_pad_decades=1.0, nf=200):
    """a_l^0 for every exponent in y.

    Returns dict(y (n,), a (n, n_mech), w_sls (n_mech,), rel_residual (n,),
    eps0_max (n,)), eps0_max being the passivity limit, which is not stored.
    """
    y = np.unique(np.asarray(y, dtype=float))        # sorted, no repeats
    if y.size == 0:
        raise ValueError("no exponent given")
    if y[0] <= 0.0 or y[-1] > 2.0:
        raise ValueError("every exponent must be in (0, 2]")

    a = np.zeros((y.size, n_mech))
    rel = np.zeros(y.size)
    eps0_max = np.zeros(y.size)
    w_sls = None
    for i, yi in enumerate(y):
        fit = fit_normalized(fmin, fmax, fref, float(yi), n_mech,
                             pad_decades, pole_pad_decades, nf)
        a[i], rel[i], eps0_max[i] = fit["a0"], fit["rel_residual"], largest_eps0(fit)
        if w_sls is None:
            w_sls = fit["w_sls"]
        elif not np.array_equal(w_sls, fit["w_sls"]):
            raise RuntimeError("the poles changed with y")    # they must not, (13)
    return dict(y=y, a=a, w_sls=w_sls, rel_residual=rel, eps0_max=eps0_max)


def write_table(fname, tab, fmin, fmax, fref, pad_decades, pole_pad_decades, nf):
    with h5py.File(fname, "w") as f:
        f.create_dataset("y", data=tab["y"])
        f.create_dataset("a", data=tab["a"])
        f.create_dataset("w_sls", data=tab["w_sls"])
        f.create_dataset("rel_residual", data=tab["rel_residual"])
        f.attrs["fmin"] = fmin
        f.attrs["fmax"] = fmax
        f.attrs["fref"] = fref
        f.attrs["n_mech"] = tab["w_sls"].size
        f.attrs["pad_decades"] = pad_decades
        f.attrs["pole_pad_decades"] = pole_pad_decades
        f.attrs["nf"] = nf


def read_table(fname):
    """The table and its attributes, as written by write_table()."""
    with h5py.File(fname, "r") as f:
        tab = {k: f[k][:] for k in ("y", "a", "w_sls", "rel_residual")}
        tab.update({k: v.item() if hasattr(v, "item") else v for k, v in f.attrs.items()})
    return tab


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fmin", type=float, required=True, help="band lower edge [Hz]")
    p.add_argument("--fmax", type=float, required=True, help="band upper edge [Hz]")
    p.add_argument("--fref", type=float, required=True,
                   help="reference frequency f0 [Hz] of alpha0 and c0 (= freq_ref)")
    p.add_argument("--N", type=int, required=True, help="number of mechanisms (poles), >= 2")
    p.add_argument("--y", type=float, nargs="+", default=None,
                   help="explicit list of exponents, each in (0, 2]; overrides --ymin/--ymax/--ny")
    p.add_argument("--ymin", type=float, default=1.0, help="first exponent (default 1.0)")
    p.add_argument("--ymax", type=float, default=2.0, help="last exponent (default 2.0)")
    p.add_argument("--ny", type=int, default=41, help="number of exponents (default 41)")
    p.add_argument("--pad-decades", type=float, default=0.0,
                   help="least-squares samples cover [fmin/eta, eta fmax], "
                        "eta = 10^pad_decades >= 1, eq. (12)")
    p.add_argument("--pole-pad-decades", type=float, default=1.0,
                   help="poles cover [fmin/eta_p, eta_p fmax], eta_p = "
                        "10^pole_pad_decades > 1, eq. (13)")
    p.add_argument("--nf", type=int, default=200, help="least-squares samples")
    p.add_argument("-o", "--output", default="powerlaw_a0_table.h5", help="HDF5 file to write")
    a = p.parse_args()

    if a.y is not None:
        y = a.y
    else:
        if a.ny < 1 or not (a.ymin <= a.ymax):
            p.error("need --ny >= 1 and --ymin <= --ymax")
        y = np.linspace(a.ymin, a.ymax, a.ny)

    try:
        tab = build_table(a.fmin, a.fmax, a.fref, a.N, y,
                          a.pad_decades, a.pole_pad_decades, a.nf)
    except ValueError as e:
        p.error(str(e))
    write_table(a.output, tab, a.fmin, a.fmax, a.fref,
                a.pad_decades, a.pole_pad_decades, a.nf)

    n, n_mech = tab["a"].shape
    worst = int(np.argmax(tab["rel_residual"]))
    print(f"{a.output}: y {tab['y'].shape} in [{tab['y'][0]:g}, {tab['y'][-1]:g}], "
          f"a {tab['a'].shape}, w_sls {tab['w_sls'].shape}")
    print(f"band [{a.fmin:g}, {a.fmax:g}] Hz, f_ref {a.fref:g} Hz, {n_mech} mechanisms, "
          f"poles {tab['w_sls'][0] / (2 * np.pi):.4g} to {tab['w_sls'][-1] / (2 * np.pi):.4g} Hz")
    print(f"largest relative fit residual {tab['rel_residual'][worst]:.3e} at y = {tab['y'][worst]:g}")
    print(f"mechanisms that are zero for every y: {int(np.sum(np.all(tab['a'] == 0.0, axis=0)))} of {n_mech}")
    tight = int(np.argmin(tab["eps0_max"]))
    print(f"eps0 must stay below {tab['eps0_max'][tight]:.4g} (at y = {tab['y'][tight]:g}; "
          "passivity of the calibrated model)")


if __name__ == "__main__":
    main()
