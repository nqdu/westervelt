#!/usr/bin/env python3
"""Compare westervelt (injected through the discontinuity) with AxiSEM at the stations.

    axisemlib seismogram axisem/SOLVER/ak135.P21 --output-dir seismograms/axisem
    python3 step7_compare.py [--fmin 0.01] [--fmax 0.2] [--diff-scale 20]

- AxiSEM: seismograms/axisem/NET.STA.BX{N,E,Z}.dat (time, displacement in m).
- westervelt: OUTPUT_FILES/seismograms_el.h5, NET.STA.BH{X,Y,Z}.semd in the
  Earth-centred frame, in m (the solver writes physical units), rotated here to
  N/E/Z at each station. Its time axis is it * dt; the AxiSEM time
  of step it is t0 + it * dt, with t0 of coupling/param.yaml (in the frame of
  the AxiSEM seismograms, see --time-offset).
- Both are bandpassed with the same zero-phase Butterworth filter, on the
  westervelt time axis, and compared in the window where westervelt has data.

Writes figures/compare_<STA>.png, figures/record_section_<comp>.png and
seismograms/misfit.txt (per station and component: normalized L2 misfit,
zero-lag correlation, amplitude ratio, best lag).
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import yaml
from scipy.signal import butter, sosfiltfilt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FLATTENING = 0.0033528106647474805


def enz_basis(lon, lat):
    """unit vectors (E, N, Up) at geodetic (lon, lat), on the sphere (geocentric)"""
    latc = np.arctan((1 - FLATTENING) ** 2 * np.tan(np.radians(lat)))
    ph = np.radians(lon)
    e = np.array([-np.sin(ph), np.cos(ph), 0.0])
    n = np.array([-np.sin(latc) * np.cos(ph), -np.sin(latc) * np.sin(ph), np.cos(latc)])
    u = np.array([np.cos(latc) * np.cos(ph), np.cos(latc) * np.sin(ph), np.sin(latc)])
    return e, n, u


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fmin", type=float, default=0.01, help="bandpass low corner [Hz]")
    ap.add_argument("--fmax", type=float, default=0.2,
                    help="bandpass high corner [Hz] (5 s). The meshes resolve 3.8 s (westervelt) "
                         "and 3 s (AxiSEM); the zero-phase gain there is 0.08 and 0.01")
    ap.add_argument("--time-offset", type=float, default=0.0,
                    help="add to the coupling t0 to get the time frame of the AxiSEM seismograms [s]")
    ap.add_argument("--axisem-dir", default="seismograms/axisem")
    ap.add_argument("--diff-scale", type=float, default=20.0,
                    help="the per-station plots also show (westervelt - AxiSEM) times this")
    a = ap.parse_args()

    par = yaml.safe_load(open(HERE / "coupling/param.yaml"))
    t0 = float(par["t0"]) + a.time_offset

    st = [l.split() for l in open(HERE / "DATA/receivers.in.geo").read().splitlines()[1:] if l.strip()]
    fio = h5py.File(HERE / "OUTPUT_FILES/seismograms_el.h5", "r")
    npts, dt = int(fio.attrs["header/npts"][0]), float(fio.attrs["header/delta"][0])
    t = t0 + np.arange(npts) * dt
    sos = butter(4, [a.fmin, a.fmax], btype="bandpass", fs=1.0 / dt, output="sos")

    figdir = HERE / "figures"; figdir.mkdir(exist_ok=True)
    rows, traces = [], {c: [] for c in "ZNE"}
    for net, sta, lon, lat, _ in st:
        lon, lat = float(lon), float(lat)
        xyz = np.array([fio[f"{net}.{sta}.BH{c}.semd"][:, 0] for c in "XYZ"])
        e, n, u = enz_basis(lon, lat)
        ws = {"E": e @ xyz, "N": n @ xyz, "Z": u @ xyz}
        fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
        for ax, c in zip(axs, "ZNE"):
            ref = np.loadtxt(HERE / a.axisem_dir / f"{net}.{sta}.BX{c}.dat")
            # AxiSEM resampled onto the westervelt window, then both filtered the same way:
            # filtering AxiSEM over its longer record would put energy from after the end
            # of the westervelt window into it through the zero-phase filter
            ax_f = sosfiltfilt(sos, np.interp(t, ref[:, 0], ref[:, 1]))
            w_f = sosfiltfilt(sos, ws[c])
            mis = np.linalg.norm(w_f - ax_f) / np.linalg.norm(ax_f)
            cc = np.dot(w_f, ax_f) / (np.linalg.norm(w_f) * np.linalg.norm(ax_f))
            amp = np.abs(w_f).max() / np.abs(ax_f).max()
            lags = np.arange(-int(5 / dt), int(5 / dt) + 1)
            xc = [np.dot(np.roll(w_f, k), ax_f) for k in lags]
            lag = lags[int(np.argmax(xc))] * dt
            rows.append((f"{net}.{sta}", c, mis, cc, amp, lag))
            traces[c].append((lat, lon, ax_f, w_f))
            ax.plot(t, ax_f * 1e6, color="#191919", lw=1.6, label="AxiSEM")
            ax.plot(t, w_f * 1e6, color="#f47230", lw=1.2, ls="--", label="westervelt (injected)")
            ax.plot(t, (w_f - ax_f) * 1e6 * a.diff_scale, color="#8a8a8a", lw=0.9,
                    label=f"(westervelt - AxiSEM) x {a.diff_scale:g}")
            ax.set_ylabel(f"{c} (um)")
            ax.text(0.01, 0.92, f"misfit {mis * 100:.2f}%  cc {cc:.5f}  amp {amp:.4f}", transform=ax.transAxes,
                    fontsize=8, va="top")
        axs[0].legend(loc="upper right", fontsize=8, frameon=False)
        axs[0].set_title(f"{net}.{sta}  ({lat:.3f}N, {-lon:.3f}W), {a.fmin:g}-{a.fmax:g} Hz", loc="left")
        axs[-1].set_xlabel("time after origin (s)")
        fig.tight_layout(); fig.savefig(figdir / f"compare_{sta}.png", dpi=130); plt.close(fig)
    fio.close()

    # record sections, ordered by longitude
    for c in "ZNE":
        tr = sorted(traces[c], key=lambda r: r[1])
        scale = 0.5 / max(np.abs(r[2]).max() for r in tr)
        fig, ax = plt.subplots(figsize=(8, 9))
        for i, (lat, lon, ref, w) in enumerate(tr):
            ax.plot(t, i + ref * scale, color="#191919", lw=1.4, label="AxiSEM" if i == 0 else None)
            ax.plot(t, i + w * scale, color="#f47230", lw=1.0, ls="--",
                    label="westervelt (injected)" if i == 0 else None)
        ax.set_yticks(range(len(tr))); ax.set_yticklabels([f"{-r[1]:.2f}W" for r in tr], fontsize=7)
        ax.set_xlabel("time after origin (s)"); ax.set_title(f"{c} component, {a.fmin:g}-{a.fmax:g} Hz", loc="left")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        fig.tight_layout(); fig.savefig(figdir / f"record_section_{c}.png", dpi=130); plt.close(fig)

    out = HERE / "seismograms/misfit.txt"
    with open(out, "w") as fo:
        fo.write(f"# {a.fmin:g}-{a.fmax:g} Hz; misfit = |w - a| / |a|, cc zero-lag, amp = max|w| / max|a|, lag (s)\n")
        for r in rows:
            fo.write(f"{r[0]:10s} {r[1]} {r[2]:.4f} {r[3]:.5f} {r[4]:.4f} {r[5]:+.2f}\n")
    m = np.array([r[2] for r in rows]); cc = np.array([r[3] for r in rows])
    for c in "ZNE":
        k = [i for i, r in enumerate(rows) if r[1] == c]
        print(f"{c}: misfit median {np.median(m[k]):.4f} max {m[k].max():.4f}; cc min {cc[k].min():.5f}")
    print(f"wrote {out} and figures/")


if __name__ == "__main__":
    main()
