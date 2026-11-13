"""Power-law fluid through xfwd_ac: measured alpha(f) and c_p(f) against (7)-(8).

A pressure point source in a homogeneous fluid radiates p ~ exp(-i k r)/r with
k(w) = w/c_p(w) - i alpha(w), Westervelt.pdf (6). Four receivers on a line at
r_j = 300, 500, 700, 900 m record it twice: in the power-law fluid of
DATA/config.yaml and in the lossless fluid with the same rho and c0. The ratio

    H_j(w) = P_att(r_j, w) / P_lossless(r_j, w) = S(w) exp(-i (k(w) - w/c0) r_j)

removes the geometric spreading, the source spectrum and, to first order, the
numerical dispersion of the mesh (both runs share it), and the factor S(w) --
which holds the compliance filter the attenuating run applies to its pressure
source -- does not depend on r. A straight-line fit of ln H_j against r_j
therefore gives

    -d Re ln H / dr = alpha(w),    -d Im ln H / dr / w = 1/c_p(w) - 1/c0.

They are compared with
  * the restored Prony model, rebuilt via (6) from the scale_kappa / Dfactor_k /
    w_sls that xgen_database actually wrote (checks the solver integrates the model
    it was given): the SEM error budget;
  * the targets (7)-(8): the SEM error plus the fit error that
    tools/wsem/attenuation/fit_powerlaw.py reports for the same model.

Usage:
    python benchmark.py setup    # run_lossless/, run_y1.5/, run_y1.0/ from DATA/
    (run xmesh3D, xgen_database, xfwd_ac in each, see run.sh)
    python benchmark.py check    # exit status 1 if a tolerance fails
"""

import copy
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "tools" / "wsem" / "attenuation"))
import fit_powerlaw as F  # noqa: E402

RHO, C0 = 1000.0, 1500.0
RADII = np.array([300.0, 500.0, 700.0, 900.0])
STATIONS = ["PL.R300", "PL.R500", "PL.R700", "PL.R900"]
FREQS = np.array([4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0])

# the y0 = 1 case: fit_powerlaw.py --fmin 2 --fmax 40 --fref 10 --y0 1 --N 8
Y1_FLUID = dict(
    model="power_law", y0=1.0, freq_range=[2, 40],
    w_sls=[1.256637061, 3.722078923, 11.02456066, 32.65404636, 96.71920513,
           286.4761242, 848.5240301, 2513.274123],
    tau_sls=[1.902047952, 1.485663515, 1.356158213, 1.384161186, 1.384161186,
             1.356158213, 1.485663515, 1.902047952],
    fit_inputs=dict(freq_ref=10, freq_range=[2, 40], y0=1.0),
)

CASES = ("lossless", "y1.5", "y1.0")

# tolerances, see the module docstring and the numbers check() prints
TOL_ALPHA_MODEL = 0.01      # |alpha_sem / alpha_prony - 1|
TOL_DISP_MODEL = 0.03       # |ds_sem - ds_prony| / max|ds_prony|, ds = 1/c_p - 1/c0
TOL_EXTRA_TARGET = 0.01     # added to the fit's own error against (7)-(8)


def case_config(case):
    with (ROOT / "DATA" / "config.yaml").open() as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    if case == "lossless":
        cfg["materials"]["domain"][0]["fileorstr"] = f"0 0 {RHO:g} {C0:g}"
        del cfg["materials"]["attenuation"]
    elif case == "y1.0":
        cfg["materials"]["attenuation"]["fluid"] = Y1_FLUID
    return cfg


def setup():
    for case in CASES:
        run = ROOT / f"run_{case}"
        if run.exists():
            shutil.rmtree(run)
        shutil.copytree(ROOT / "DATA", run / "DATA")
        with (run / "DATA" / "config.yaml").open("w") as f:
            yaml.safe_dump(case_config(case), f, sort_keys=False)
        (run / "OUTPUT_FILES").mkdir()
        print(f"set up {run}")


def read_pressure(case):
    with h5py.File(ROOT / f"run_{case}" / "OUTPUT_FILES" / "seismograms_ac.h5", "r") as f:
        dt = float(np.ravel(f.attrs["header/delta"])[0])   # root attribute named header/delta
        p = np.array([np.ravel(f[f"{s}.BXP.semp"][:]) for s in STATIONS], dtype=float)
    return p, dt


def read_model(case):
    """The per-point factors xgen_database wrote, at one GLL point (uniform medium)."""
    with h5py.File(ROOT / f"run_{case}" / "OUTPUT_FILES" / "database.h5", "r") as f:
        g = f["fluid"]
        scale = np.ravel(g["scale_kappa"][:])
        dfac = np.asarray(g["Dfactor_k"][:])
        w_sls = np.asarray(g.attrs["w_sls"], dtype=float)
        alpha0 = float(np.ravel(g["alpha0"][:])[0])
        y0 = float(np.ravel(g.attrs["y0_att"])[0])
    # every point carries the same values in a uniform medium: check, then take one
    spread = np.ptp(scale) / scale.mean()
    assert spread < 1e-6, f"scale_kappa varies by {spread:.2e} in a uniform medium"
    return dict(scale=float(scale[0]), dfactor=dfac[0, :, 0].astype(float),
                w_sls=w_sls, alpha0=alpha0, y0=y0)


def measure(p_att, p_ll, dt, freqs):
    """alpha(f) and 1/c_p - 1/c0 from the slope of ln(P_att/P_lossless) in r."""
    nt = p_att.shape[1]
    taper = np.ones(nt)
    nw = nt // 10                                 # cosine taper on the last 10 %
    taper[-nw:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(nw) / nw))
    nfft = 8 * nt
    f = np.fft.rfftfreq(nfft, dt)
    Pa = np.fft.rfft(p_att * taper, nfft, axis=1)
    Pl = np.fft.rfft(p_ll * taper, nfft, axis=1)
    alpha, ds = [], []
    for fr in freqs:
        i = np.argmin(np.abs(f - fr))
        lnH = np.log(Pa[:, i] / Pl[:, i])
        lnH.imag = np.unwrap(lnH.imag)
        sr = np.polyfit(RADII, lnH.real, 1)[0]
        si = np.polyfit(RADII, lnH.imag, 1)[0]
        alpha.append(-sr)
        ds.append(-si / (2.0 * np.pi * f[i]))
    return np.array(alpha), np.array(ds)


def check():
    p_ll, dt = read_pressure("lossless")
    ok = True
    for case in ("y1.5", "y1.0"):
        p_att, dt_a = read_pressure(case)
        assert abs(dt - dt_a) < 1e-12
        m = read_model(case)
        cfg = case_config(case)
        att = cfg["materials"]["attenuation"]
        fref = float(att["freq_ref"])
        w0 = 2.0 * np.pi * fref
        fmin, fmax = att["fluid"]["freq_range"]

        # the database's own factors against an independent restore of the config
        fit = dict(w_sls=np.asarray(att["fluid"]["w_sls"], float),
                   a0=np.asarray(att["fluid"]["tau_sls"], float),
                   w0=w0, wc=2 * np.pi * np.sqrt(fmin * fmax), y0=m["y0"],
                   fmin=fmin, fmax=fmax, fref=fref)
        chk = F.check(fit, m["alpha0"], C0)
        r = chk["restore"]
        e_fac = max(abs(m["scale"] / r["scale"] - 1.0),
                    np.max(np.abs(m["dfactor"] / r["dfactor"] - 1.0)))

        w = 2.0 * np.pi * FREQS
        a_sem, ds_sem = measure(p_att, p_ll, dt, FREQS)
        a_pr, c_pr = F.model_alpha_cp(w, m["scale"], m["dfactor"], m["w_sls"], C0)
        a_t, c_t = F.target_alpha_cp(w, m["y0"], m["alpha0"], C0, w0)
        ds_pr, ds_t = 1.0 / c_pr - 1.0 / C0, 1.0 / c_t - 1.0 / C0

        e_a_model = np.max(np.abs(a_sem / a_pr - 1.0))
        e_d_model = np.max(np.abs(ds_sem - ds_pr)) / np.max(np.abs(ds_pr))
        e_a_target = np.max(np.abs(a_sem / a_t - 1.0))
        e_d_target = np.max(np.abs(ds_sem - ds_t)) / np.max(np.abs(ds_t))
        # the fit's own error at the same frequencies, and over the band
        e_a_fit = np.max(np.abs(a_pr / a_t - 1.0))
        e_d_fit = np.max(np.abs(ds_pr - ds_t)) / np.max(np.abs(ds_t))

        print(f"\n=== power law y0 = {m['y0']:g}, alpha0 = {m['alpha0']:g} 1/m, "
              f"eps0 = {chk['eps0']:.4g} ===")
        print(f"database factors vs fit_powerlaw.restore(): max rel. diff {e_fac:.2e}")
        print(f"{'f [Hz]':>7} {'alpha SEM':>11} {'Prony':>11} {'target':>11} "
              f"{'ds SEM':>11} {'Prony':>11} {'target':>11}   (ds = 1/c_p - 1/c0, s/m)")
        for i, fr in enumerate(FREQS):
            print(f"{fr:7.1f} {a_sem[i]:11.4e} {a_pr[i]:11.4e} {a_t[i]:11.4e} "
                  f"{ds_sem[i]:11.3e} {ds_pr[i]:11.3e} {ds_t[i]:11.3e}")
        print(f"SEM vs Prony : alpha max {100 * e_a_model:.3f} %, "
              f"dispersion max {100 * e_d_model:.3f} % of its range")
        print(f"SEM vs target: alpha max {100 * e_a_target:.3f} %, "
              f"dispersion max {100 * e_d_target:.3f} % "
              f"(the fit alone: {100 * e_a_fit:.3f} %, {100 * e_d_fit:.3f} %)")

        checks = [
            ("database factors = python restore", e_fac, 1e-5),
            ("alpha, SEM vs Prony", e_a_model, TOL_ALPHA_MODEL),
            ("dispersion, SEM vs Prony", e_d_model, TOL_DISP_MODEL),
            ("alpha, SEM vs target", e_a_target, e_a_fit + TOL_EXTRA_TARGET),
            ("dispersion, SEM vs target", e_d_target, e_d_fit + TOL_DISP_MODEL),
        ]
        for name, val, tol in checks:
            good = val <= tol
            ok &= good
            print(f"  [{'PASS' if good else 'FAIL'}] {name}: {val:.3e} <= {tol:.3e}")

        plot(case, FREQS, a_sem, a_pr, a_t, ds_sem, ds_pr, ds_t, m["y0"])

    print("\nall checks passed" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


def plot(case, f, a_sem, a_pr, a_t, ds_sem, ds_pr, ds_t, y0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].loglog(f, a_t, "k-", label="target (7)")
    ax[0].loglog(f, a_pr, "C0--", label="Prony model (6)")
    ax[0].loglog(f, a_sem, "C3o", label="SEM, xfwd_ac")
    ax[0].set_xlabel("frequency [Hz]")
    ax[0].set_ylabel(r"$\alpha$ [1/m]")
    ax[0].legend()
    ax[1].semilogx(f, ds_t, "k-", label="target (8)")
    ax[1].semilogx(f, ds_pr, "C0--", label="Prony model (6)")
    ax[1].semilogx(f, ds_sem, "C3o", label="SEM, xfwd_ac")
    ax[1].set_xlabel("frequency [Hz]")
    ax[1].set_ylabel(r"$1/c_p - 1/c_0$ [s/m]")
    ax[1].legend()
    fig.suptitle(f"power-law fluid, y0 = {y0:g}")
    fig.tight_layout()
    out = ROOT / f"powerlaw_{case}.png"
    fig.savefig(out, dpi=150)
    print(f"figure written to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("setup", "check"):
        sys.exit(__doc__)
    if sys.argv[1] == "setup":
        setup()
    else:
        sys.exit(check())
