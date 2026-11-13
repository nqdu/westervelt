"""Westervelt plane wave: harmonics against Fubini (lossless) and Mendousse (y0 = 2).

A plane wave p(0, t) = P0 sin(omega t) steepens as it travels. Before the shock
distance xbar (params.py), the lossless solution is Fubini's,

    p / P0 = sum_n B_n sin(n omega tau),   B_n = 2 J_n(n sigma) / (n sigma),   sigma = z / xbar,

and with a thermoviscous (y0 = 2) loss of Gol'dberg number Gamma = 1/(alpha xbar) it
is Mendousse's exact solution of Burgers' equation,

    p / P0 = (4/Gamma) sum_n (-1)^(n+1) n I_n(Gamma/2) e^(-n^2 sigma/Gamma) sin(n theta)
             / [I_0(Gamma/2) + 2 sum_n (-1)^n I_n(Gamma/2) e^(-n^2 sigma/Gamma) cos(n theta)].

Both solve Burgers' equation, to which the plane-wave Westervelt equation reduces up to
O(P0/kappa0) ~ 2e-3 here. The SEM run is also compared with reference1d.py, a fine 1-D
integration of the very PDE and Prony model the run was given -- the reference that
separates the solver's error from that of the Burgers limit and of the Prony fit (whose
small dispersion Mendousse does not have).

Cases (run.sh): lossless and lossy on 1 rank, lossless on 4 ranks (must equal 1 rank
to rounding), and lossless in rescaled units (plan D4; must equal the unit-scaled run).

    python3 benchmark.py setup      # run_*/ from DATA/
    python3 benchmark.py check      # exit status 1 if a tolerance fails
"""

import copy
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml
from scipy.special import iv, jv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import params as P  # noqa: E402
import reference1d  # noqa: E402

CASES = {
    # name: ranks
    "lossless": 1,
    "lossless_np4": 4,
    "lossless_scaled": 1,
    "lossy": 1,
}
NHARM = 3

# tolerances on harmonic amplitudes, in units of P0 (see the module docstring)
TOL_REF = 2.0e-3        # SEM vs the 1-D reference of the same PDE
TOL_BURGERS = 6.0e-3    # SEM vs Fubini / Mendousse: + the O(P0/kappa) Burgers limit and the Prony fit
# 4 ranks vs 1, and rescaled vs unit-scaled units. Float (Real = float) rounding,
# different in both, is carried 14000 steps through a steepening wave: on the
# waveform it reaches ~1e-5 P0 (the steeper the front, the larger p' dt), on the
# harmonic amplitudes ~1e-7
TOL_MPI = 1.0e-4         # max |dp| / P0
TOL_SCALED = 1.0e-4
TOL_ROUND_HARM = 1.0e-6  # max |d harmonic| / P0
TOL_DC = 1.0e-3         # mean of p - p_ref over the window, units of P0


def case_config(name):
    with (ROOT / "DATA" / "config.yaml").open() as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    if name == "lossy":
        cfg["materials"]["domain"][0]["fileorstr"] = (
            f"0 1 {P.RHO:g} {P.C0:g} 9999 {P.ALPHA0:.10g} {P.BETA:g}")
        cfg["materials"]["attenuation"] = dict(
            freq_ref=P.F0, user_att=True,
            solid=dict(w_sls=[1.0], tau_sls=[0.0]),
            fluid=copy.deepcopy(P.LOSSY_FLUID))
    if name == "lossless_scaled":
        cfg["scaling"].update(P.SCALED)
    return cfg


def setup():
    for name in CASES:
        run = ROOT / f"run_{name}"
        if run.exists():
            shutil.rmtree(run)
        shutil.copytree(ROOT / "DATA", run / "DATA")
        with (run / "DATA" / "config.yaml").open("w") as f:
            yaml.safe_dump(case_config(name), f, sort_keys=False)
        with (run / "DATA" / "receivers.in").open("w") as f:
            recs = P.receivers()
            f.write(f"{len(recs)}\n")
            for sta, depth in recs:
                f.write(f"WV {sta} 12.5 12.5 {-depth:.6f}\n")
        (run / "OUTPUT_FILES").mkdir()
        print(f"set up {run} ({CASES[name]} rank(s))")


def read_traces(name):
    with h5py.File(ROOT / f"run_{name}" / "OUTPUT_FILES" / "seismograms_wv.h5", "r") as f:
        dt = float(np.ravel(f.attrs["header/delta"])[0])
        t0 = float(np.ravel(f.attrs["header/t0"])[0])
        p = np.array([np.ravel(f[f"WV.{sta}.BXP.semp"][:]) for sta, _ in P.receivers()])
    return t0 + dt * np.arange(p.shape[1]), p


def harmonics(t, p, depth):
    """|p_n| / P0, n = 1..NHARM, over the retarded-time window of params.WINDOW."""
    tau = t - depth / P.C0
    sel = (tau >= P.WINDOW[0]) & (tau < P.WINDOW[1])
    tt, pp = tau[sel], p[sel]
    return np.array([2.0 * abs(np.mean(pp * np.exp(-1j * n * P.OMEGA * tt))) / P.P0
                     for n in range(1, NHARM + 1)])


def fubini(sigma):
    n = np.arange(1, NHARM + 1)
    return 2.0 * jv(n, n * sigma) / (n * sigma)


def mendousse(sigma, gamma):
    theta = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    k = np.arange(1, 200)
    a = iv(k, gamma / 2) * np.exp(-k * k * sigma / gamma)
    num = (4.0 / gamma) * ((-1.0) ** (k + 1) * k * a) @ np.sin(np.outer(k, theta))
    den = iv(0, gamma / 2) + 2.0 * ((-1.0) ** k * a) @ np.cos(np.outer(k, theta))
    w = num / den
    return np.array([2.0 * abs(np.mean(w * np.exp(-1j * n * theta))) for n in range(1, NHARM + 1)])


def reference(name):
    """reference1d.py on the case's own model, sampled like the SEM run."""
    cfg = case_config(name)
    dfac, w_sls, scale = (), (), 1.0
    if name == "lossy":
        with h5py.File(ROOT / f"run_{name}" / "OUTPUT_FILES" / "database.h5", "r") as f:
            g = f["fluid"]
            scale = float(np.ravel(g["scale_kappa"][:])[0])
            dfac = np.asarray(g["Dfactor_k"][:])[0, :, 0].astype(float)
            w_sls = np.asarray(g.attrs["w_sls"], dtype=float)
    depths = [d for _, d in P.receivers()]
    pr = reference1d.integrate(lambda t: tuple(float(x) for x in P.drive(t)),
                               P.RHO, P.KAPPA, P.BETA, P.DEPTH, 1.0,
                               float(cfg["simulation"]["dt"]), int(cfg["simulation"]["nstep"]),
                               depths, scale, dfac, w_sls)
    return np.arange(pr.shape[1]) * float(cfg["simulation"]["dt"]), pr


def check():
    ok = True

    def verdict(label, val, tol):
        nonlocal ok
        good = bool(val <= tol)
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {label}: {val:.3e} <= {tol:.1e}")

    results = {}
    refs = {}
    for name in ("lossless", "lossy"):
        t, p = read_traces(name)
        if name not in refs:
            refs[name] = reference(name)
        tr, pr = refs[name]
        results[name] = (t, p)
        print(f"\n=== {name}: P0 = {P.P0:.4g} Pa, xbar = {P.XBAR:g} m"
              + (f", Gamma = {P.GAMMA:g}" if name == "lossy" else ""))
        print(f"{'sigma':>6} {'n':>2} {'SEM':>10} {'ref1d':>10} {'Burgers':>10}")
        e_ref = e_bur = e_dc = 0.0
        for i, (sta, depth) in enumerate(P.receivers()):
            sig = depth / P.XBAR
            hs = harmonics(t, p[i], depth)
            hr = harmonics(tr, pr[i], depth)
            hb = mendousse(sig, P.GAMMA) if name == "lossy" else fubini(sig)
            for n in range(NHARM):
                print(f"{sig:6.2f} {n + 1:2d} {hs[n]:10.5f} {hr[n]:10.5f} {hb[n]:10.5f}")
            e_ref = max(e_ref, np.max(np.abs(hs - hr)))
            e_bur = max(e_bur, np.max(np.abs(hs - hb)))
            # the zero-frequency part of the error: the mean of p - p_ref over the window
            tau = t - depth / P.C0
            sel = (tau >= P.WINDOW[0]) & (tau < P.WINDOW[1])
            dc = np.mean(p[i][sel] - pr[i][sel]) / P.P0
            e_dc = max(e_dc, abs(dc))
            print(f"{'':6} mean of (p - p_ref) over the window = {dc:+.2e} P0")
        verdict(f"{name}: harmonics SEM vs 1-D reference (units of P0)", e_ref, TOL_REF)
        verdict(f"{name}: mean of p - p_ref (units of P0)", e_dc, TOL_DC)
        verdict(f"{name}: harmonics SEM vs {'Fubini' if name == 'lossless' else 'Mendousse'}",
                e_bur, TOL_BURGERS)
        plot(name, t, p, tr, pr)

    t1, p1 = results["lossless"]
    t4, p4 = read_traces("lossless_np4")
    ts, ps = read_traces("lossless_scaled")

    def harm_diff(q):
        return max(np.max(np.abs(harmonics(t1, q[i], d) - harmonics(t1, p1[i], d)))
                   for i, (_, d) in enumerate(P.receivers()))
    print("\n=== MPI and scaling")
    print(f"  4 ranks vs 1: bitwise equal = {np.array_equal(p1, p4)}")
    verdict("lossless, 4 ranks vs 1: max |dp| / P0", np.max(np.abs(p4 - p1)) / P.P0, TOL_MPI)
    verdict("lossless, 4 ranks vs 1: max |d harmonic| / P0", harm_diff(p4), TOL_ROUND_HARM)
    verdict("lossless, rescaled units vs unit scaling: max |dp| / P0",
            np.max(np.abs(ps - p1)) / P.P0, TOL_SCALED)
    verdict("lossless, rescaled vs unit scaling: max |d harmonic| / P0", harm_diff(ps), TOL_ROUND_HARM)

    print("\nall checks passed" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


def plot(name, t, p, tr, pr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = P.receivers()
    fig, ax = plt.subplots(len(recs), 1, figsize=(9, 2.0 * len(recs)), sharex=True)
    for i, (sta, depth) in enumerate(recs):
        tau = t - depth / P.C0
        sel = (tau > 1.0) & (tau < 1.3)
        ax[i].plot(tau[sel], p[i][sel] / P.P0, "C3", lw=1.5, label="xwestervelt")
        ax[i].plot((tr - depth / P.C0)[sel], pr[i][sel] / P.P0, "k--", lw=1.0, label="1-D reference")
        ax[i].set_ylabel(f"sigma={depth / P.XBAR:.2f}")
        ax[i].grid(alpha=0.3)
    ax[0].legend(loc="upper right", fontsize=8)
    ax[-1].set_xlabel("retarded time tau = t - z/c0 [s]")
    fig.suptitle(f"Westervelt plane wave, {name}: p / P0")
    fig.tight_layout()
    fig.savefig(ROOT / f"westervelt_{name}.png", dpi=130)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("setup", "check"):
        sys.exit(__doc__)
    if sys.argv[1] == "setup":
        setup()
    else:
        sys.exit(check())
