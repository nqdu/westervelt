#!/usr/bin/env python3
"""Checks for the thermoelastic (TASI) example.

There is no closed form for a heat pulse in a coupled thermoelastic solid, so
this does not compare against one. It re-runs `xtasi` at several values of the
thermal expansion coefficient alpha -- the last field of the domain entry's
`heat` property string -- and checks the three things that would break if the
monolithic assembly of heat.pdf (29) were wrong, each of which has a known answer:

  1. alpha = 0 must leave the solid EXACTLY at rest. gamma = 3*kappa*alpha
     multiplies both coupling blocks that touch the U row, so with alpha = 0
     there is no path at all from Theta into the displacement. Any leak -- a
     stray term, a sign on the wrong block, a load built from the wrong history
     vector -- shows up here at full precision rather than as a small
     discrepancy.

  2. While the coupling is weak the displacement must scale LINEARLY with
     alpha, because gamma enters the U row linearly and the back-coupling is
     still negligible. And the motion must be OUTWARD at every receiver: a solid
     that is heated expands. Linearity fixes the magnitude of C_utheta, this
     fixes its sign.

  3. Strong coupling must redistribute the thermal field in a specific
     direction, and it is a direction rather than a magnitude that is being
     checked, because symmetry alone would not pin the SIGN of the
     T_0*C_utheta^T term of heat.pdf (21) row 3. That term drains the thermal
     peak into the solid (thermoelastic damping), while the dilatation it drives
     carries energy outward far faster than conduction alone. So the PEAK of
     theta must fall and the FAR FIELD must rise -- and getting the sign wrong
     would reverse both at once.

     The peak is the global max over the mesh, which the solver prints; the far
     field is the receiver at r = 2. A single receiver cannot show both, which is
     why the earlier version of this script -- reading only the receiver -- had
     the direction backwards.

Run ./run.sh first: this reuses the mesh it builds. alpha is stored in the
material database, so every value re-runs xgen_database before xtasi.
"""
import re
import subprocess
import sys

import h5py
import numpy as np

CONFIG = "DATA/config.yaml"
BIN_DIR = "../../bin"
RECV = "TE.R002"          # the closest receiver, r = 2


def set_alpha(alpha):
    """Rewrite alpha, the LAST field of the `heat` property string, in place."""
    with open(CONFIG) as f:
        text = f.read()
    new, n = re.subn(r'^(\s*heat:\s*"3\s+\S+(?:\s+\S+)+?)\s+\S+"',
                     rf'\g<1> {alpha:g}"', text, count=1, flags=re.M)
    if n != 1:
        raise RuntimeError(f"could not find the heat property string in {CONFIG}")
    with open(CONFIG, "w") as f:
        f.write(new)


def run(alpha):
    """Run xtasi at one alpha. Returns (t, u_radial, theta, gmres_per_step)."""
    set_alpha(alpha)
    subprocess.run(["mpirun", "-np", "1", f"{BIN_DIR}/xgen_database"],
                   check=True, capture_output=True, text=True)
    out = subprocess.run(["mpirun", "-np", "1", f"{BIN_DIR}/xtasi"],
                         check=True, capture_output=True, text=True).stdout

    iters = [float(m) for m in
             re.findall(r"average GMRES iterations per step is ([0-9.]+)", out)]

    # global max|theta| over the mesh, printed every stability_check_interval
    # steps. The receivers cannot supply this: the peak sits at the source.
    peak = max(float(m) for m in
               re.findall(r"max norm temperature perturbation = ([0-9.eE+-]+)", out))

    with h5py.File("OUTPUT_FILES/seismograms_el.h5", "r") as f:
        dt = float(np.atleast_1d(f.attrs["header/delta"])[0])
        t0 = float(np.atleast_1d(f.attrs["header/t0"])[0])
        npts = int(np.atleast_1d(f.attrs["header/npts"])[0])
        # the receivers sit on the +x axis, so BHX *is* the radial component
        radial = {k[:-len(".BHX.semd")]: f[k][:].ravel()
                  for k in f.keys() if k.endswith(".BHX.semd")}
        u = radial[RECV]

    with h5py.File("OUTPUT_FILES/seismograms_heat.h5", "r") as f:
        T0 = float(np.atleast_1d(f.attrs["header/T0"])[0])
        theta = f[RECV + ".T"][:].ravel() - T0   # the file carries the total T

    return (t0 + dt * np.arange(npts), u, theta,
            (iters[-1] if iters else np.nan), peak, radial)


def main():
    with open(CONFIG) as f:
        original = f.read()

    ok = True
    try:
        # --- 1. uncoupled: the solid must not move at all ------------------
        t, u0, th0, it0, peak0, _ = run(0.0)
        if np.any(u0 != 0.0):
            print(f"FAIL  alpha = 0 moved the solid: max|u| = "
                  f"{np.abs(u0).max():.3e}")
            ok = False
        else:
            print(f"pass  alpha = 0: u = 0 at every one of {len(u0)} samples")

        # --- 2. weak coupling is linear in alpha -------------------------
        _, u1, _, _, _, rad1 = run(1e-5)
        _, u2, _, _, _, _ = run(2e-5)
        p1, p2 = np.abs(u1).max(), np.abs(u2).max()
        ratio = p2 / p1 if p1 > 0 else np.nan
        if not np.isfinite(ratio) or abs(ratio - 2.0) > 0.05:
            print(f"FAIL  doubling alpha changed max|u| by x{ratio:.4f}, "
                  f"expected x2")
            ok = False
        else:
            print(f"pass  doubling alpha doubles max|u|: x{ratio:.4f}")

        # --- 2b. and it points outward, because heating expands ------------
        inward = {n: v[np.argmax(np.abs(v))] for n, v in sorted(rad1.items())
                  if v[np.argmax(np.abs(v))] <= 0}
        if inward:
            print(f"FAIL  heating pulled the solid INWARD at {sorted(inward)}: "
                  f"peak u_x = {list(inward.values())}")
            ok = False
        else:
            peaks = {n: v[np.argmax(np.abs(v))] for n, v in sorted(rad1.items())}
            print("pass  heating pushes the solid outward: peak u_x = " +
                  ", ".join(f"{n} {v:+.3e}" for n, v in peaks.items()))

        # --- 3a. strong coupling drains the thermal PEAK -------------------
        _, u3, th3, it3, peak3, _ = run(5e-2)
        if not peak3 < 0.9 * peak0:
            print(f"FAIL  strong coupling did not cool the peak: {peak3:.4e} vs "
                  f"uncoupled {peak0:.4e}")
            ok = False
        else:
            print(f"pass  strong coupling cools the peak: {peak3:.4e} vs "
                  f"{peak0:.4e} uncoupled "
                  f"({100 * (1 - peak3 / peak0):.1f}% lower)")

        # --- 3b. ... and warms the far field -------------------------------
        f0, f3 = np.abs(th0).max(), np.abs(th3).max()
        if not f3 > 1.5 * f0:
            print(f"FAIL  strong coupling did not warm the far field at {RECV}: "
                  f"{f3:.4e} vs uncoupled {f0:.4e}")
            ok = False
        else:
            print(f"pass  strong coupling warms {RECV}: {f3:.4e} vs {f0:.4e} "
                  f"uncoupled (x{f3 / f0:.2f})")

        print(f"\nGMRES iterations per step: {it0:.1f} uncoupled, "
              f"{it3:.1f} strongly coupled")

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            ax[0].plot(t, th0, label=r"$\alpha = 0$")
            ax[0].plot(t, th3, label=r"$\alpha = 5\times10^{-2}$")
            ax[0].set_xlabel("time")
            ax[0].set_ylabel(r"$\theta$")
            ax[0].set_title(f"thermal field at {RECV}")
            ax[0].legend()
            ax[1].plot(t, u1, label=r"$\alpha = 1\times10^{-5}$")
            ax[1].plot(t, 0.5 * u2, "--", label=r"$\frac{1}{2}\,u(2\alpha)$")
            ax[1].set_xlabel("time")
            ax[1].set_ylabel(r"$u_x$")
            ax[1].set_title("thermoelastic displacement (linearity)")
            ax[1].legend()
            fig.tight_layout()
            fig.savefig("benchmark.png", dpi=110)
            print("figure written to benchmark.png")
        except ImportError:
            print("(matplotlib not available, skipping the figure)")
    finally:
        # leave the deck exactly as it was found -- the database too: alpha is
        # stored in it, so restoring config.yaml alone would leave the next xtasi
        # run using whichever alpha was swept last
        with open(CONFIG, "w") as f:
            f.write(original)
        subprocess.run(["mpirun", "-np", "1", f"{BIN_DIR}/xgen_database"],
                       check=True, capture_output=True, text=True)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
