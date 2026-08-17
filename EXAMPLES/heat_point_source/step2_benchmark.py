#!/usr/bin/env python3
"""
Compare the simulated temperature against the analytic point-source solution.

For an instantaneous unit heat pulse released at the origin of a uniform
infinite medium, the temperature perturbation is the 3D heat kernel

    G(r, t) = Q / (rho_c * (4 pi alpha t)^{3/2}) * exp(-r^2 / (4 alpha t)),
    alpha   = k / rho_c.

The solver does not inject a true delta in time -- it injects the unit-area
Gaussian source time function -- so the fair comparison convolves G with that
same stf rather than assuming an impulse. The convolution is done on the solver's
own time grid, which also absorbs the t0 offset the solver applies internally.
"""

import numpy as np
import h5py

# --- model, matching DATA/tomo_files/tomo_uniform.xyz.heat --------------------
RHO_C = 1.0
K = 1.0
ALPHA = K / RHO_C
Q = 1.0  # source.in: factor * heat rate

# SeisOBS.cpp
SOURCE_DECAY_MIMIC_TRIANGLE = 1.628


def gaussian(t, f0):
    """detail::gaussian in share/wavelet/stf_subs.cpp -- unit area."""
    hdur = 1.0 / f0
    return np.exp(-((t / hdur) ** 2)) / (np.sqrt(np.pi) * hdur)


def green(r, t):
    """Heat kernel, zero for t <= 0."""
    out = np.zeros_like(t)
    m = t > 0
    out[m] = (
        Q
        / (RHO_C * (4.0 * np.pi * ALPHA * t[m]) ** 1.5)
        * np.exp(-(r**2) / (4.0 * ALPHA * t[m]))
    )
    return out


def main():
    with h5py.File("OUTPUT_FILES/seismograms_heat.h5", "r") as f:
        # the writer attaches header attributes to the root with the literal
        # path as the name, matching ElasticSolver::write_seismograms
        dt = float(np.atleast_1d(f.attrs["header/delta"])[0])
        t0 = float(np.atleast_1d(f.attrs["header/t0"])[0])
        nstep = int(np.atleast_1d(f.attrs["header/npts"])[0])
        names = sorted(k[:-2] for k in f.keys() if k.endswith(".T"))
        sim = {n: f[n + ".T"][:] for n in names}

    # the solver samples at t = t0 + it*dt, with the stf centred on t = 0
    t = t0 + dt * np.arange(nstep)

    # source.in
    f0 = 5.0
    stf = gaussian(t, f0 * SOURCE_DECAY_MIMIC_TRIANGLE)

    # receiver radii, from DATA/receivers.in
    radii = {"HT.R002": 2.0, "HT.R003": 3.0, "HT.R004": 4.0}

    print(f"{'recv':>6} {'r':>5} {'peak sim':>12} {'peak ref':>12} "
          f"{'rel L2':>10} {'rel peak':>10}")
    worst = 0.0
    for name in names:
        r = radii[name]

        # theta(t) = (stf * G)(t), on the solver's grid
        ref = dt * np.convolve(stf, green(r, np.arange(nstep) * dt))[:nstep]
        obs = sim[name]

        # compare only where the reference is meaningful: before the pulse
        # arrives both curves are ~0 and the relative error is meaningless
        m = ref > 0.01 * ref.max()
        rel_l2 = np.linalg.norm(obs[m] - ref[m]) / np.linalg.norm(ref[m])
        rel_pk = abs(obs.max() - ref.max()) / ref.max()
        worst = max(worst, rel_l2)
        print(f"{name:>6} {r:5.1f} {obs.max():12.5e} {ref.max():12.5e} "
              f"{rel_l2:10.3%} {rel_pk:10.3%}")

    print(f"\nworst relative L2 misfit: {worst:.3%}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not available, skipping the figure)")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, name in enumerate(names):
        r = radii[name]
        ref = dt * np.convolve(stf, green(r, np.arange(nstep) * dt))[:nstep]
        c = f"C{i}"
        ax.plot(t, sim[name], c, lw=2, label=f"{name}  r={r:g}  (SEM)")
        ax.plot(t, ref, "k--", lw=1)
    ax.plot([], [], "k--", lw=1, label="analytic")
    ax.set_xlabel("time")
    ax.set_ylabel(r"$\theta$")
    ax.set_title(r"point heat source, $\alpha=1$")
    ax.legend()
    fig.tight_layout()
    fig.savefig("benchmark.png", dpi=140)
    print("figure written to benchmark.png")


if __name__ == "__main__":
    main()
