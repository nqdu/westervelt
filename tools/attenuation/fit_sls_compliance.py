#!/usr/bin/env python3
"""
Fit generalized-SLS coefficients tau_p, omega_p to a constant-Q target, working on
the COMPLIANCE J = M^-1 rather than on the modulus M.  Companion to fit_sls.py,
which fits M following van Driel & Nissen-Meyer (2014).

What changes relative to fit_sls.py
-----------------------------------
The modulus of a generalized SLS is a relaxation (Maxwell-type) series

    M(w) / M_R = 1 + sum_p tau_p * i x_p / (1 + i x_p),        x_p = w / w_p

which rises from the relaxed M_R at w = 0 to M_R (1 + sum tau_p) at w = inf.
The compliance is the reciprocal quantity and must FALL over the same band, so
its Debye (Voigt/Kelvin-type) series carries the opposite sign:

    J(w) / J_R = 1 - sum_p tau_p * i x_p / (1 + i x_p)
               = 1 - sum_p tau_p x^2/(1+x^2)  -  i sum_p tau_p x/(1+x^2)

With the e^{+iwt} convention, Im M > 0 and Q^-1 = Im M / Re M.  Since
J = 1/M = conj(M)/|M|^2, Im J = -Im M / |M|^2 and Re J = Re M / |M|^2, so

    Q^-1(w) = -Im J / Re J = [ sum_p tau_p x/(1+x^2) ] / [ 1 - sum_p tau_p x^2/(1+x^2) ]

i.e. the SAME numerator as the modulus fit, and a denominator whose sign is
flipped.  Three consequences:

1. The LINEARIZED relation (numerator only) is identical to fit_sls.py's
   eq. (21).  Step 1 -- the dual_annealing optimization -- is therefore exactly
   the same problem, and tau_p * Q is still Q-independent.  Only the correction
   and the evaluation differ.

2. The correction of the linearized coefficients changes sign.  Requiring the
   exact Q^-1 to reproduce the linearized one at each w = w_n, and using that
   widely separated mechanisms contribute tau_p to the denominator sum for
   p < n, tau_n/2 for p = n and ~0 for p > n:

       delta_n (1 + tau_n/2) = 1 - sum_{p<n} delta_p tau_p

   which unrolls to

       delta_0     = 1 / (1 + tau_0 / 2)
       delta_{n+1} = delta_n * (1 - tau_n/2) / (1 + tau_{n+1}/2)         ('exact')

   Note this is BETTER conditioned than the modulus recursion, whose
   1/(1 - tau_0/2) blows up as tau_0 -> 2.

3. A new physical constraint: Re J(inf) = J_R (1 - sum_p tau_p) must stay
   positive, so sum_p tau_p < 1.  Since tau_p ~ u_p / Q this is a LOW-Q limit,
   roughly Q > sum_p u_p.  The fit warns when it is approached and refuses the
   coefficients when it is violated.

   The 'exact' correction enforces this on its own.  Summing its defining
   relation telescopes to

       sum_{p<=n} delta_p tau_p = 1 - delta_n (1 - tau_n / 2)

   so sum_p tau'_p = 1 - delta_{N-1} (1 - tau_{N-1}/2) < 1 for any delta > 0 and
   tau_p < 2 -- the corrected coefficients can approach the limit but never reach
   it.  Only --correction none/recursion can produce an unphysical set, which is
   why the hard check is kept.

Not a drop-in replacement for the solver's coefficients
-------------------------------------------------------
src/database/attenuation_table.cpp (compute_q_sls_model) and the ViscoElastic
constitutive law implement the MODULUS series, denominator 1 + sum tau x^2/(1+x^2).
Coefficients fitted here parametrize a different functional form and must not be
pasted into materials.attenuation.*.tau_sls of a config.yaml expecting fit_sls.py
output -- they would be interpreted with the wrong sign of dispersion.  Use
--emit-yaml only if the consuming code fits the compliance convention above.

Usage
-----
    python fit_sls_compliance.py --fmin 0.01 --fmax 10 --nf 100 --Q 20 --N 5 --seed 1
"""

from __future__ import annotations

import argparse
import numpy as np
from scipy.optimize import dual_annealing


# ----------------------------------------------------------------------------
# forward models
# ----------------------------------------------------------------------------
def q_linear(omega, tau, omega_p):
    """Linearized Q: numerator only, identical to the modulus formulation."""
    x = omega[:, None] / np.asarray(omega_p)[None, :]
    qinv = (x / (1.0 + x * x)) @ tau
    with np.errstate(divide="ignore"):
        return np.where(qinv > 0.0, 1.0 / np.where(qinv > 0.0, qinv, 1.0), np.inf)


def q_sls_compliance(omega, tau, omega_p):
    """Exact Q of a generalized SLS written for the COMPLIANCE.

    Q = Re J / (-Im J) = [1 - sum tau x^2/(1+x^2)] / [sum tau x/(1+x^2)].

    Returns inf where the coefficients are unphysical (non-positive numerator,
    or a denominator driven negative by sum tau_p >= 1), so the misfit rejects
    them rather than silently fitting a negative-Q medium.
    """
    x = omega[:, None] / np.asarray(omega_p)[None, :]
    x2 = x * x
    num = (x / (1.0 + x2)) @ tau
    den = 1.0 - (x2 / (1.0 + x2)) @ tau          # <-- sign flip vs. the modulus
    bad = (num <= 0.0) | (den <= 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(bad, np.inf, den / np.where(bad, 1.0, num))
    return q


def compliance_sls(omega, tau, omega_p, j_relaxed=1.0):
    """Complex compliance J(omega), normalized to the relaxed compliance J_R."""
    x = omega[:, None] / np.asarray(omega_p)[None, :]
    x2 = x * x
    return j_relaxed * (1.0 - (x2 / (1.0 + x2)) @ tau
                        - 1j * ((x / (1.0 + x2)) @ tau))


def modulus_from_compliance(omega, tau, omega_p, j_relaxed=1.0):
    """M(omega) = 1 / J(omega), the modulus implied by the compliance fit."""
    return 1.0 / compliance_sls(omega, tau, omega_p, j_relaxed)


# ----------------------------------------------------------------------------
# correction of the linearized coefficients
# ----------------------------------------------------------------------------
def correct_tau(tau, scheme="exact"):
    """Correct linearized coefficients for the compliance denominator.

    `tau` must be ordered by increasing relaxation frequency.

    scheme : 'exact'     -- delta_0 = 1/(1 + tau_0/2),
                            delta_{n+1} = delta_n (1 - tau_n/2)/(1 + tau_{n+1}/2)
             'recursion' -- the linearization of the above, mirroring the shape of
                            van Driel & Nissen-Meyer eq. (24) with the signs flipped
             'none'      -- return tau unchanged (pure tau-method)
    """
    tau = np.asarray(tau, dtype=float)
    if scheme == "none":
        return tau.copy(), np.ones_like(tau)

    n_mech = tau.size
    delta = np.empty(n_mech)

    if scheme == "exact":
        delta[0] = 1.0 / (1.0 + 0.5 * tau[0])
        for n in range(n_mech - 1):
            delta[n + 1] = delta[n] * (1.0 - 0.5 * tau[n]) / (1.0 + 0.5 * tau[n + 1])
    elif scheme == "recursion":
        delta[0] = 1.0 - 0.5 * tau[0]
        for n in range(n_mech - 1):
            delta[n + 1] = delta[n] - (delta[n] - 0.5) * tau[n] - 0.5 * tau[n + 1]
    else:
        raise ValueError(f"unknown correction scheme '{scheme}'")

    return delta * tau, delta


# ----------------------------------------------------------------------------
# misfit
# ----------------------------------------------------------------------------
def _weights(omega, kind):
    if kind == "linear":
        w = omega.copy()          # w(omega) = omega, van Driel & Nissen-Meyer
    elif kind == "uniform":
        w = np.ones_like(omega)   # w(omega) = 1, most other authors
    else:
        raise ValueError(f"unknown weighting '{kind}'")
    return w / w.sum()


def log_misfit(q_model, q_target, w, literal=False):
    """Weighted log-l2 misfit, van Driel & Nissen-Meyer eq. (18)."""
    if np.any(~np.isfinite(q_model)) or np.any(q_model <= 0.0):
        return 1e6
    r = (np.log(q_target) / np.log(q_model) if literal
         else np.log(q_target / q_model))
    return float(np.sum(w * r * r))


# ----------------------------------------------------------------------------
# inversion
# ----------------------------------------------------------------------------
def fit_sls_compliance(q_target, fmin, fmax, nfsamp, n_mech=3, weighting="linear",
                       correction="exact", tau_max_scaled=10.0, pad_decades=0.3,
                       min_sep=None, maxiter=2000, seed=None, literal=False,
                       verbose=True):
    """Fit tau_p, omega_p of the COMPLIANCE for a constant Q over [fmin, fmax].

    Returns a dict with the linearized coefficients `tau_lin`, the corrected
    ones `tau`, the correction factors `delta`, `omega_p`, `f_p`, the log-l2
    errors of the linearized and of the final (corrected, exact) Q, and
    `tau_sum` = sum_p tau_p, which must stay below 1.
    """
    fsamp = np.logspace(np.log10(fmin), np.log10(fmax), nfsamp)
    omega = 2.0 * np.pi * fsamp
    w = _weights(omega, weighting)

    lo = np.log10(fmin) - pad_decades
    hi = np.log10(fmax) + pad_decades
    span = hi - lo
    if min_sep is None:                       # adaptive default: half of the
        min_sep = 0.5 * span / max(n_mech - 1, 1)   # even log-spacing
    free = span - (n_mech - 1) * min_sep
    if free <= 0.0:
        raise ValueError("min_sep too large for this band and number of "
                         "mechanisms; reduce --min-sep or --N")

    # Frequencies are parametrized by z in [0, 1]^N: sorting them and adding
    # p * min_sep enforces both the ordering (removing the N! permutation
    # degeneracy) and a minimum separation, without which annealing happily
    # stacks several mechanisms on one frequency -- and the correction
    # assumes widely spaced omega_p in the first place.
    bounds = [(0.0, 1.0)] * n_mech + [(0.0, tau_max_scaled)] * n_mech

    def unpack(x):
        z = np.sort(np.asarray(x[:n_mech]))
        f_p = 10.0 ** (lo + z * free + np.arange(n_mech) * min_sep)
        tau = np.asarray(x[n_mech:]) / q_target
        return tau, 2.0 * np.pi * f_p

    def objective(x):
        tau, omega_pp = unpack(x)
        # step 1: misfit of the LINEARIZED model, identical to the modulus fit
        return log_misfit(q_linear(omega, tau, omega_pp), q_target, w, literal)

    res = dual_annealing(objective, bounds, maxiter=maxiter, seed=seed)
    tau_lin, omega_p = unpack(res.x)

    # step 2: correct the coefficients for the compliance denominator
    tau, delta = correct_tau(tau_lin, scheme=correction)

    # step 3: evaluate with the exact relation
    eps_lin = np.sqrt(log_misfit(q_sls_compliance(omega, tau_lin, omega_p),
                                 q_target, w))
    eps = np.sqrt(log_misfit(q_sls_compliance(omega, tau, omega_p), q_target, w))

    # Re J(inf) = J_R (1 - sum tau_p): the compliance must not cross zero
    tau_sum = float(np.sum(tau))

    if verbose:
        print(f"quantity fitted             : compliance J = M^-1, "
              f"Q^-1 = -Im J / Re J")
        print(f"target Q                    : {q_target:g}")
        print(f"band                        : {fmin:g} - {fmax:g} Hz "
              f"({np.log10(fmax / fmin):.2f} decades, {nfsamp} samples)")
        print(f"mechanisms                  : {n_mech}")
        print(f"correction                  : {correction}")
        print(f"min. separation of omega_p  : {min_sep:.3f} decades")
        print(f"log-l2 err, uncorrected     : {100 * eps_lin:.3f} %")
        print(f"log-l2 err, corrected       : {100 * eps:.3f} %")
        print(f"sum tau_p (must be < 1)     : {tau_sum:.6f}")
        print(f"J(inf) / J_R                : {1.0 - tau_sum:.6f}")
        print(f"\n{'p':>3} {'f_p [Hz]':>14} {'omega_p [rad/s]':>16} "
              f"{'tau_p':>14} {'tau_p * Q':>11} {'delta_p':>9}")
        for p in range(n_mech):
            print(f"{p:>3} {omega_p[p] / (2 * np.pi):14.6e} {omega_p[p]:16.6e} "
                  f"{tau[p]:14.6e} {tau[p] * q_target:11.6f} {delta[p]:9.4f}")
        print("\n(tau_p * Q of the LINEARIZED fit is independent of Q -- store "
              "these\n and rescale + re-correct for every value of Q in the model:)")
        print(" u_p = tau_lin_p * Q =",
              np.array2string(tau_lin * q_target, precision=6))

    if tau_sum >= 1.0:
        raise ValueError(
            f"sum tau_p = {tau_sum:.4f} >= 1: the compliance J(w) crosses zero "
            f"inside the band, so this Q is below what {n_mech} mechanisms can "
            f"represent in the compliance formulation. Increase --N or --Q.")
    if tau_sum > 0.5:
        print(f"\nWARNING sum tau_p = {tau_sum:.4f} is a large fraction of the "
              f"limit 1.\n        The compliance loses more than half its value "
              f"across the band;\n        the widely-separated-mechanism "
              f"assumption behind the correction\n        is getting weak. "
              f"Consider a larger --N.")

    return dict(tau=tau, tau_lin=tau_lin, delta=delta, omega_p=omega_p,
                f_p=omega_p / (2.0 * np.pi), eps=eps, eps_lin=eps_lin,
                q_target=q_target, tau_sum=tau_sum, result=res)


# ----------------------------------------------------------------------------
# plot
# ----------------------------------------------------------------------------
def plot_q(fit, fmin, fmax, fname="sls_fit_compliance.png", show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q_target = fit["q_target"]
    f = np.logspace(np.log10(0.1 * fmin), np.log10(10.0 * fmax), 2000)
    omega = 2.0 * np.pi * f

    q_unc = q_sls_compliance(omega, fit["tau_lin"], fit["omega_p"])
    q_cor = q_sls_compliance(omega, fit["tau"], fit["omega_p"])
    jj = compliance_sls(omega, fit["tau"], fit["omega_p"])

    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(7.5, 8.4), sharex=True,
                                        gridspec_kw=dict(hspace=0.08))

    for ax in (ax0, ax1, ax2):
        ax.axvspan(fmin, fmax, color="0.86", zorder=0, label="optimization band")
        for fp in fit["f_p"]:
            ax.axvline(fp, ls="--", lw=1.0, color="0.4", zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(f[0], f[-1])
        ax.grid(alpha=0.3, which="both")

    ax0.axhline(q_target, color="k", lw=1.2, label=f"target $Q$ = {q_target:g}")
    ax0.plot(f, q_unc, color="tab:blue", lw=1.6,
             label=f"linearized, $\\epsilon$ = {100 * fit['eps_lin']:.2f} %")
    ax0.plot(f, q_cor, color="crimson", lw=1.8,
             label=f"corrected, $\\epsilon$ = {100 * fit['eps']:.2f} %")
    ax0.set_ylim(0.7 * q_target, 1.45 * q_target)
    ax0.set_ylabel("quality factor $Q$")
    ax0.legend(loc="upper left", fontsize=9, framealpha=0.9,
               title=f"$N$ = {len(fit['tau'])}, compliance fit", title_fontsize=9)

    band = (f >= fmin) & (f <= fmax)
    ax1.axhline(0.0, color="k", lw=1.2)
    ax1.plot(f, 100.0 * (q_unc / q_target - 1.0), color="tab:blue", lw=1.6)
    ax1.plot(f, 100.0 * (q_cor / q_target - 1.0), color="crimson", lw=1.8)
    finite = np.isfinite(q_unc[band])
    m = max(np.percentile(np.abs(100.0 * (q_unc[band][finite] / q_target - 1.0)), 98),
            1e-3)
    ax1.set_ylim(-2.0 * m, 2.0 * m)
    ax1.set_ylabel("relative error of $Q$ / %")

    # the dispersion the fit implies: J falls, M = 1/J rises
    ax2.plot(f, jj.real, color="tab:green", lw=1.8, label=r"$\mathrm{Re}\,J / J_R$")
    ax2.plot(f, -jj.imag, color="tab:orange", lw=1.6,
             label=r"$-\mathrm{Im}\,J / J_R$")
    ax2.plot(f, 1.0 / jj.real, color="0.35", lw=1.2, ls=":",
             label=r"$\mathrm{Re}\,(1/J)\;\approx\; M / M_R$")
    ax2.axhline(1.0 - fit["tau_sum"], color="tab:green", lw=0.9, ls="--")
    ax2.set_ylabel("normalized compliance")
    ax2.set_xlabel("frequency / Hz")
    ax2.legend(loc="best", fontsize=9, framealpha=0.9)

    fig.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\nfigure written to {fname}")
    if show:
        plt.show()
    return fig


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fmin", type=float, required=True, help="lower band limit [Hz]")
    p.add_argument("--fmax", type=float, required=True, help="upper band limit [Hz]")
    p.add_argument("--nf", type=int, default=100,
                   help="number of log-spaced frequency samples in the misfit")
    p.add_argument("--Q", type=float, default=50.0, help="target (constant) Q")
    p.add_argument("--N", type=int, default=3, help="number of SLS mechanisms")
    p.add_argument("--correction", choices=["exact", "recursion", "none"],
                   default="exact", help="correction applied to the "
                   "linearized coefficients")
    p.add_argument("--weighting", choices=["linear", "uniform"], default="linear",
                   help="frequency weighting w(omega) in the misfit")
    p.add_argument("--maxiter", type=int, default=2000, help="dual_annealing maxiter")
    p.add_argument("--seed", type=int, default=None, help="RNG seed")
    p.add_argument("--tau-max-scaled", type=float, default=10.0,
                   help="upper bound on tau_p * Q")
    p.add_argument("--pad-decades", type=float, default=0.3,
                   help="how far outside the band omega_p may move")
    p.add_argument("--min-sep", type=float, default=None,
                   help="minimum separation of the omega_p in decades "
                        "(default: half the even log-spacing)")
    p.add_argument("--literal-misfit", action="store_true",
                   help="use eq. (18) exactly as printed (degenerate; for testing)")
    p.add_argument("--emit-yaml", action="store_true",
                   help="also print w_sls / tau_sls in config.yaml form. These "
                        "parametrize the COMPLIANCE series and are NOT "
                        "interchangeable with fit_sls.py output -- see the module "
                        "docstring before using them")
    p.add_argument("--out", default="sls_fit_compliance.png", help="output figure")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()

    if a.fmax <= a.fmin:
        p.error("--fmax must be larger than --fmin")

    fit = fit_sls_compliance(a.Q, a.fmin, a.fmax, a.nf, n_mech=a.N,
                             weighting=a.weighting, correction=a.correction,
                             tau_max_scaled=a.tau_max_scaled,
                             pad_decades=a.pad_decades, min_sep=a.min_sep,
                             maxiter=a.maxiter, seed=a.seed,
                             literal=a.literal_misfit)

    if a.emit_yaml:
        print("\n# COMPLIANCE-series coefficients: J/J_R = 1 - sum tau_p ix/(1+ix).")
        print("# The solver's compute_q_sls_model implements the MODULUS series;")
        print("# do not paste these where fit_sls.py output is expected.")
        print("w_sls: ", fit["omega_p"].tolist())
        print("tau_sls: ", (fit["tau"] * a.Q).tolist())

    plot_q(fit, a.fmin, a.fmax, fname=a.out, show=a.show)


if __name__ == "__main__":
    main()
