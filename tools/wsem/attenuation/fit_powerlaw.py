#!/usr/bin/env python3
"""
Prony (SLS) coefficients for a power-law fluid, Westervelt.pdf sections 2-3.

The target is the power-law attenuation and its Szabo dispersion, eqs. (7)-(8),

    alpha(w) = alpha0 |w/w0|^y0,                       eps0 = alpha0 c0 / w0,
    1/c_p(w) = 1/c0 + (alpha0/w0) tan(pi y0/2) [(w/w0)^(y0-1) - 1]   (y0 != 1)
             = 1/c0 - (2 alpha0/(pi w0)) ln(w/w0)                      (y0 = 1),

and the model the solver integrates is the compliance (inverse modulus) series (11)

    kappa_P^-1(w) = kappa_R^-1 (1 - sum_l a_l i w/(w_l + i w)).

Because the loss is weak, a_l = eps0 a_l^0(y0) (15), and the NORMALIZED strengths
a_l^0 >= 0 solve the linear, alpha0-independent least-squares problem (18),

    min_{a^0 >= 0} sum_j | sum_l a_l^0 (i w_j/(w_l + i w_j) - i w_c/(w_l + i w_c))
                           + 2 [tan(pi y0/2) - i] [(w_j/w0)^(y0-1) - (w_c/w0)^(y0-1)] |^2,

real and imaginary parts stacked with unit weights; at y0 = 1 the second line is
-(4/pi) ln(w_j/w_c). It is evaluated here in a form that is smooth through y0 = 1
(the same as powerlaw_dispersion() in src/database/attenuation_model.cpp), so y0
close to 1 is not a special case.

Poles, eq. (13), log-spaced over [w_min/eta_pole, eta_pole w_max] with
eta_pole = 10^pole_pad_decades > 1; least-squares samples, eq. (12), log-spaced over
[w_min/eta, eta w_max] with eta = 10^pad_decades >= 1. Both are options here, not
config keys (plan U7): the code only restores a_l = eps0 a_l^0 and kappa_R (21) per
grid point, in set_powerlaw_model().

Output
------
The block to paste under materials.attenuation of DATA/config.yaml, including
`fit_inputs`, which xgen_database compares with the config's own freq_ref,
freq_range and y0 (relative 1e-6) and refuses to run when they differ: the a_l^0
depend on all three.

With --alpha0 and --c0 the script also restores the model exactly as the code does
((15), (21), (22)), rebuilds alpha(w) and c_p(w) from it through (6), compares them
with the targets (7)-(8) on an independent grid over the original band [fmin, fmax],
and plots them. --print-factors prints the per-point factors scale_kappa and
Dfactor_k the database would store, for checking the C++ against.

Usage
-----
    python fit_powerlaw.py --fmin 2 --fmax 40 --fref 10 --y0 1.5 --N 6 \\
        --alpha0 8e-4 --c0 1500
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.optimize import nnls


# ----------------------------------------------------------------------------
# power law, eqs. (7)-(9), smooth through y0 = 1
# ----------------------------------------------------------------------------
def _expm1_over_x(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = x != 0.0
    out[nz] = np.expm1(x[nz]) / x[nz]
    return out


def _sinc_half_pi(d):
    t = 0.5 * np.pi * d
    return 1.0 if t == 0.0 else np.sin(t) / t


def dispersion(y0, log_ratio):
    """D = tan(pi y0/2) [exp((y0-1) L) - 1], L = ln(w/w0), so c0/c_p = 1 + eps0 D.

    Written as -(2/pi) L cos(pi d/2) [expm1(dL)/(dL)] / [sin(pi d/2)/(pi d/2)],
    d = y0 - 1, a product of factors that are smooth through d = 0, where it is the
    logarithmic limit of (8).
    """
    d = y0 - 1.0
    L = np.asarray(log_ratio, dtype=float)
    return (-(2.0 / np.pi) * L * np.cos(0.5 * np.pi * d)
            * _expm1_over_x(d * L) / _sinc_half_pi(d))


def target_alpha_cp(omega, y0, alpha0, c0, w0):
    """alpha(w) and c_p(w) of (7)-(8)."""
    eps0 = alpha0 * c0 / w0
    alpha = alpha0 * (omega / w0) ** y0
    cp = c0 / (1.0 + eps0 * dispersion(y0, np.log(omega / w0)))
    return alpha, cp


def kappa_pl_inv(omega, y0, alpha0, c0, w0, rho=1.0):
    """The untruncated power-law inverse modulus (9)."""
    alpha, cp = target_alpha_cp(omega, y0, alpha0, c0, w0)
    return (1.0 / cp - 1j * alpha / omega) ** 2 / rho


# ----------------------------------------------------------------------------
# the normalized fit, eqs. (12), (13), (18)
# ----------------------------------------------------------------------------
def poles(fmin, fmax, n, pole_pad_decades):
    """w_l of (13), rad/s, ascending."""
    if n < 2:
        raise ValueError("--N must be >= 2, eq. (13)")
    if pole_pad_decades <= 0.0:
        raise ValueError("--pole-pad-decades must be > 0 (eta_pole > 1), eq. (13)")
    eta = 10.0 ** pole_pad_decades
    wmin, wmax = 2.0 * np.pi * fmin, 2.0 * np.pi * fmax
    l = np.arange(n)
    return (wmin / eta) * (eta * eta * wmax / wmin) ** (l / (n - 1.0))


def samples(fmin, fmax, pad_decades, nf):
    """w_j of (12), rad/s."""
    if pad_decades < 0.0:
        raise ValueError("--pad-decades must be >= 0 (eta >= 1), eq. (12)")
    eta = 10.0 ** pad_decades
    wmin, wmax = 2.0 * np.pi * fmin, 2.0 * np.pi * fmax
    return np.logspace(np.log10(wmin / eta), np.log10(eta * wmax), nf)


def prony_ratio_term(omega, wl, wc):
    """i w/(w_l + i w) - i w_c/(w_l + i w_c), shape (nw, N): the first line of (18)."""
    iw = 1j * np.asarray(omega)[:, None]
    iwc = 1j * wc
    return iw / (wl[None, :] + iw) - iwc / (wl[None, :] + iwc)


def powerlaw_ratio_term(omega, y0, w0, wc):
    """2 [tan(pi y0/2) - i][(w/w0)^(y0-1) - (w_c/w0)^(y0-1)]: the second line of (18).

    (w/w0)^d - (w_c/w0)^d = (w_c/w0)^d expm1(d ln(w/w_c)) and
    tan(pi y0/2) expm1(d L) = dispersion(y0, L), so at y0 = 1 this is the
    -(4/pi) ln(w/w_c) of the text, reached continuously.
    """
    d = y0 - 1.0
    Lj = np.log(np.asarray(omega) / wc)
    rc = np.exp(d * np.log(wc / w0))
    return 2.0 * rc * dispersion(y0, Lj) - 2.0j * rc * np.expm1(d * Lj)


def fit_normalized(fmin, fmax, fref, y0, n, pad_decades, pole_pad_decades, nf):
    """a_l^0(y0) >= 0 of (18) by non-negative least squares."""
    if not (0.0 < y0 <= 2.0):
        raise ValueError("--y0 must be in (0, 2]")
    if not (0.0 < fmin < fmax):
        raise ValueError("need 0 < fmin < fmax")
    w0 = 2.0 * np.pi * fref
    wc = 2.0 * np.pi * np.sqrt(fmin * fmax)
    wl = poles(fmin, fmax, n, pole_pad_decades)
    wj = samples(fmin, fmax, pad_decades, nf)

    B = prony_ratio_term(wj, wl, wc)
    T = powerlaw_ratio_term(wj, y0, w0, wc)
    A = np.vstack([B.real, B.imag])
    b = -np.concatenate([T.real, T.imag])
    a0, rnorm = nnls(A, b, maxiter=50 * n)
    rel = rnorm / max(np.linalg.norm(b), np.finfo(float).tiny)
    return dict(w_sls=wl, a0=a0, w0=w0, wc=wc, rnorm=rnorm, rel_residual=rel,
                fmin=fmin, fmax=fmax, fref=fref, y0=y0, nf=nf,
                pad_decades=pad_decades, pole_pad_decades=pole_pad_decades)


# ----------------------------------------------------------------------------
# restoring the model, eqs. (15), (21), (22) -- what set_powerlaw_model() does
# ----------------------------------------------------------------------------
def restore(fit, eps0):
    """scale = kappa0 kappa_U^-1 and Dfactor_l = kappa0 kappa_R^-1 a_l w_l."""
    a0, wl, w0, wc, y0 = fit["a0"], fit["w_sls"], fit["w0"], fit["wc"], fit["y0"]
    a = eps0 * a0                                                    # (15)
    sum_a = a.sum()
    if sum_a >= 1.0:
        raise ValueError(f"sum a_l = {sum_a:.4g} >= 1: kappa_U^-1 would not be "
                         f"positive; eps0 must stay below 1/sum a_l^0 = "
                         f"{1.0 / a0.sum():.4g}")
    d = y0 - 1.0
    slow_c = 1.0 + eps0 * dispersion(y0, np.log(wc / w0))           # c0/c_p(w_c)
    att_c = eps0 * np.exp(d * np.log(wc / w0))                      # alpha c0 / w_c
    band = 1.0 - np.sum(a * wc ** 2 / (wl ** 2 + wc ** 2))
    relaxed = (slow_c ** 2 - att_c ** 2) / band                     # (21), kappa0/kappa_R
    scale = relaxed * (1.0 - sum_a)                                  # (22)
    dfactor = relaxed * a * wl
    return dict(scale=float(scale), dfactor=dfactor, relaxed=float(relaxed),
                sum_a=float(sum_a), a=a)


def model_alpha_cp(omega, scale, dfactor, wl, c0):
    """alpha(w), c_p(w) of the restored model via (6).

    kappa0 kappa_P^-1(w) = scale + sum_l Dfactor_l/(w_l + i w), and with
    kappa0 = rho c0^2, (6) gives k/w = sqrt(rho kappa_P^-1) = (1/c0) sqrt(z): the
    principal root, Re > 0, is 1/c_p - i alpha/w.
    """
    w = np.asarray(omega, dtype=float)
    z = scale + np.sum(dfactor[None, :] / (wl[None, :] + 1j * w[:, None]), axis=1)
    s = np.sqrt(z)
    return -s.imag * w / c0, c0 / s.real


def check(fit, alpha0, c0, nf_check=2001):
    """Spectral errors of the restored model on an independent grid over [fmin, fmax]."""
    w0, wc, y0 = fit["w0"], fit["wc"], fit["y0"]
    eps0 = alpha0 * c0 / w0
    r = restore(fit, eps0)
    w = 2.0 * np.pi * np.logspace(np.log10(fit["fmin"]), np.log10(fit["fmax"]), nf_check)
    a_m, c_m = model_alpha_cp(w, r["scale"], r["dfactor"], fit["w_sls"], c0)
    a_t, c_t = target_alpha_cp(w, y0, alpha0, c0, w0)

    # the complex inverse moduli, normalized to kappa0^-1 (rho = 1, c0 as given)
    kp = (r["scale"] + np.sum(r["dfactor"][None, :] /
                              (fit["w_sls"][None, :] + 1j * w[:, None]), axis=1)) / c0 ** 2
    kpl = kappa_pl_inv(w, y0, alpha0, c0, w0)
    kp_c = (r["scale"] + np.sum(r["dfactor"] / (fit["w_sls"] + 1j * wc))) / c0 ** 2
    kpl_c = kappa_pl_inv(np.array([wc]), y0, alpha0, c0, w0)[0]

    # dispersion c_p(w) - c0 as a fraction of its own range over the band
    disp_t = c_t - c0
    disp_range = max(np.ptp(disp_t), np.finfo(float).tiny)
    return dict(
        eps0=eps0, restore=r, omega=w, alpha_model=a_m, cp_model=c_m,
        alpha_target=a_t, cp_target=c_t,
        err_alpha_max=float(np.max(np.abs(a_m / a_t - 1.0))),
        err_alpha_rms=float(np.sqrt(np.mean((a_m / a_t - 1.0) ** 2))),
        err_cp_max=float(np.max(np.abs(c_m / c_t - 1.0))),
        err_disp_max=float(np.max(np.abs((c_m - c0) - disp_t)) / disp_range),
        err_kinv_max=float(np.max(np.abs(kp / kpl - 1.0))),
        err_ratio_max=float(np.max(np.abs(kp / kp_c - kpl / kpl_c))),       # (14)
        err_im_wc=float(abs((kp_c - kpl_c).imag) / abs(kpl_c)),
        loss_edge=float(eps0 * max((fit["fmin"] / fit["fref"]) ** (y0 - 1.0),
                                   (fit["fmax"] / fit["fref"]) ** (y0 - 1.0))),
    )


# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------
def yaml_block(fit, keep):
    fmt = lambda v: "[" + ", ".join(f"{x:.10g}" for x in v) + "]"
    wl, a0 = fit["w_sls"][keep], fit["a0"][keep]
    fr = f"[{fit['fmin']:.10g}, {fit['fmax']:.10g}]"
    lines = [
        "# ---- paste under materials in DATA/config.yaml ----",
        "# power-law fluid, Westervelt.pdf (7)-(8); w_sls = poles (13) in rad/s,",
        "# tau_sls = normalized strengths a_l^0(y0) of (18). xgen_database restores",
        "# a_l = eps0 a_l^0 per point; fit_inputs must match freq_ref, the fluid's",
        "# freq_range and y0 of this config (it refuses to run otherwise).",
        "# Fitted with: " + " ".join([
            f"--fmin {fit['fmin']:.10g}", f"--fmax {fit['fmax']:.10g}",
            f"--fref {fit['fref']:.10g}", f"--y0 {fit['y0']:.10g}",
            f"--N {fit['w_sls'].size}", f"--pad-decades {fit['pad_decades']:g}",
            f"--pole-pad-decades {fit['pole_pad_decades']:g}", f"--nf {fit['nf']}"]),
        "  attenuation:",
        f"    freq_ref: {fit['fref']:.10g}       # shared with the solid, if any",
        "    user_att: true",
        "    # user_att also reads a solid: block, required even when the mesh has no",
        "    # solid (any w_sls/tau_sls there is then unused)",
        "    fluid:",
        "      model: power_law",
        f"      y0: {fit['y0']:.10g}",
        f"      freq_range: {fr}",
        f"      w_sls:   {fmt(wl)}",
        f"      tau_sls: {fmt(a0)}",
        f"      fit_inputs: {{freq_ref: {fit['fref']:.10g}, freq_range: {fr}, "
        f"y0: {fit['y0']:.10g}}}",
    ]
    return "\n".join(lines)


def plot(fit, chk, alpha0, c0, fname, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # a wider grid than the check, to show the continuation outside the band
    f = np.logspace(np.log10(fit["fmin"]) - 1.0, np.log10(fit["fmax"]) + 1.0, 1500)
    w = 2.0 * np.pi * f
    r = chk["restore"]
    a_m, c_m = model_alpha_cp(w, r["scale"], r["dfactor"], fit["w_sls"], c0)
    a_t, c_t = target_alpha_cp(w, fit["y0"], alpha0, c0, fit["w0"])

    fig, ax = plt.subplots(2, 2, figsize=(10.5, 6.5), sharex=True,
                           gridspec_kw=dict(hspace=0.08, wspace=0.28))
    for a in ax.flat:
        a.axvspan(fit["fmin"], fit["fmax"], color="0.9", zorder=0)
        for wl in fit["w_sls"]:
            a.axvline(wl / (2 * np.pi), ls=":", lw=0.8, color="0.5", zorder=1)
        a.set_xscale("log")
        a.grid(alpha=0.3, which="both")

    ax[0, 0].loglog(f, a_t, "k", lw=1.2, label="target (7)")
    ax[0, 0].loglog(f, a_m, "crimson", lw=1.5, ls="--", label="Prony model, via (6)")
    ax[0, 0].set_ylabel(r"$\alpha$ [1/length]")
    ax[0, 0].legend(fontsize=9, title=f"y0 = {fit['y0']:g}, eps0 = {chk['eps0']:.3g}",
                    title_fontsize=9)
    ax[1, 0].plot(f, 100 * (a_m / a_t - 1.0), "crimson", lw=1.5)
    ax[1, 0].set_ylabel(r"$\alpha$ rel. error [%]")
    ax[1, 0].set_xlabel("frequency [Hz]")

    ax[0, 1].plot(f, c_t, "k", lw=1.2, label="target (8)")
    ax[0, 1].plot(f, c_m, "crimson", lw=1.5, ls="--", label="Prony model, via (6)")
    ax[0, 1].set_ylabel(r"$c_p$ [length/time]")
    ax[0, 1].legend(fontsize=9)
    ax[1, 1].plot(f, 100 * (c_m / c_t - 1.0), "crimson", lw=1.5)
    ax[1, 1].set_ylabel(r"$c_p$ rel. error [%]")
    ax[1, 1].set_xlabel("frequency [Hz]")

    band = (f >= fit["fmin"]) & (f <= fit["fmax"])
    for a, e in ((ax[1, 0], a_m / a_t - 1.0), (ax[1, 1], c_m / c_t - 1.0)):
        m = max(np.max(np.abs(e[band])) * 100 * 2.0, 1e-4)
        a.set_ylim(-m, m)

    fig.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\nfigure written to {fname}")
    if show:
        plt.show()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fmin", type=float, required=True, help="band lower edge [Hz]")
    p.add_argument("--fmax", type=float, required=True, help="band upper edge [Hz]")
    p.add_argument("--fref", type=float, required=True,
                   help="reference frequency f0 [Hz] of alpha0 and c0 (= freq_ref)")
    p.add_argument("--y0", type=float, required=True, help="power-law exponent, (0, 2]")
    p.add_argument("--N", type=int, default=8, help="number of poles, >= 2")
    p.add_argument("--pad-decades", type=float, default=0.0,
                   help="least-squares samples cover [fmin/eta, eta fmax], "
                        "eta = 10^pad_decades >= 1, eq. (12)")
    p.add_argument("--pole-pad-decades", type=float, default=1.0,
                   help="poles cover [fmin/eta_p, eta_p fmax], eta_p = "
                        "10^pole_pad_decades > 1, eq. (13)")
    p.add_argument("--nf", type=int, default=200, help="least-squares samples")
    p.add_argument("--keep-zero", action="store_true",
                   help="keep mechanisms whose fitted strength is exactly zero")
    p.add_argument("--alpha0", type=float, default=None,
                   help="alpha(f0) [1/length], for the check and the plot")
    p.add_argument("--c0", type=float, default=None,
                   help="c_p(f0) [length/time], for the check and the plot")
    p.add_argument("--print-factors", action="store_true",
                   help="print scale_kappa and Dfactor_k for --alpha0/--c0")
    p.add_argument("--json", default=None, help="write the fit and check to this file")
    p.add_argument("--out", default="powerlaw_fit.png", help="figure, with --alpha0/--c0")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()

    fit = fit_normalized(a.fmin, a.fmax, a.fref, a.y0, a.N, a.pad_decades,
                         a.pole_pad_decades, a.nf)
    keep = np.ones(fit["a0"].size, bool) if a.keep_zero else fit["a0"] > 0.0
    if not np.any(keep):
        raise SystemExit("every fitted strength is zero; change --N or the padding")

    print(f"band            : {a.fmin:g} - {a.fmax:g} Hz, f0 = {a.fref:g} Hz, "
          f"y0 = {a.y0:g}")
    print(f"poles           : {a.N} over +-{a.pole_pad_decades:g} decades, "
          f"samples: {a.nf} over +-{a.pad_decades:g} decades")
    print(f"NNLS residual   : {fit['rel_residual']:.3e} of the target norm (18)")
    print(f"sum a_l^0       : {fit['a0'].sum():.6g}  (sum a_l = eps0 sum a_l^0 < 1 "
          f"needs eps0 < {1.0 / fit['a0'].sum():.4g})")
    print(f"\n{'l':>3} {'f_l [Hz]':>14} {'w_l [rad/s]':>16} {'a_l^0':>14}")
    for l, (wl, al) in enumerate(zip(fit["w_sls"], fit["a0"])):
        tag = "" if keep[l] else "   (zero, omitted)"
        print(f"{l:>3} {wl / (2 * np.pi):14.6e} {wl:16.6e} {al:14.6e}{tag}")

    out = dict(fmin=a.fmin, fmax=a.fmax, fref=a.fref, y0=a.y0, N=a.N,
               pad_decades=a.pad_decades, pole_pad_decades=a.pole_pad_decades,
               nf=a.nf, w_sls=fit["w_sls"][keep].tolist(),
               tau_sls=fit["a0"][keep].tolist(), rel_residual=fit["rel_residual"])

    if (a.alpha0 is None) != (a.c0 is None):
        p.error("--alpha0 and --c0 go together")
    if a.alpha0 is not None:
        fit_k = dict(fit, w_sls=fit["w_sls"][keep], a0=fit["a0"][keep])
        chk = check(fit_k, a.alpha0, a.c0)
        r = chk["restore"]
        print(f"\nrestored for alpha0 = {a.alpha0:g}, c0 = {a.c0:g}: "
              f"eps0 = alpha0 c0 / w0 = {chk['eps0']:.6g}")
        print(f"  sum a_l = {r['sum_a']:.6g},  kappa0/kappa_R = {r['relaxed']:.10g},"
              f"  scale_kappa = kappa0/kappa_U = {r['scale']:.10g}")
        print(f"  weak-loss parameter alpha c0/w at the band edges: {chk['loss_edge']:.3e}")
        print(f"errors over [{a.fmin:g}, {a.fmax:g}] Hz ({chk['omega'].size} log samples):")
        print(f"  alpha  : max {100 * chk['err_alpha_max']:.4f} %, "
              f"rms {100 * chk['err_alpha_rms']:.4f} %")
        print(f"  c_p    : max {100 * chk['err_cp_max']:.3e} %  "
              f"({100 * chk['err_disp_max']:.3f} % of the dispersion range)")
        print(f"  kappa^-1 / kappa_PL^-1 - 1 : max {chk['err_kinv_max']:.3e}")
        print(f"  normalized ratio misfit (14): max {chk['err_ratio_max']:.3e}")
        print(f"  Im mismatch at w_c after (21): {chk['err_im_wc']:.3e} of |kappa_PL^-1|")
        if a.print_factors:
            print(f"\nscale_kappa = {r['scale']:.17g}")
            print("Dfactor_k   = [" + ", ".join(f"{x:.17g}" for x in r["dfactor"]) + "]")
        out.update(alpha0=a.alpha0, c0=a.c0, eps0=chk["eps0"], scale=r["scale"],
                   dfactor=r["dfactor"].tolist(),
                   err_alpha_max=chk["err_alpha_max"], err_cp_max=chk["err_cp_max"],
                   err_disp_max=chk["err_disp_max"], err_kinv_max=chk["err_kinv_max"],
                   err_ratio_max=chk["err_ratio_max"], err_im_wc=chk["err_im_wc"])
        if not a.no_plot:
            plot(fit_k, chk, a.alpha0, a.c0, a.out, a.show)

    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"\nfit written to {a.json}")

    print("\n" + yaml_block(fit, keep))


if __name__ == "__main__":
    main()
