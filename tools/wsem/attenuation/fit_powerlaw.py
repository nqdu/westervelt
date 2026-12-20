#!/usr/bin/env python3
"""
Prony (SLS) coefficients for a power-law fluid, Westervelt.pdf sections 2-3.

Fit the normalized strengths a_l^0(y0) by nonnegative least squares (18).
The fit is shared by materials with the same frequencies and exponent.
For each material, match the complex compliance at wc = sqrt(wmin*wmax)
using (19)-(25). The physical strengths satisfy a_l = gamma eps0 a_l^0,
where eps0 = alpha0 c0 / w0. The time-domain factors follow directly from
the matched products kappa_R^-1 a_l, even at zero attenuation.

Paste the YAML block under materials in DATA/config.yaml. Keep w_sls in
rad/s and tau_sls equal to the normalized strengths: xgen_database applies
(22)-(25) at each grid point (set_powerlaw_model() in
src/database/attenuation_model.cpp), as restore() does here. Gamma is a
diagnostic, not a YAML parameter.
Use --alpha0 and --c0 for spectral checks, --print-factors to compare
with the database, and --no-plot to run without Matplotlib.

Example
-------
    python fit_powerlaw.py --fmin 2 --fmax 40 --fref 10 --y0 1.5 --N 6 \\
        --alpha0 8e-4 --c0 1500 --print-factors
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.optimize import nnls


def _expm1_over_x(x):
    x = np.asarray(x, dtype=float)
    return np.divide(np.expm1(x), x, out=np.ones_like(x), where=x != 0.0)


def _sinc_half_pi(d):
    return np.sinc(0.5 * d)


def dispersion(y0, log_ratio):
    """D = tan(pi y0/2) expm1((y0-1)L), including the logarithmic limit (8)."""
    d = y0 - 1.0
    L = np.asarray(log_ratio, dtype=float)
    if y0 == 2.0:
        return np.zeros_like(L)
    return (-(2.0 / np.pi) * L * np.cos(0.5 * np.pi * d)
            * _expm1_over_x(d * L) / _sinc_half_pi(d))


def _dispersion_dy(y0, L):
    """Derivative of D for the fixed center frequency, (79)-(81)."""
    d = y0 - 1.0
    if abs(d) * max(1.0, abs(L)) < 1e-4:
        return -L**2 / np.pi + 2*d * (np.pi*L/6 - L**3/(3*np.pi))
    t = 0.5 * np.pi * d
    return (0.5*np.pi * np.expm1(d*L) / np.sin(t)**2
            - np.cos(t) / np.sin(t) * np.exp(d*L) * L)


def target_alpha_cp(omega, y0, alpha0, c0, w0):
    """Power-law attenuation and phase speed at positive frequencies (7)-(8)."""
    ratio = np.asarray(omega, dtype=float) / w0
    eps0 = alpha0 * c0 / w0
    alpha = alpha0 * ratio**y0
    cp = c0 / (1.0 + eps0 * dispersion(y0, np.log(ratio)))
    return alpha, cp


def kappa_pl_inv(omega, y0, alpha0, c0, w0, rho=1.0):
    """The untruncated power-law inverse modulus (9)."""
    alpha, cp = target_alpha_cp(omega, y0, alpha0, c0, w0)
    return (1.0 / cp - 1j * alpha / omega)**2 / rho


# Normalized fit (12)-(18)
def poles(fmin, fmax, n, pole_pad_decades):
    """w_l of (13), rad/s, ascending."""
    if n < 2:
        raise ValueError("--N must be >= 2")
    if not np.isfinite(pole_pad_decades) or pole_pad_decades <= 0.0:
        raise ValueError("--pole-pad-decades must be positive")
    eta = 10.0**pole_pad_decades
    wmin, wmax = 2.0 * np.pi * fmin, 2.0 * np.pi * fmax
    l = np.arange(n)
    return (wmin / eta) * (eta * eta * wmax / wmin)**(l / (n - 1.0))


def samples(fmin, fmax, pad_decades, nf):
    """w_j of (12), rad/s."""
    if not np.isfinite(pad_decades) or pad_decades < 0.0:
        raise ValueError("--pad-decades must be nonnegative")
    if nf < 2:
        raise ValueError("--nf must be >= 2")
    eta = 10.0**pad_decades
    wmin, wmax = 2.0 * np.pi * fmin, 2.0 * np.pi * fmax
    return np.logspace(np.log10(wmin / eta), np.log10(eta * wmax), nf)


def prony_ratio_term(omega, wl, wc):
    """First line of (18), shape (nw, N)."""
    iw = 1j * np.asarray(omega)[:, None]
    iwc = 1j * wc
    return iw / (wl[None, :] + iw) - iwc / (wl[None, :] + iwc)


def powerlaw_ratio_term(omega, y0, w0, wc):
    """Second line of (18), reducing to -(4/pi) ln(w_j/w_c) at y0 = 1."""
    d = y0 - 1.0
    Lj = np.log(np.asarray(omega) / wc)
    rc = np.exp(d * np.log(wc / w0))
    return 2.0 * rc * dispersion(y0, Lj) - 2.0j * rc * np.expm1(d * Lj)


def fit_normalized(fmin, fmax, fref, y0, n, pad_decades, pole_pad_decades, nf):
    """a_l^0(y0) >= 0 of (18) by nonnegative least squares."""
    if not (0.0 < y0 <= 2.0):
        raise ValueError("--y0 must be in (0, 2]")
    if not (0.0 < fmin < fmax < np.inf and 0.0 < fref < np.inf):
        raise ValueError("need 0 < fmin < fmax and fref > 0")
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


def _center_terms(fit):
    """Real and imaginary parts of i wc/(wl + i wc), and B from (21)."""
    wl, a0 = np.asarray(fit["w_sls"]), np.asarray(fit["a0"])
    wc = fit["wc"]
    if wl.ndim != 1 or wl.shape != a0.shape:
        raise ValueError("expected one normalized strength per pole")
    if not np.all(np.isfinite(wl) & (wl > 0)):
        raise ValueError("poles must be finite and positive")
    if not np.all(np.isfinite(a0) & (a0 >= 0)):
        raise ValueError("normalized strengths must be finite and nonnegative")
    h = 1j * wc / (wl + 1j * wc)
    return h.real, h.imag, float(a0 @ h.imag)


def restore(fit, eps0):
    """Calibrate one grid point using (22)-(25). All compliances are scaled by kappa0.

    scale = kappa0/kappa_U, relaxed = kappa0/kappa_R, dfactor_l = relaxed a_l w_l.
    The returned gamma is undefined (None) for a lossless point.
    """
    if not (0 <= eps0 < np.inf):
        raise ValueError("eps0 must be finite and nonnegative")
    a0, wl = np.asarray(fit["a0"]), np.asarray(fit["w_sls"])
    real_h, _, B = _center_terms(fit)
    if eps0 == 0.0:
        return dict(scale=1.0, dfactor=np.zeros_like(wl, dtype=float), relaxed=1.0,
                    sum_a=0.0, a=np.zeros_like(a0, dtype=float), gamma=None)
    if not (0 < B < np.inf):
        raise ValueError("positive loss requires B > 0, revise the pole distribution")

    L = np.log(fit["wc"] / fit["w0"])
    slow_c = 1.0 + eps0 * dispersion(fit["y0"], L)  # c0/c_p(wc)
    loss_ratio = np.exp((fit["y0"] - 1) * L)
    att_c = eps0 * loss_ratio                       # alpha(wc) c0/wc
    if not (0 < slow_c < np.inf):
        raise ValueError("target phase slowness must be positive at wc")

    # First match the imaginary part, then use the real part to find kappa0/kappa_R.
    weighted = 2.0 * slow_c * att_c * (a0 / B)        # (22) kappa0 a_l/kappa_R
    relaxed = slow_c**2 - att_c**2 + weighted @ real_h  # (23)
    if not (0 < relaxed < np.inf):
        raise ValueError("calibrated kappa_R must be finite and positive")
    a = weighted / relaxed
    sum_a = float(a.sum())
    scale = relaxed - weighted.sum()                   # (25)
    if not (sum_a < 1.0 and scale > 0.0):
        raise ValueError(f"nonpassive calibration (sum a_l = {sum_a:.8g}), "
                         "revise the poles or fitting band")
    gamma = 2.0 * slow_c * loss_ratio / (B * relaxed)  # (24), cancel eps0
    return dict(scale=float(scale), dfactor=weighted * wl, relaxed=float(relaxed),
                sum_a=sum_a, a=a, gamma=float(gamma))


def largest_eps0(fit):
    """Supremum of the eps0 for which restore() gives a passive model, scale > 0.

    With D, r the dispersion and loss factors at wc per unit eps0, B of (21) and
    V = sum a_l^0 wl^2/(wl^2 + wc^2), (22)-(25) give
        scale = (1 + eps0 D)^2 - (eps0 r)^2 - 2 (1 + eps0 D) eps0 r V/B,
    a quadratic in eps0 equal to 1 at eps0 = 0. Its smallest positive root also
    comes before the slowness 1 + eps0 D vanishes.
    """
    real_h, _, B = _center_terms(fit)
    if B <= 0.0:
        return 0.0
    L = np.log(fit["wc"] / fit["w0"])
    D = dispersion(fit["y0"], L)
    r = np.exp((fit["y0"] - 1) * L)
    V = np.asarray(fit["a0"]) @ (1.0 - real_h)
    roots = np.roots([D**2 - r**2 - 2*D*r*V/B, 2*(D - r*V/B), 1.0])
    roots = roots[np.isreal(roots)].real
    roots = roots[roots > 0.0]
    return float(roots.min()) if roots.size else np.inf


def material_derivatives(fit, alpha0, c0, rho, da0_dy):
    """Physical coefficient derivatives for the continuous adjoint (72)-(76).

    Use fit["a0"] = table(y0) and da0_dy = table.derivative()(y0) from the
    same interpolant with fixed poles, retaining zero entries. Each returned
    row contains d(1/kappa_R), d(a_l/kappa_R), d(1/kappa_U), in physical
    units. Multiply the second entry by w_sls for the memory load derivative.
    At zero attenuation use the absolute alpha0 row, not log_alpha0.
    """
    if not (0 < rho < np.inf and 0 < c0 < np.inf):
        raise ValueError("density and reference speed must be positive")
    w0, wc, y0 = fit["w0"], fit["wc"], fit["y0"]
    restore(fit, alpha0 * c0 / w0)  # check passivity at this material point
    real_h, imag_h, B = _center_terms(fit)
    if B <= 0.0:
        raise ValueError("attenuation sensitivity requires B > 0 even at zero loss")
    a0, da0_dy = np.asarray(fit["a0"]), np.asarray(da0_dy)
    if da0_dy.shape != a0.shape or not np.all(np.isfinite(da0_dy)):
        raise ValueError("supply one finite strength derivative per pole")
    ratio = a0 / B
    dratio = (da0_dy - ratio * (da0_dy @ imag_h)) / B
    L = np.log(wc / w0)
    ds = dispersion(y0, L) / w0
    loss = (wc / w0)**y0 / wc
    z = 1.0 / c0 + alpha0 * (ds - 1j * loss)
    target = z**2 / rho
    # d(c_p^-1 - i alpha/w) at fixed reference frequency, c0 = sqrt(kappa0/rho).
    dz = dict(log_kappa0=-0.5/c0, log_rho=0.5/c0, alpha0=ds - 1j*loss,
              log_alpha0=alpha0 * (ds - 1j*loss),
              y0=alpha0 * (_dispersion_dy(y0, L)/w0 - 1j*loss*L))
    rows = {}
    for name, value in dz.items():
        dt = 2.0 * z * value / rho
        if name == "log_rho":
            dt -= target
        dw = -dt.imag * ratio
        if name == "y0":
            dw -= target.imag * dratio
        dr = dt.real + dw @ real_h
        rows[name] = dict(relaxed_inv=dr, weighted_strengths=dw,
                          unrelaxed_inv=dr - dw.sum())
    return rows


def model_kernels(fit, alpha0, c0, rho, beta, da0_dy, I0, Il, Ibeta, Irho):
    """Pointwise continuous kernels (72) from the correlations (66)-(69).

    Il contains one integral of wl * M_l^dagger * p per pole, using the
    unweighted adjoint states. At zero loss or nonlinearity use the absolute
    alpha0 or beta kernel. The logarithmic rows then vanish.
    """
    derivatives = material_derivatives(fit, alpha0, c0, rho, da0_dy)
    Il = np.asarray(Il, dtype=float)
    if Il.shape != np.shape(fit["a0"]):
        raise ValueError("supply one unweighted memory correlation per pole")
    kernels = {
        key: -I0 * row["relaxed_inv"] + (I0 - Il) @ row["weighted_strengths"]
        for key, row in derivatives.items()
    }
    kappa0 = rho * c0**2
    kernels["beta"] = Ibeta / kappa0**2
    kernels["log_beta"] = beta * kernels["beta"]
    kernels["log_kappa0"] -= 2 * kernels["log_beta"]
    kernels["log_rho"] += Irho / rho
    return kernels


def _compliance(omega, scale, dfactor, wl):
    """kappa0/kappa_P(omega), for a scalar or vector of frequencies."""
    w = np.asarray(omega, dtype=float)
    return scale + np.sum(dfactor / (wl + 1j * w[..., None]), axis=-1)


def model_alpha_cp(omega, scale, dfactor, wl, c0):
    """Reconstruct attenuation and phase speed via the principal root in (6)."""
    s = np.sqrt(_compliance(omega, scale, dfactor, wl))
    return -s.imag * np.asarray(omega) / c0, c0 / s.real


def check(fit, alpha0, c0, nf_check=2001):
    """Spectral errors over the original band and center matching residuals."""
    if not (0 <= alpha0 < np.inf and 0 < c0 < np.inf):
        raise ValueError("need finite alpha0 >= 0 and c0 > 0")
    if nf_check < 2:
        raise ValueError("need at least two check frequencies")
    w0, wc, y0 = fit["w0"], fit["wc"], fit["y0"]
    eps0 = alpha0 * c0 / w0
    r = restore(fit, eps0)
    w = 2.0 * np.pi * np.logspace(np.log10(fit["fmin"]), np.log10(fit["fmax"]), nf_check)
    args = r["scale"], r["dfactor"], fit["w_sls"]
    a_m, c_m = model_alpha_cp(w, *args, c0)
    a_t, c_t = target_alpha_cp(w, y0, alpha0, c0, w0)
    if not np.all(np.isfinite(c_t) & (c_t > 0)):
        raise ValueError("target phase speed must be positive over the simulation band")

    kp = _compliance(w, *args)
    kpl = kappa_pl_inv(w, y0, alpha0, c0, w0) * c0**2
    kp_c = _compliance(wc, *args)
    kpl_c = kappa_pl_inv(wc, y0, alpha0, c0, w0) * c0**2
    disp_range = np.ptp(c_t)
    # Relative errors have no denominator for zero loss or constant target speed.
    err_a = a_m / a_t - 1.0 if alpha0 > 0 else None
    return dict(
        eps0=eps0, restore=r, omega=w, alpha_model=a_m, cp_model=c_m,
        alpha_target=a_t, cp_target=c_t,
        err_alpha_max=float(np.max(np.abs(err_a))) if err_a is not None else None,
        err_alpha_rms=float(np.sqrt(np.mean(err_a**2))) if err_a is not None else None,
        err_cp_max=float(np.max(np.abs(c_m / c_t - 1.0))),
        err_disp_max=float(np.max(np.abs(c_m - c_t)) / disp_range) if disp_range else None,
        err_kinv_max=float(np.max(np.abs(kp / kpl - 1.0))),
        err_ratio_max=float(np.max(np.abs(kp / kp_c - kpl / kpl_c))),
        err_im_wc=float(abs((kp_c - kpl_c).imag) / abs(kpl_c)),
        err_wc=float(abs(kp_c - kpl_c) / abs(kpl_c)),
        loss_edge=float(eps0 * max((fit["fmin"] / fit["fref"])**(y0 - 1.0),
                                   (fit["fmax"] / fit["fref"])**(y0 - 1.0))),
    )


def yaml_block(fit, keep):
    def fmt(v):
        return "[" + ", ".join(f"{x:.10g}" for x in v) + "]"

    wl, a0 = fit["w_sls"][keep], fit["a0"][keep]
    fr = f"[{fit['fmin']:.10g}, {fit['fmax']:.10g}]"
    lines = [
        "# ---- paste under materials in DATA/config.yaml ----",
        "# w_sls = poles in rad/s, tau_sls = normalized strengths a_l^0 of (18).",
        "# xgen_database calibrates them at each grid point, Westervelt.pdf (22)-(25).",
        "# It refuses to run if fit_inputs differs from freq_ref, freq_range and y0.",
        "# Fitted with: " + " ".join([
            f"--fmin {fit['fmin']:.10g}", f"--fmax {fit['fmax']:.10g}",
            f"--fref {fit['fref']:.10g}", f"--y0 {fit['y0']:.10g}",
            f"--N {fit['w_sls'].size}", f"--pad-decades {fit['pad_decades']:g}",
            f"--pole-pad-decades {fit['pole_pad_decades']:g}", f"--nf {fit['nf']}"]),
        "  attenuation:",
        f"    freq_ref: {fit['fref']:.10g}       # shared with the solid, if any",
        "    user_att: true",
        "    # user_att also reads a solid: block, required even without a solid",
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

    if alpha0 > 0:
        ax[0, 0].set_yscale("log")
    ax[0, 0].plot(f, a_t, "k", lw=1.2, label="target (7)")
    ax[0, 0].plot(f, a_m, "crimson", lw=1.5, ls="--", label="Prony model (6)")
    ax[0, 0].set_ylabel(r"$\alpha$ [1/length]")
    ax[0, 0].legend(fontsize=9, title=f"y0 = {fit['y0']:g}, eps0 = {chk['eps0']:.3g}",
                    title_fontsize=9)
    ax[0, 1].plot(f, c_t, "k", lw=1.2, label="target (8)")
    ax[0, 1].plot(f, c_m, "crimson", lw=1.5, ls="--", label="Prony model (6)")
    ax[0, 1].set_ylabel(r"$c_p$ [length/time]")
    ax[0, 1].legend(fontsize=9)

    alpha_err = 100 * (a_m / a_t - 1.0) if alpha0 > 0 else a_m - a_t
    ax[1, 0].set_ylabel(r"$\alpha$ rel. error [%]" if alpha0 > 0 else r"$\alpha$ error [1/length]")
    ax[1, 1].set_ylabel(r"$c_p$ rel. error [%]")
    for a, error in zip(ax[1], (alpha_err, 100 * (c_m / c_t - 1.0))):
        a.plot(f, error, "crimson", lw=1.5)
        a.set_xlabel("frequency [Hz]")
        band = (f >= fit["fmin"]) & (f <= fit["fmax"])
        m = max(np.max(np.abs(error[band])) * 2.0, 1e-4)
        a.set_ylim(-m, m)

    fig.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\nfigure written to {fname}")
    if show:
        plt.show()
    plt.close(fig)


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
                   help="log10 of the sample extension factor, >= 0, eq. (12)")
    p.add_argument("--pole-pad-decades", type=float, default=1.0,
                   help="log10 of the pole extension factor, > 0, eq. (13)")
    p.add_argument("--nf", type=int, default=200, help="least-squares samples")
    p.add_argument("--keep-zero", action="store_true",
                   help="retain zero entries, e.g. for a fixed-pole exponent table")
    p.add_argument("--alpha0", type=float, help="alpha(f0) [1/length], for check and plot")
    p.add_argument("--c0", type=float, help="c_p(f0) [length/time], for check and plot")
    p.add_argument("--print-factors", action="store_true",
                   help="print scale_kappa and Dfactor_k for --alpha0/--c0")
    p.add_argument("--json", help="write the fit and check to this file")
    p.add_argument("--out", default="powerlaw_fit.png", help="figure, with --alpha0/--c0")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    if (a.alpha0 is None) != (a.c0 is None) or (a.print_factors and a.c0 is None):
        p.error("supply both --alpha0 and --c0 for the material check")

    try:
        fit = fit_normalized(a.fmin, a.fmax, a.fref, a.y0, a.N, a.pad_decades,
                             a.pole_pad_decades, a.nf)
        if not np.any(fit["a0"] > 0):
            p.error("every fitted strength is zero, change --N or the padding")
        keep = np.ones(a.N, bool) if a.keep_zero else fit["a0"] > 0.0
        fit_k = dict(fit, w_sls=fit["w_sls"][keep], a0=fit["a0"][keep])
        chk = check(fit_k, a.alpha0, a.c0) if a.alpha0 is not None else None
    except (ValueError, OverflowError, RuntimeError) as exc:
        p.error(str(exc))

    print(f"band            : {a.fmin:g} - {a.fmax:g} Hz, f0 = {a.fref:g} Hz, "
          f"y0 = {a.y0:g}")
    print(f"poles           : {a.N} over +-{a.pole_pad_decades:g} decades, "
          f"samples: {a.nf} over +-{a.pad_decades:g} decades")
    print(f"NNLS residual   : {fit['rel_residual']:.3e} of the target norm (18)")
    print(f"sum a_l^0       : {fit['a0'].sum():.6g}")
    print(f"largest eps0    : {largest_eps0(fit_k):.4g}  (eps0 = alpha0 c0 / w0, "
          "passivity limit of (25))")
    print(f"\n{'l':>3} {'f_l [Hz]':>14} {'w_l [rad/s]':>16} {'a_l^0':>14}")
    for l, (wl, al) in enumerate(zip(fit["w_sls"], fit["a0"])):
        tag = "" if keep[l] else "   (zero, omitted)"
        print(f"{l:>3} {wl / (2 * np.pi):14.6e} {wl:16.6e} {al:14.6e}{tag}")

    out = dict(fmin=a.fmin, fmax=a.fmax, fref=a.fref, y0=a.y0, N=a.N,
               pad_decades=a.pad_decades, pole_pad_decades=a.pole_pad_decades,
               nf=a.nf, w_sls=fit_k["w_sls"].tolist(), tau_sls=fit_k["a0"].tolist(),
               rel_residual=fit["rel_residual"])
    if chk is not None:
        r = chk["restore"]
        print(f"\nrestored for alpha0 = {a.alpha0:g}, c0 = {a.c0:g}: "
              f"eps0 = alpha0 c0 / w0 = {chk['eps0']:.6g}")
        gamma = "undefined (zero loss)" if r["gamma"] is None else f"{r['gamma']:.10g}"
        print(f"  gamma = {gamma},  sum a_l = {r['sum_a']:.10g}")
        print(f"  kappa0/kappa_R = {r['relaxed']:.10g},"
              f"  scale_kappa = kappa0/kappa_U = {r['scale']:.10g}")
        print(f"  weak-loss parameter alpha c0/w at the band edges: {chk['loss_edge']:.3e}")
        print(f"errors over [{a.fmin:g}, {a.fmax:g}] Hz ({chk['omega'].size} log samples):")
        if a.alpha0 > 0:
            print(f"  alpha  : max {100 * chk['err_alpha_max']:.4f} %, "
                  f"rms {100 * chk['err_alpha_rms']:.4f} %")
        else:
            print("  alpha  : zero loss, relative error undefined")
        disp = chk["err_disp_max"]
        suffix = "" if disp is None else f"  ({100 * disp:.3f} % of the dispersion range)"
        print(f"  c_p    : max {100 * chk['err_cp_max']:.3e} %{suffix}")
        print(f"  kappa^-1 / kappa_PL^-1 - 1 : max {chk['err_kinv_max']:.3e}")
        print(f"  normalized ratio misfit (14): max {chk['err_ratio_max']:.3e}")
        print(f"  relative complex compliance mismatch at w_c (20): {chk['err_wc']:.3e}")
        if a.print_factors:
            print(f"\nscale_kappa = {r['scale']:.17g}")
            print("Dfactor_k   = [" + ", ".join(f"{x:.17g}" for x in r["dfactor"]) + "]")
        out.update(alpha0=a.alpha0, c0=a.c0, eps0=chk["eps0"], gamma=r["gamma"],
                   relaxed=r["relaxed"], scale=r["scale"], dfactor=r["dfactor"].tolist(),
                   sum_a=r["sum_a"], a=r["a"].tolist())
        out.update({key: value for key, value in chk.items() if key.startswith("err_")})
        if not a.no_plot:
            plot(fit_k, chk, a.alpha0, a.c0, a.out, a.show)

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, allow_nan=False)
        print(f"\nfit written to {a.json}")

    print("\n" + yaml_block(fit, keep))


if __name__ == "__main__":
    main()
