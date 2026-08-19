#!/usr/bin/env python3
"""
Derivative of the CORRECTED SLS coefficients with respect to Q.

Setup
-----
The linearized ('tau-method') coefficients are stored once for Q = 1,

    u_p := tau_p(Q = 1)        ->        tau_p(Q) = u_p / Q = u_p * q ,

with q := 1/Q.  The correction factors delta_p are then applied per grid
point, tau'_p = delta_p * tau_p, so tau'_p depends on Q both through tau_p
and through delta_p(tau).  This script gives d tau'_p / dQ analytically for
the two recursive schemes and checks it against finite differences.

Everything is derived in q = 1/Q, where d tau_p / dq = u_p exactly, and
converted at the end with

    d/dQ = -q^2 * d/dq = -(1/Q^2) * d/dq .

Recursion scheme (eq. 24 with the factor 1/2)
---------------------------------------------
    delta_0     = 1 + tau_0/2
    delta_{n+1} = delta_n + (delta_n - 1/2) tau_n + tau_{n+1}/2

    ddelta_0     = u_0 / 2
    ddelta_{n+1} = ddelta_n * (1 + tau_n) + (delta_n - 1/2) u_n + u_{n+1}/2

(the term ddelta_n * tau_n comes from differentiating the product
(delta_n - 1/2) * tau_n, which is what makes the derivative recursion couple
to the value recursion).

Exact scheme (self-term not linearized)
---------------------------------------
    delta_0     = 1 / (1 - tau_0/2)
    delta_{n+1} = delta_n (1 + tau_n/2) / (1 - tau_{n+1}/2)

Differentiating the logarithm turns the products into sums:

    ddelta_0 / delta_0     = (u_0/2) / (1 - tau_0/2)
    ddelta_{n+1}/delta_{n+1} = ddelta_n/delta_n
                             + (u_n/2)     / (1 + tau_n/2)
                             + (u_{n+1}/2) / (1 - tau_{n+1}/2)

Both schemes then give

    d tau'_p / dq = ddelta_p * tau_p + delta_p * u_p .

Note that neither depends on omega_p at all -- the relaxation frequencies
enter only through the (Q-independent) values of u_p.  omega_p is needed only
for the linear-system correction, included here as a bonus via implicit
differentiation.

Usage
-----
    python dtau_dq.py                      # run the validation suite
    python dtau_dq.py --Q 20 --N 5 --seed 1
"""

from __future__ import annotations

import argparse
import numpy as np


# ----------------------------------------------------------------------------
# values
# ----------------------------------------------------------------------------
def corrected_tau(u, Q, scheme="recursion"):
    """Corrected coefficients tau'_p and factors delta_p for a given Q.

    u : (N,) linearized coefficients stored at Q = 1, ordered by increasing
        relaxation frequency
    """
    u = np.asarray(u)
    tau = u / Q
    delta = np.empty_like(tau)

    if scheme == "recursion":
        delta[0] = 1.0 + 0.5 * tau[0]
        for n in range(tau.size - 1):
            delta[n + 1] = delta[n] + (delta[n] - 0.5) * tau[n] + 0.5 * tau[n + 1]
    elif scheme == "exact":
        delta[0] = 1.0 / (1.0 - 0.5 * tau[0])
        for n in range(tau.size - 1):
            delta[n + 1] = delta[n] * (1.0 + 0.5 * tau[n]) / (1.0 - 0.5 * tau[n + 1])
    else:
        raise ValueError(f"unknown scheme '{scheme}'")

    return delta * tau, delta


# ----------------------------------------------------------------------------
# analytic derivatives
# ----------------------------------------------------------------------------
def dcorrected_tau(u, Q, scheme="recursion", wrt="Q"):
    """Analytic d tau'_p / dQ  (or / d(1/Q) for wrt='qinv').

    Returns
    -------
    dtau : (N,) derivative of the corrected coefficients
    ddelta : (N,) derivative of the correction factors (same variable)
    """
    u = np.asarray(u)
    tau = u / Q                       # q = 1/Q, dtau/dq = u
    delta = np.empty_like(tau)
    dd = np.empty_like(tau)           # d delta / dq

    if scheme == "recursion":
        delta[0] = 1.0 + 0.5 * tau[0]
        dd[0] = 0.5 * u[0]
        for n in range(tau.size - 1):
            delta[n + 1] = delta[n] + (delta[n] - 0.5) * tau[n] + 0.5 * tau[n + 1]
            dd[n + 1] = (dd[n] * (1.0 + tau[n])
                         + (delta[n] - 0.5) * u[n]
                         + 0.5 * u[n + 1])
    elif scheme == "exact":
        delta[0] = 1.0 / (1.0 - 0.5 * tau[0])
        ln = (0.5 * u[0]) / (1.0 - 0.5 * tau[0])      # d ln(delta_0) / dq
        dd[0] = ln * delta[0]
        for n in range(tau.size - 1):
            delta[n + 1] = delta[n] * (1.0 + 0.5 * tau[n]) / (1.0 - 0.5 * tau[n + 1])
            ln = (ln
                  + (0.5 * u[n]) / (1.0 + 0.5 * tau[n])
                  + (0.5 * u[n + 1]) / (1.0 - 0.5 * tau[n + 1]))
            dd[n + 1] = ln * delta[n + 1]
    else:
        raise ValueError(f"unknown scheme '{scheme}'")

    dtau = dd * tau + delta * u       # d tau' / dq

    if wrt == "qinv":
        return dtau, dd
    if wrt == "Q":
        jac = -1.0 / (Q * Q)          # dq/dQ
        return jac * dtau, jac * dd
    raise ValueError(f"unknown wrt '{wrt}'")


# ----------------------------------------------------------------------------
# bonus: the linear-system correction, by implicit differentiation
# ----------------------------------------------------------------------------
def _kernels(omega_p, omega):
    x = np.asarray(omega)[:, None] / np.asarray(omega_p)[None, :]
    x2 = x * x
    return x / (1.0 + x2), x2 / (1.0 + x2)


def corrected_tau_linsys(u, Q, omega_p):
    """Corrected coefficients from A g = b collocated at omega_k = omega_p."""
    tau = np.asarray(u) / Q
    F1, F2 = _kernels(omega_p, omega_p)
    R = F1 @ tau
    A = F1 - R[:, None] * F2
    return np.linalg.solve(A, R)


def dcorrected_tau_linsys(u, Q, omega_p, wrt="Q"):
    """d g / dQ for the linear-system correction.

    A(q) g(q) = b(q) with b = R = F1 @ tau, tau = u q, so dR/dq = F1 @ u and
    dA/dq = -(dR/dq)[:, None] * F2.  Differentiating,

        A g' = b' - A' g   ->   one extra solve with the same matrix.
    """
    u = np.asarray(u, dtype=float)
    tau = u / Q
    F1, F2 = _kernels(omega_p, omega_p)
    R, dR = F1 @ tau, F1 @ u
    A = F1 - R[:, None] * F2
    dA = -dR[:, None] * F2
    g = np.linalg.solve(A, R)
    dg = np.linalg.solve(A, dR - dA @ g)          # d g / dq
    if wrt == "qinv":
        return dg
    if wrt == "Q":
        return -dg / (Q * Q)
    raise ValueError(f"unknown wrt '{wrt}'")


# ----------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------
def fd_check(u, Q, scheme="recursion", omega_p=None, h_rel=1e-6, verbose=True):
    """Compare the analytic derivative against central FD and a complex step.

    The complex step, Im[f(Q + i h)] / h, is exact to machine precision here
    because every operation in the recursions is real-analytic and free of
    abs / max / comparisons -- it is a much sharper test than FD, which is
    limited to ~sqrt(eps) by cancellation.
    """
    if omega_p is None:
        def f(qq):
            return corrected_tau(u, qq, scheme)[0]
        ana, _ = dcorrected_tau(u, Q, scheme, wrt="Q")
        label = f"scheme='{scheme}'"
    else:
        def f(qq):
            return corrected_tau_linsys(u, qq, omega_p)
        ana = dcorrected_tau_linsys(u, Q, omega_p, wrt="Q")
        label = "linear system"

    h = h_rel * Q
    fd = (f(Q + h) - f(Q - h)) / (2.0 * h)

    cs = None
    if omega_p is None:                      # complex step needs no linear solve
        hc = 1e-30
        cs = np.imag(f(np.complex128(Q + 1j * hc))) / hc

    scale = np.max(np.abs(ana))
    err_fd = np.max(np.abs(ana - fd)) / scale
    out = f"{label:<22} Q = {Q:8.3g}  max rel. err  FD = {err_fd:.3e}"
    if cs is not None:
        err_cs = np.max(np.abs(ana - cs)) / scale
        out += f"   complex-step = {err_cs:.3e}"
    if verbose:
        print(out)
    return dict(analytic=ana, fd=fd, cs=cs, err_fd=err_fd)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--Q", type=float, default=None,
                   help="single Q to report in detail (default: sweep)")
    p.add_argument("--N", type=int, default=5, help="number of mechanisms")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--h-rel", type=float, default=1e-6,
                   help="relative step for the central difference")
    a = p.parse_args()

    # stand-in for the stored band coefficients: u_p = tau_p * Q, O(1) each
    rng = np.random.default_rng(a.seed)
    u = np.sort(1.0 + 1.5 * rng.random(a.N))
    omega_p = 2.0 * np.pi * np.logspace(-2, 1, a.N)
    print("u_p = tau_p(Q=1) :", np.array2string(u, precision=4))
    print("f_p [Hz]         :",
          np.array2string(omega_p / (2 * np.pi), precision=4), "\n")

    if a.Q is not None:
        for scheme in ("recursion", "exact"):
            tau_c, delta = corrected_tau(u, a.Q, scheme)
            dtau, ddelta = dcorrected_tau(u, a.Q, scheme, wrt="Q")
            dtau_q, _ = dcorrected_tau(u, a.Q, scheme, wrt="qinv")
            print(f"--- scheme = '{scheme}', Q = {a.Q:g}")
            print(f"{'p':>3} {'tau_p':>13} {'delta_p':>10} {'tau_p corr':>13} "
                  f"{'dtau/dQ':>14} {'dtau/d(1/Q)':>14}")
            for i in range(a.N):
                print(f"{i:>3} {u[i] / a.Q:13.6e} {delta[i]:10.5f} "
                      f"{tau_c[i]:13.6e} {dtau[i]:14.6e} {dtau_q[i]:14.6e}")
            print()
        for scheme in ("recursion", "exact"):
            fd_check(u, a.Q, scheme, h_rel=a.h_rel)
        fd_check(u, a.Q, omega_p=omega_p, h_rel=a.h_rel)
        return

    print("validation sweep")
    print("-" * 78)
    for Q in (5.0, 10.0, 20.0, 50.0, 100.0, 300.0, 1000.0, 5000.0):
        for scheme in ("recursion", "exact"):
            fd_check(u, Q, scheme, h_rel=a.h_rel)
        fd_check(u, Q, omega_p=omega_p, h_rel=a.h_rel)
        print("-" * 78)


if __name__ == "__main__":
    main()