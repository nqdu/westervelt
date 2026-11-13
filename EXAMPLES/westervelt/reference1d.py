"""A 1-D reference integration of the same PDE xwestervelt solves, for a plane wave.

Westervelt.pdf (25) in one dimension, with the memory variables (24):

    (kappa_U^-1 - 2 beta p / kappa0^2) p_tt + kappa_R^-1 sum_l a_l w_l M_l
        - rho^-1 p_zz = 2 beta / kappa0^2 p_t^2,        M_l' = -w_l M_l + p_tt,

written with the factors the database stores, kappa_U^-1 = scale/kappa0 and
kappa_R^-1 a_l w_l = Dfactor_l/kappa0, so it integrates exactly the Prony model the
SEM run was given. Method of lines, independent of the SEM in every respect:
4th-order central differences in z on a fine uniform grid (2nd order next to the
ends), classical RK4 in time with p_tt solved algebraically from the stage state,
p(0,t) and p_t(0,t) prescribed, rho^-1 p_z = 0 at the bottom (mirror ghost).
Physical units throughout.
"""

import numpy as np


def integrate(drive, rho, kappa0, beta, depth, dx, dt, nstep, rec_depths,
              scale=1.0, dfactor=(), w_sls=(), substeps=None):
    """p(t) at rec_depths, sampled at t = n * dt, n = 0 .. nstep-1.

    drive(t) -> (p, p_t, p_tt) at z = 0. rec_depths must be multiples of dx.
    The state is at rest for t <= 0. substeps RK4 steps per sample; by default
    enough for c_U h / dx <= 0.5 and for the memory variables: since p_tt carries
    -sum D_l M_l / scale, each M_l relaxes at up to w_l + sum_k D_k / scale, which
    has to stay inside RK4's real stability interval, h * rate <= 2.
    """
    nz = int(round(depth / dx)) + 1
    irec = [int(round(d / dx)) for d in rec_depths]
    for d, i in zip(rec_depths, irec):
        assert abs(i * dx - d) < 1e-9 * depth, "receiver not on the grid"
    D = np.asarray(dfactor, dtype=float)
    W = np.asarray(w_sls, dtype=float)
    nl = D.size

    mU = scale / kappa0              # kappa_U^-1
    cnl = beta / kappa0 ** 2
    inv_rho_dx2 = 1.0 / (rho * dx * dx)

    def pzz(p):
        out = np.empty_like(p)
        out[2:-2] = (-p[:-4] + 16 * p[1:-3] - 30 * p[2:-2] + 16 * p[3:-1] - p[4:]) / 12.0
        out[1] = p[0] - 2 * p[1] + p[2]
        out[-2] = p[-3] - 2 * p[-2] + p[-1]
        out[-1] = 2.0 * (p[-2] - p[-1])
        out[0] = 0.0
        return out * inv_rho_dx2

    def rhs(t, p, q, M):
        g, g1, g2 = drive(t)
        p = p.copy(); q = q.copy()
        p[0], q[0] = g, g1
        mem = (D[:, None] * M).sum(axis=0) / kappa0 if nl else 0.0
        ptt = (pzz(p) + 2.0 * cnl * q * q - mem) / (mU - 2.0 * cnl * p)
        ptt[0] = g2
        if np.any(mU - 2.0 * cnl * p <= 0):
            raise RuntimeError("nonlinear mass margin lost in the reference")
        dM = -W[:, None] * M + ptt[None, :] if nl else M
        return q, ptt, dM

    if substeps is None:
        c_u = np.sqrt(kappa0 / (scale * rho))
        rate = (W.max() + D.sum() / scale) if nl else 0.0
        hmax = min(0.5 * dx / c_u, 2.0 / rate if rate > 0 else np.inf)
        substeps = max(2, int(np.ceil(dt / hmax)))

    p = np.zeros(nz); q = np.zeros(nz); M = np.zeros((nl, nz))
    h = dt / substeps
    out = np.zeros((len(irec), nstep))
    t = 0.0
    for n in range(nstep):
        if n > 0:
            for _ in range(substeps):
                k1 = rhs(t, p, q, M)
                k2 = rhs(t + h / 2, p + h / 2 * k1[0], q + h / 2 * k1[1], M + h / 2 * k1[2])
                k3 = rhs(t + h / 2, p + h / 2 * k2[0], q + h / 2 * k2[1], M + h / 2 * k2[2])
                k4 = rhs(t + h, p + h * k3[0], q + h * k3[1], M + h * k3[2])
                p = p + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                q = q + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
                M = M + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
                t += h
                g, g1, _ = drive(t)
                p[0], q[0] = g, g1
        out[:, n] = p[irec]
    return out
