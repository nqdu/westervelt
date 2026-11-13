"""Parameters of the Westervelt plane-wave example, shared by every script here.

A plane wave in a water-like fluid, driven at the top of a rigid-walled column by
the prescribed pressure p(0, t) = P0 w(t) sin(omega t) (w a raised-cosine ramp over
RAMP_PERIODS periods). P0 is chosen for a plane-wave shock-formation distance

    xbar = rho c0^3 / (beta omega P0) = kappa0 c0 / (beta omega P0) = XBAR,

so the receivers at depth sigma * XBAR sample the Fubini solution at sigma. The
lossy case adds a y0 = 2 power law with Gol'dberg number GAMMA = 1/(alpha0 xbar).
"""

import numpy as np

RHO = 1000.0              # kg/m^3
C0 = 1500.0               # m/s, c_p at f0
KAPPA = RHO * C0 ** 2     # Pa
BETA = 3.5                # 1 + B/2A
F0 = 10.0                 # Hz, the drive and freq_ref
OMEGA = 2.0 * np.pi * F0
XBAR = 3000.0             # m, shock-formation distance
P0 = KAPPA * C0 / (BETA * OMEGA * XBAR)    # Pa, ~5.1 MPa, P0/kappa ~ 2.3e-3
RAMP_PERIODS = 2.0

DEPTH = 4000.0            # m, column length (12.5 m elements)
SIGMAS = [0.1, 0.25, 0.5, 0.75, 0.9]       # receiver depths in units of xbar

DT = 2.5e-4               # s
NSTEP = 14000             # 3.5 s: the bottom reflection reaches 0.9 xbar after that
WINDOW = (0.4, 1.6)       # retarded time tau = t - depth/c0 analysed, 12 periods

# lossy case: alpha(f) = ALPHA0 (f/F0)^2, Gol'dberg number GAMMA
GAMMA = 4.0
ALPHA0 = 1.0 / (GAMMA * XBAR)
# fit_powerlaw.py --fmin 8 --fmax 50 --fref 10 --y0 2 --N 8 --pole-pad-decades 1.5
#   (NNLS keeps one mechanism: the y0 = 2 law below its pole is a single relaxation)
LOSSY_FLUID = dict(
    model="power_law", y0=2.0, freq_range=[8, 50],
    w_sls=[9934.588266], tau_sls=[316.1379978],
    fit_inputs=dict(freq_ref=10, freq_range=[8, 50], y0=2.0),
)

# rescaled case (plan D4): solver units with rho* = 1000, M* = 2.25e9, L = 1 m,
# pressure unit SCALE_FORCE * L = 1e6 Pa, time unit L sqrt(rho*/M*) = 1/1500 s
SCALED = dict(density=1000.0, modulus=2.25e9, force=1.0e6)


def drive(t):
    """p, dp/dt, d2p/dt2 at the top surface, physical units, t in s."""
    t = np.asarray(t, dtype=float)
    tr = RAMP_PERIODS / F0
    a = np.pi / tr
    on = (t > 0) & (t < tr)
    w = np.where(t >= tr, 1.0, np.where(on, 0.5 * (1.0 - np.cos(a * t)), 0.0))
    w1 = np.where(on, 0.5 * a * np.sin(a * t), 0.0)
    w2 = np.where(on, 0.5 * a * a * np.cos(a * t), 0.0)
    s, c = np.sin(OMEGA * t), np.cos(OMEGA * t)
    p = P0 * w * s
    p1 = P0 * (w1 * s + w * OMEGA * c)
    p2 = P0 * (w2 * s + 2.0 * w1 * OMEGA * c - w * OMEGA ** 2 * s)
    return p, p1, p2


# Gaussian pulse (make_bc.py --stf gaussian): p(0, t) = P0 exp(-(t - T0)^2 / (2 S^2)).
# S is chosen so that its steepest slope, P0 exp(-1/2) / S, equals that of the sine,
# omega P0: the pulse's leading edge then also shocks at XBAR. T0 = 6 S starts the
# surface at 1.5e-8 P0.
GAUSS_S = np.exp(-0.5) / OMEGA      # s, ~9.65 ms
GAUSS_T0 = 6.0 * GAUSS_S            # s


def drive_gaussian(t):
    """p, dp/dt, d2p/dt2 of the Gaussian pulse at the top surface, physical units."""
    x = (np.asarray(t, dtype=float) - GAUSS_T0) / GAUSS_S
    p = P0 * np.exp(-0.5 * x * x)
    return p, -p * x / GAUSS_S, p * (x * x - 1.0) / GAUSS_S ** 2


DRIVES = {"sine": drive, "gaussian": drive_gaussian}


def receivers():
    """(name, depth) of every receiver, at the centre of the column."""
    return [(f"S{int(round(100 * s)):03d}", s * XBAR) for s in SIGMAS]
