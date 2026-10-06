#!/usr/bin/env python3
"""Checks for the thermo-acoustic-solid example (solid + fluid + heat).

EXAMPLES/thermoelastic already covers the solid half of the monolithic system of
heat.pdf (29). What it cannot cover is the half that needs water: the fluid
block A_chichi, the thermo-acoustic volume term C_thetachi, and the two
interface operators on Gamma_I. This deck has all of them, and the checks below
are chosen so that each one is pinned by something with a known answer.

  A  CROSS-SOLVER.  With alpha = 0 the thermal row decouples completely and the
     TASI system collapses to the plain acoustic-elastic problem. xasi solves
     that explicitly, through a different assembly, a different time scheme and
     a different interface implementation. The two must agree. This is the only
     check here that validates the fluid block and Q_uchi against code that does
     not share theirs.

     The two schemes are both second order but different (average-acceleration
     Newmark against central differences), so they agree to O(dt^2) accumulated
     over the run, not exactly -- a few percent at this dt. The pressure channel
     is compared in the resolved band only: it is chi'', so unresolved
     grid-scale content from a point source dominates the raw trace in BOTH
     solvers. Low-passed, they agree; raw, neither is meaningful.

  B  alpha = 0 with the HEAT source must leave everything EXACTLY at rest --
     solid, water and pressure alike. gamma = 3 kappa alpha multiplies every
     path out of the thermal row, so a leak shows at full precision.

  C  linearity: while the coupling is weak, doubling alpha doubles the response
     in BOTH the solid and the water. alpha = 1e-4 is where that is cleanest,
     and it is bracketed on both sides for a reason (see ALPHA_WEAK).

  D  signs: heating the solid lifts the seafloor, and lifting the seafloor
     COMPRESSES the water above it.

  E  strong coupling drains the thermal peak into the mechanics, and the far
     field stops being diffusive -- the T0*C^T terms of heat.pdf (21) row 3,
     which are adiabatic heating by dilatation. Two things follow and both are
     checked, because a sign error on that term would reverse them together: the
     peak at the source FALLS, and the far field grows in AMPLITUDE. Amplitude,
     not temperature: what reaches r = 2 is now carried by the elastic wave
     rather than by conduction, so it swings both ways -- compression heats,
     rarefaction cools -- and at alpha = 1e-2 the largest excursion there is a
     COOLING one. "Warmer" would be the wrong word; "louder" is the right one.

  G  BUDGET. Everything above is a ratio, a sign, or a comparison against
     another run, so none of it fixes a SCALE. This one does, by integrating
     over the mesh against the solver's own quadrature:

       int rho*cv*theta dV  +  T0 int gamma*div(u) dV  =  Q_injected

     which is the thermal equation integrated over an insulated domain and then
     over time. At alpha = 0 it reduces to "the heat that came out is the heat
     that went in". With alpha in the solid it also fixes the T0*C^T pairing:
     the two blocks must be exact transpose partners with that factor, or the
     mechanical term does not pay for the heat the thermal row lost.

     What it does NOT fix is the constant in gamma = 3*kappa*alpha, because the
     identity is a property of the equations and holds for any gamma used
     consistently. That constant is pinned instead by two unit tests --
     ThermoelasticKernel.SolidCouplingMagnitudeMatchesVolumeIntegral and
     .ThermoAcousticCouplingIsDiagonal -- which check it against a closed form
     on one element.

  H  the interface surface: its quadrature integrates to the exact area, and the
     normal displacement agrees across it. The second is a WEAK condition -- the
     coupling enforces it through the equations, not pointwise -- so it bounds
     rather than pins; what it excludes is an interface that is decoupled,
     mis-paired or wrongly signed.

  F  path isolation: run with alpha in the SOLID only, then in the FLUID only.
     The water must move in both cases, and for different reasons -- through the
     interface in the first, through C_thetachi in the second. Checks C/D/E all
     have both paths open at once and would pass with either one dead.

    python3 benchmark.py [nprocs]

Everything is re-meshed and re-interpolated here, so it does not depend on
run.sh having been run first; alpha lives in the material database, so each
value re-runs xgen_database.
"""
import glob
import re
import subprocess
import sys

import h5py
import numpy as np

CONFIG = "DATA/config.yaml"
BIN_DIR = "../../bin"

# BXP is +chi''. The physical pressure is -chi'' (AcousticSolver's snapshot
# field "pressure" has the minus), so the seismogram channel is its negative.
# Converting explicitly beats assuming either convention.
P_FROM_SEISMO = -1.0

# xgen_database prints "Maximum Frequency Resolved 0.75" for this mesh. Check A
# compares inside that band, comfortably.
#
# Why filter at all: a point source radiates into every wavenumber the mesh can
# hold, and the part above the resolved frequency is grid-scale content that
# neither solver represents -- each carries its own. It is small in the
# displacement (a few % of peak) and it DOMINATES the pressure, which is chi'',
# so the second time derivative weights it by omega^2. Raw, the two pressure
# traces differ by 118% of peak and correlate at 0.06; below 0.5 they differ by
# 2.1% and correlate at 0.996. The raw number is printed as information.
FC = 0.5

# alpha for the weak-coupling checks C and D. Linearity degrades on BOTH sides
# of 1e-4, for two different reasons, and the ratio max|u(2a)|/max|u(a)| shows it:
#
#   alpha    1e-6    1e-5    1e-4     3e-4    1e-3
#   solid   1.869   1.909   1.9973   1.985   1.830
#   water   1.615   1.984   1.9982   1.965   1.686
#
# Above 1e-4 the genuine two-way feedback -- the T0*C^T terms, which are O(alpha^2)
# in the response -- is no longer negligible, which is the physics check E is
# about. BELOW it the limit is numerical: gmres_rtol is relative to the whole
# residual, and the thermal row is O(theta) ~ 0.3 whatever alpha is, while the
# mechanical rows are O(alpha). So the mechanical response is resolved only to
# gmres_rtol relative to the THERMAL scale, and shrinking alpha walks it into
# that floor. Worth knowing before reading any weakly-coupled TASI run.
ALPHA_WEAK = 1e-4

# alpha for the strongly coupled checks E and F. 5e-2 -- which the solid-only
# deck in ../thermoelastic uses -- is past this deck's stability limit: kappa is
# larger here (12 in the solid, 4 in the water, against 2.67 there), and with it
# in the FLUID the run diverges outright (max |p| reached 2.6e+14). 1e-2 is
# strongly coupled -- GMRES goes from 2.8 to 5.3 iterations per step -- and stable.
ALPHA_STRONG = 1e-2

# Check G's strong case puts alpha in the SOLID only, on purpose. div(u) there
# is read straight from the strain snapshot; the FLUID has no div(u) output, and
# reconstructing it from the pressure as chi''/kappa is only a first-order
# relation -- at alpha = 1e-2 in the water the budget evaluated that way misses
# by 4.4%, which is the reconstruction failing, not the solver. With the fluid's
# alpha zeroed the budget closes to 0.1% even at 5e-2, where the mechanical term
# reaches 165% of the injected heat and the thermal content goes NEGATIVE.
ALPHA_BUDGET = 5e-2

# source.in: factor 1.0 x heat rate 1.0, with a unit-area source time function
Q_INJECTED = 1.0

# GLL quadrature, NGLL = 5. Verified against the mesh: these weights times
# jacodet integrate the domain to 3071.99993 against an exact 3072.
GLL_W = np.array([1 / 10, 49 / 90, 32 / 45, 49 / 90, 1 / 10])

# bulk modulus of the solid, rho*(vp^2 - 4/3 vs^2) = 2*(9 - 3), from config.yaml
KAPPA_SOLID = 12.0
T0 = 300.0

DOMAIN_VOLUME = 16.0 * 16.0 * 12.0
INTERFACE_AREA = 16.0 * 16.0

RECV_SOLID = "TE.S002"      # (2, 0, -2), level with the source: BHX is radial
RECV_SEAFLOOR = "TE.S000"   # (0, 0, -0.5), just under the seafloor
RECV_WATER = "OC.W005"      # (0, 0, +0.5), just above it
RECV_WATER_UP = "OC.W020"   # (0, 0, +2.0), mid-column


# ---------------------------------------------------------------- deck editing
def _edit(pattern, repl, count=1):
    with open(CONFIG) as f:
        text = f.read()
    new, n = re.subn(pattern, repl, text, count=count, flags=re.M)
    if n != count:
        raise RuntimeError(f"{CONFIG}: expected {count} match(es) of {pattern}, got {n}")
    with open(CONFIG, "w") as f:
        f.write(new)


def set_alpha(fluid, solid=None):
    """Rewrite alpha, the last field of each `heat` property string.

    The entries appear in config order: tag 0 (water) first, tag 1 (solid)
    second. `solid=None` means "the same as the fluid".
    """
    if solid is None:
        solid = fluid
    values = iter([fluid, solid])
    with open(CONFIG) as f:
        text = f.read()
    new, n = re.subn(r'^(\s*heat:\s*"3\s+\S+(?:\s+\S+)+?)\s+\S+"',
                     lambda m: f'{m.group(1)} {next(values):g}"', text, flags=re.M)
    if n != 2:
        raise RuntimeError(f"{CONFIG}: expected 2 heat property strings, found {n}")
    with open(CONFIG, "w") as f:
        f.write(new)


def set_source(name):
    _edit(r'^(\s*filename:\s*")[^"]*(")', rf'\g<1>{name}\g<2>')


def set_scheme(name):
    _edit(r'^(\s*time_scheme:\s*")[^"]*(")', rf'\g<1>{name}\g<2>')


# ---------------------------------------------------------------- running
def sh(np_, exe, *args):
    return subprocess.run(["mpirun", "-np", str(np_), f"{BIN_DIR}/{exe}", *args],
                          check=True, capture_output=True, text=True).stdout


def load(path):
    """{channel: trace} plus the time axis."""
    with h5py.File(path, "r") as f:
        dt = float(np.atleast_1d(f.attrs["header/delta"])[0])
        t0 = float(np.atleast_1d(f.attrs["header/t0"])[0])
        npts = int(np.atleast_1d(f.attrs["header/npts"])[0])
        out = {}
        f.visititems(lambda n, o: out.__setitem__(n, o[()].ravel())
                     if isinstance(o, h5py.Dataset) else None)
    return out, t0 + dt * np.arange(npts), dt


def run_tasi(np_, alpha_f, alpha_s=None, source="source.in"):
    """One xtasi run. Returns (elastic, acoustic, heat, t, stdout)."""
    set_alpha(alpha_f, alpha_s)
    set_source(source)
    set_scheme("NewmarkImplicit")
    sh(np_, "xgen_database")
    out = sh(np_, "xtasi")
    el, t, _ = load("OUTPUT_FILES/seismograms_el.h5")
    ac, _, _ = load("OUTPUT_FILES/seismograms_ac.h5")
    ht, _, _ = load("OUTPUT_FILES/seismograms_heat.h5")
    return el, ac, ht, t, out


def peak_theta(stdout):
    """Global max |theta| over the mesh, which the solver prints. The receivers
    cannot supply it: the peak sits at the source."""
    return max(float(m) for m in
               re.findall(r"max norm temperature perturbation = ([0-9.eE+-]+)", stdout))


# ---------------------------------------------------------------- comparisons
def lowpass(x, dt, fc):
    """Gaussian low-pass, half amplitude at fc. Zero phase, so it cannot
    manufacture or hide a time shift between the two traces."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), dt)
    return np.fft.irfft(X * np.exp(-np.log(2) * (f / fc) ** 2), n=len(x))


def compare(a, b, keys, label, tol, dt, fc=FC):
    """Agreement over `keys`, as a fraction of the reference peak.

    Measured in the resolved band; the raw figure is printed beside it because
    the difference between the two is the whole reason the filter is here, and
    hiding it would make the check look better than it is.
    """
    peak = max(np.abs(b[k]).max() for k in keys)
    worst, worst_k, corr, raw = 0.0, None, 1.0, 0.0
    for k in keys:
        x, y = lowpass(a[k], dt, fc), lowpass(b[k], dt, fc)
        d = np.abs(x - y).max() / peak
        if d > worst:
            worst, worst_k = d, k
        raw = max(raw, np.abs(a[k] - b[k]).max() / peak)
        if np.abs(y).max() > 0.05 * peak:
            corr = min(corr, np.corrcoef(x, y)[0, 1])
    ok = worst < tol and corr > 0.99
    print(f"  {'pass' if ok else 'FAIL'}  {label}: {worst:.2%} of peak ({worst_k}), "
          f"corr {corr:.4f}  [tol {tol:.1%}]   (raw, unfiltered: {raw:.1%})")
    return ok



# ---------------------------------------------------------------- volume integrals
def _h5(path, keys):
    """Read datasets and CLOSE the file.

    Non-negotiable: an h5py handle left open on OUTPUT_FILES makes the next
    solver run fail with `H5FD__sec2_lock(): unable to lock file, errno = 11`
    and exit 255, which reads like a solver crash.
    """
    with h5py.File(path, "r") as f:
        return {k: f[k][:] for k in keys}


def _last_snapshot():
    """(mechanical, thermal) file names of the final snapshot written."""
    mech = sorted(glob.glob("OUTPUT_FILES/snap_it*.h5"))
    heat = sorted(glob.glob("OUTPUT_FILES/snap_heat_it*.h5"))
    if not mech or not heat:
        raise RuntimeError("no snapshots in OUTPUT_FILES; is snapshots.enabled true?")
    return mech[-1], heat[-1]


def quadrature():
    """(w*J per point, material type per element) -- the solver's own quadrature."""
    g = _h5("OUTPUT_FILES/mesh.h5", ["jacodet", "elem_mat_type"])
    w1 = GLL_W
    w3 = (w1[None, None, :] * w1[None, :, None] * w1[:, None, None]).ravel()
    return w3[None, :] * g["jacodet"], g["elem_mat_type"]


def budget(alpha_solid, alpha_fluid):
    """int rho*cv*theta dV and T0*int gamma*div(u) dV from the last snapshot."""
    wJ, mt = quadrature()
    mech_f, heat_f = _last_snapshot()
    theta = _h5(heat_f, ["temperature"])["temperature"] - T0
    heat = float((wJ * theta).sum())

    gdiv = np.zeros_like(theta)
    if alpha_solid != 0.0:
        s = _h5(mech_f, ["strain_xx", "strain_yy", "strain_zz"])
        div = s["strain_xx"] + s["strain_yy"] + s["strain_zz"]
        gdiv[mt == 1] = 3.0 * KAPPA_SOLID * alpha_solid * div[mt == 1]
    if alpha_fluid != 0.0:
        # gamma_f*div u = 3*alpha*chi'' , and the snapshot's "pressure" is -chi''.
        # First order in alpha only -- see ALPHA_BUDGET.
        p = _h5(mech_f, ["pressure"])["pressure"]
        gdiv[mt == 0] = -3.0 * alpha_fluid * p[mt == 0]
    return heat, float(T0 * (wJ * gdiv).sum())


def interface():
    """Coupling-surface geometry and the normal displacement on either side.

    mesh.h5 concatenates PER-RANK blocks: `connectivity` rows are in rank order
    but their entries are rank-local node ids, and the coupling surface's
    `face_ielem*` are rank-local element ids. So both need their rank's offset
    before they can index `globcoord`, and which rank a face belongs to comes
    from the per-rank `nfaces`. Indexing them flat happens to work at one rank
    and silently reads the wrong nodes at any other.
    """
    base = "coupling_surfaces/acoustic_elastic/"
    m = _h5("OUTPUT_FILES/mesh.h5",
            [base + k for k in ("face_ielem1", "gll_nodes1", "face_ielem2",
                                "gll_nodes2", "jacoSFw", "nfaces")] +
            ["connectivity", "globcoord", "nelmnts", "ndof"])

    nfaces = m[base + "nfaces"]
    elem_off = np.concatenate(([0], np.cumsum(m["nelmnts"])[:-1]))
    node_off = np.concatenate(([0], np.cumsum(m["ndof"])[:-1]))
    face_rank = np.repeat(np.arange(len(nfaces)), nfaces)   # rank owning each face

    conn, xyz = m["connectivity"], m["globcoord"]

    def nodes(ielem_local, gll):
        erow = elem_off[face_rank] + ielem_local          # row in `connectivity`
        return conn[erow[:, None], gll] + node_off[face_rank][:, None]

    n1 = nodes(m[base + "face_ielem1"], m[base + "gll_nodes1"])
    n2 = nodes(m[base + "face_ielem2"], m[base + "gll_nodes2"])
    gap = np.abs(xyz[n1] - xyz[n2]).max()

    # the snapshot is indexed by the same concatenated element rows
    uz = _h5(_last_snapshot()[0], ["displ_z"])["displ_z"]
    e1 = elem_off[face_rank] + m[base + "face_ielem1"]
    e2 = elem_off[face_rank] + m[base + "face_ielem2"]
    u1 = uz[e1[:, None], m[base + "gll_nodes1"]]
    u2 = uz[e2[:, None], m[base + "gll_nodes2"]]
    w = m[base + "jacoSFw"]
    return float(w.sum()), float(gap), float((w * u1).sum()), float((w * u2).sum())


def main():
    np_ = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    with open(CONFIG) as f:
        original = f.read()

    # The deck's own alpha is never used below -- every run sets it explicitly --
    # so a deck left at alpha = 0 would sail through all eight checks while
    # run.sh produced an inert simulation. Catch that here rather than in a
    # slurm job three hours later, which is how it was caught the first time.
    if re.search(r'^\s*heat:\s*"3\s+\S+\s+\S+\s+\S+\s+0(\.0*)?"\s*(#|$)',
                 original, flags=re.M):
        print(f"FAIL  {CONFIG} ships with alpha = 0: the deck is uncoupled, and "
              f"run.sh would produce no motion at all")
        return 1

    ok = True
    try:
        sh(np_, "xmesh3D")

        # ---- A. cross-solver, uncoupled -----------------------------------
        print("A  xtasi vs xasi, alpha = 0, explosion source")
        el_i, ac_i, _, _, _ = run_tasi(np_, 0.0, source="source_mech.in")
        set_scheme("Newmark")
        sh(np_, "xasi")
        el_e, _, dt = load("OUTPUT_FILES/seismograms_el.h5")
        ac_e, _, _ = load("OUTPUT_FILES/seismograms_ac.h5")

        d_el = [k for k in el_i if k.endswith(".semd")]
        d_ac = [k for k in ac_i if k.endswith(".semd")]
        p_ac = [k for k in ac_i if k.endswith(".semp")]
        ok &= compare(el_i, el_e, d_el, "solid displacement", 0.015, dt)
        ok &= compare(ac_i, ac_e, d_ac, "fluid displacement", 0.015, dt)
        ok &= compare(ac_i, ac_e, p_ac, "fluid pressure", 0.05, dt)

        # ---- B. uncoupled, heat source: nothing moves ----------------------
        print("\nB  alpha = 0, heat source: nothing may move")
        el0, ac0, ht0, t, out0 = run_tasi(np_, 0.0)
        peak0 = peak_theta(out0)
        moved = {k: np.abs(v).max() for k, v in {**el0, **ac0}.items()
                 if np.any(v != 0.0)}
        if moved:
            print(f"  FAIL  alpha = 0 moved {len(moved)} channel(s), "
                  f"worst {max(moved.values()):.3e} ({max(moved, key=moved.get)})")
            ok = False
        else:
            print(f"  pass  all {len(el0) + len(ac0)} mechanical channels are "
                  f"identically zero at every sample")
        heat0, _ = budget(0.0, 0.0)

        # ---- C. linearity in alpha ----------------------------------------
        print(f"\nC  weak coupling is linear in alpha (alpha = {ALPHA_WEAK:g})")
        el1, ac1, ht1, _, _ = run_tasi(np_, ALPHA_WEAK)
        el2, ac2, _, _, _ = run_tasi(np_, 2 * ALPHA_WEAK)
        for name, a, b in (("solid |u|", el1, el2), ("water |p|", ac1, ac2)):
            keys = [k for k in a if k.endswith(".semd" if "u" in name else ".semp")]
            p1 = max(np.abs(a[k]).max() for k in keys)
            p2 = max(np.abs(b[k]).max() for k in keys)
            r = p2 / p1 if p1 > 0 else np.nan
            good = np.isfinite(r) and abs(r - 2.0) < 0.02
            ok &= good
            print(f"  {'pass' if good else 'FAIL'}  doubling alpha scales "
                  f"{name} by x{r:.4f} (expected x2)")

        # ---- D. signs ------------------------------------------------------
        print("\nD  heating lifts the seafloor and compresses the water")
        uz = el1[f"{RECV_SEAFLOOR}.BHZ.semd"]
        uz_pk = uz[np.argmax(np.abs(uz))]
        pw = P_FROM_SEISMO * ac1[f"{RECV_WATER}.BXP.semp"]
        pw_pk = pw[np.argmax(np.abs(pw))]
        good = uz_pk > 0 and pw_pk > 0
        ok &= good
        print(f"  {'pass' if good else 'FAIL'}  {RECV_SEAFLOOR} uz = {uz_pk:+.4e} "
              f"(up is +), {RECV_WATER} p = {pw_pk:+.4e} (compression is +)")

        ur = el1[f"{RECV_SOLID}.BHX.semd"]
        ur_pk = ur[np.argmax(np.abs(ur))]
        good = ur_pk > 0
        ok &= good
        print(f"  {'pass' if good else 'FAIL'}  {RECV_SOLID} u_radial = "
              f"{ur_pk:+.4e} (heating expands, so outward is +)")

        # ---- E. strong coupling moves heat out of the peak -----------------
        print(f"\nE  strong coupling (alpha = {ALPHA_STRONG:g}) drains the thermal "
              f"peak into the mechanics")
        T0 = 300.0
        _, _, ht3, _, out3 = run_tasi(np_, ALPHA_STRONG)
        peak3 = peak_theta(out3)
        good = peak3 < 0.95 * peak0
        ok &= good
        print(f"  {'pass' if good else 'FAIL'}  peak |theta| {peak3:.4e} vs "
              f"{peak0:.4e} uncoupled ({100 * (1 - peak3 / peak0):.1f}% lower)")

        far0 = np.abs(ht0[f"{RECV_SOLID}.T"] - T0).max()
        far3 = np.abs(ht3[f"{RECV_SOLID}.T"] - T0).max()
        good = far3 > 1.5 * far0
        ok &= good
        # the sign of the largest excursion, which is informative rather than
        # asserted: it is a wave, so which way it swings first depends on the
        # receiver, but a purely diffusive far field could never go negative
        tr = ht3[f"{RECV_SOLID}.T"] - T0
        sgn = "cooling" if tr[np.argmax(np.abs(tr))] < 0 else "warming"
        print(f"  {'pass' if good else 'FAIL'}  {RECV_SOLID} max |theta| {far3:.4e} vs "
              f"{far0:.4e} uncoupled (x{far3 / far0:.2f}, largest excursion is "
              f"{sgn}; uncoupled it can only warm)")

        # ---- F. the two paths into the water, one at a time ----------------
        print("\nF  each path into the water carries the signal on its own")
        _, ac_s, _, _, _ = run_tasi(np_, 0.0, ALPHA_STRONG)  # solid only -> interface
        _, ac_f, _, _, _ = run_tasi(np_, ALPHA_STRONG, 0.0)  # fluid only -> C_thetachi
        for label, a in (("solid alpha only (interface Q_uchi)", ac_s),
                         ("fluid alpha only (volume C_thetachi)", ac_f)):
            pk = max(np.abs(a[k]).max() for k in a if k.endswith(".semp"))
            good = pk > 0.0
            ok &= good
            print(f"  {'pass' if good else 'FAIL'}  {label}: max |p| = {pk:.4e}")

        # ---- G. the budget, which is the only check that fixes a scale -----
        print("\nG  the heat that came out is the heat that went in")
        wJ, mt = quadrature()
        vol = float(wJ.sum())
        good = abs(vol - DOMAIN_VOLUME) < 1e-4 * DOMAIN_VOLUME
        ok &= good
        print(f"  {'pass' if good else 'FAIL'}  quadrature: sum(w*J) = {vol:.5f} vs "
              f"the exact volume {DOMAIN_VOLUME:g}")

        good = abs(heat0 - Q_INJECTED) < 0.01 * Q_INJECTED
        ok &= good
        print(f"  {'pass' if good else 'FAIL'}  alpha = 0: int rho*cv*theta dV = "
              f"{heat0:.6f} vs the injected {Q_INJECTED:g} "
              f"({100 * (heat0 / Q_INJECTED - 1):+.2f}%)")

        # strongly coupled, and in the solid only so that div(u) is read rather
        # than reconstructed. The mechanical term then dominates the budget.
        run_tasi(np_, 0.0, ALPHA_BUDGET)
        heat_b, mech_b = budget(ALPHA_BUDGET, 0.0)
        total = heat_b + mech_b
        good = abs(total - Q_INJECTED) < 0.015 * Q_INJECTED
        ok &= good
        print(f"  {'pass' if good else 'FAIL'}  alpha_solid = {ALPHA_BUDGET:g}: heat "
              f"{heat_b:+.6f} + T0*int(gamma div u) {mech_b:+.6f} = {total:.6f} "
              f"({100 * (total / Q_INJECTED - 1):+.2f}%); the mechanical term is "
              f"{100 * mech_b / Q_INJECTED:.0f}% of the budget")

        # ---- H. the interface ---------------------------------------------
        print("\nH  the coupling surface")
        area, gap, iu1, iu2 = interface()
        good = abs(area - INTERFACE_AREA) < 1e-6 * INTERFACE_AREA
        ok &= good
        print(f"  {'pass' if good else 'FAIL'}  jacoSFw integrates to {area:.6f} vs "
              f"the exact area {INTERFACE_AREA:g}")

        good = gap == 0.0
        ok &= good
        print(f"  {'pass' if good else 'FAIL'}  the paired points coincide: worst "
              f"|x_fluid - x_solid| = {gap:.3e}")

        rel = abs(iu1 - iu2) / max(abs(iu1), abs(iu2))
        good = rel < 0.10
        ok &= good
        print(f"  {'pass' if good else 'FAIL'}  normal displacement across it: "
              f"int u_z dS = {iu1:.6e} (fluid) vs {iu2:.6e} (solid), {rel:.2%} apart "
              f"[weak condition, bound 10%; read from the alpha = "
              f"{ALPHA_BUDGET:g} run above]")

        # ---- figure ---------------------------------------------------------
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(14, 4))
            ax[0].plot(t, el1[f"{RECV_SEAFLOOR}.BHZ.semd"], label=f"{RECV_SEAFLOOR} $u_z$")
            ax[0].plot(t, el1[f"{RECV_SOLID}.BHX.semd"], label=f"{RECV_SOLID} $u_r$")
            ax[0].set_title(f"solid, "r"$\alpha$"f" = {ALPHA_WEAK:g}")
            ax[1].plot(t, P_FROM_SEISMO * ac1[f"{RECV_WATER}.BXP.semp"],
                       label=f"{RECV_WATER} (z=+0.5)")
            ax[1].plot(t, P_FROM_SEISMO * ac1[f"{RECV_WATER_UP}.BXP.semp"],
                       label=f"{RECV_WATER_UP} (z=+2)")
            ax[1].set_title(f"water pressure, "r"$\alpha$"f" = {ALPHA_WEAK:g}")
            ax[2].plot(t, ht0[f"{RECV_SOLID}.T"] - T0, label=r"$\alpha = 0$")
            ax[2].plot(t, ht3[f"{RECV_SOLID}.T"] - T0, label=f"$\\alpha$ = {ALPHA_STRONG:g}")
            ax[2].set_title(rf"$\theta$ at {RECV_SOLID}")
            for a in ax:
                a.set_xlabel("time")
                a.legend()
            fig.tight_layout()
            fig.savefig("benchmark.png", dpi=110)
            print("\nfigure written to benchmark.png")
        except ImportError:
            print("\n(matplotlib not available, skipping the figure)")
    finally:
        # Leave the deck as it was found -- the database too, since alpha lives
        # in it and restoring config.yaml alone would leave the next xtasi run
        # using whichever value was swept last.
        with open(CONFIG, "w") as f:
            f.write(original)
        sh(np_, "xgen_database")

    print("\n" + ("thermo_acoustic_solid: OK" if ok else "thermo_acoustic_solid: FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
