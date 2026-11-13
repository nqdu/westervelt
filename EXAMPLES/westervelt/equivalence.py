"""beta = 0: xwestervelt is the same discrete system as xfwd_ac, to the bit.

With p stored in chi, the linear p-equation with load f is xfwd_ac's chi-equation
with the same nodal load, so on the same mesh, database and source the two step the
very same arrays. xwestervelt records d2p/dt2 (BXP.sema, with
seismograms.fields.acceleration) and xfwd_ac records its pressure -chi_tt (BXP.semp),
so  sema(xwestervelt) == -semp(xfwd_ac)  sample for sample.

"Same nodal load": xfwd_ac filters a PRESSURE source by the compliance when the fluid
attenuates (CPML.pdf 7.4), xwestervelt never does (f of Westervelt.pdf (5) is the plain
load). So the attenuating cases use a FORCE source, unfiltered in both, and the
filtered pressure-source case is run to show the (expected) difference.

Medium and mesh: EXAMPLES/powerlaw_acoustic (power law y0 = 1.5), 10^3 elements.

On the GPU the force assembly accumulates with atomics, so two runs of the SAME
binary differ at rounding level; there xfwd_ac is run twice and the two solvers must
agree to within 10x that run-to-run spread instead of bit for bit.

    python3 equivalence.py <workdir> [nprocs] [bindir] [--gpu_mode]
"""

import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "powerlaw_acoustic" / "DATA"
# the force source off the mesh nodes: a point dipole ON a node (where the basis
# gradient jumps between elements) depends on which element hosts it, so it changes
# with the partition -- in xfwd_ac as much as here
FORCE_SRC = "1\n37.0 -52.0 23.0\n12\n0.0\n1.0\n1\n0.3 -0.5 0.8\n3\n"


def main():
    args = [a for a in sys.argv[1:] if a != "--gpu_mode"]
    gpu = ["--gpu_mode"] if "--gpu_mode" in sys.argv else []
    work = Path(args[0]).resolve()
    nproc = int(args[1]) if len(args) > 1 else 1
    bindir = Path(args[2] if len(args) > 2 else HERE.parents[1] / "bin").resolve()

    work.mkdir(parents=True, exist_ok=True)
    base_dir = work / "base_DATA"
    if base_dir.exists():
        shutil.rmtree(base_dir)
    shutil.copytree(SRC, base_dir)
    mesh = (base_dir / "mesh.yaml").read_text()
    mesh = (mesh.replace("nx: 60", "nx: 10").replace("ny: 60", "ny: 10")
                .replace("nz: 60", "nz: 10").replace("[0, 59]", "[0, 9]"))
    (base_dir / "mesh.yaml").write_text(mesh)
    base = yaml.safe_load((base_dir / "config.yaml").read_text())
    base["simulation"].update(dt=0.004, nstep=300)
    base["seismograms"]["fields"].update(pressure=True, acceleration=True)

    def run(exe, cwd, extra=()):
        cmd = ["mpirun", "-np", str(nproc), str(bindir / exe), *extra]
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
            sys.exit(f"{exe} failed in {cwd}")

    def lossless(c):
        c["materials"]["domain"][0]["fileorstr"] = "0 0 1000 1500 0 0"
        del c["materials"]["attenuation"]

    cases = [
        ("lossless_pressure", lossless, False, True),
        ("lossless_force", lossless, True, True),
        ("lossless_pressure_RK", lambda c: (lossless(c), c["simulation"].update(time_scheme="RK")), False, True),
        ("powerlaw_force", lambda c: None, True, True),
        # RK needs w_max dt < 2.78 for the memory variables, in xfwd_ac too
        ("powerlaw_force_RK", lambda c: c["simulation"].update(time_scheme="RK", dt=0.001, nstep=1200), True, True),
        ("powerlaw_pressure_filtered", lambda c: None, False, False),
    ]
    ok = True
    for name, mutate, force, expect_equal in cases:
        d = work / name
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(base_dir, d / "DATA")
        (d / "OUTPUT_FILES").mkdir()
        c = copy.deepcopy(base)
        mutate(c)
        (d / "DATA" / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        if force:
            (d / "DATA" / "source.in").write_text(FORCE_SRC)
        run("xmesh3D", d)
        run("xgen_database", d)
        out = d / "OUTPUT_FILES"
        noise = 0.0
        if gpu:
            run("xfwd_ac", d, gpu)
            (out / "seismograms_ac.h5").rename(out / "seismograms_ac_first.h5")
        run("xfwd_ac", d, gpu)
        run("xwestervelt", d, gpu)

        def traces(fname, suffix, sign):
            with h5py.File(out / fname, "r") as f:
                return {k: sign * np.ravel(f[k.replace(".semp", suffix)][:])
                        for k in f.keys() if k.endswith(".BXP.semp")}
        a = traces("seismograms_ac.h5", ".semp", -1.0)
        w = traces("seismograms_wv.h5", ".sema", 1.0)
        peak = max(float(np.max(np.abs(v))) for v in a.values())
        bitwise = all(np.array_equal(a[k], w[k]) for k in a)
        rel = max(float(np.max(np.abs(a[k] - w[k]))) for k in a) / peak
        if gpu:
            a1 = traces("seismograms_ac_first.h5", ".semp", -1.0)
            noise = max(float(np.max(np.abs(a[k] - a1[k]))) for k in a) / peak
        if not expect_equal:
            good = rel > 1e-3
        elif gpu:
            good = rel <= max(10.0 * noise, 1e-6)
        else:
            good = bitwise
        good = good and np.isfinite(peak)
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {name:28s} np={nproc}{' gpu' if gpu else ''}: "
              f"bitwise={bitwise}, max|sema_wv + semp_ac|/peak = {rel:.3e}"
              + (f", xfwd_ac run-to-run {noise:.3e}" if gpu else "")
              + ("" if expect_equal else "  (expected to differ: compliance filter)"))
    print("all equivalence checks passed" if ok else "SOME EQUIVALENCE CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
