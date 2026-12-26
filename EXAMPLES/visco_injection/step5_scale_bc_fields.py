#!/usr/bin/env python3
"""Move the axisemlib coupling output into BC_FIELD/, in westervelt's internal units.

axisemlib writes coupling/OUTPUT_DIR/discontinuity_el.bin.rank.NNNNN in SI: one
record per time step, [u][a][traction], each (nfaces, 25, 3) float32, with u in m,
a in m/s^2 and the traction in Pa. The solver reads BC_FIELD/ as is, in its
internal units (DATA/mesh.yaml and DATA/config.yaml): length 1000 m, density
1000 kg/m^3, modulus 1e9 Pa, force 1e6 N, so time 1 s, displacement
force * L^2 / modulus = 1000 m, acceleration 1000 m/s^2 and stress
modulus * displacement / L = 1e9 Pa. So u and a are divided by 1000 and the
traction by 1e9.

    python3 step5_scale_bc_fields.py      (after `axisemlib coupling`)
"""
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
NGLL2, NCOMP, NFIELD = 25, 3, 3
SCALE = (1e-3, 1e-3, 1e-9)          # u, a, traction


def main():
    nt = int(yaml.safe_load(open(HERE / "coupling/param.yaml"))["nt"])
    src, dst = HERE / "coupling/OUTPUT_DIR", HERE / "BC_FIELD"
    dst.mkdir(exist_ok=True)
    files = sorted(src.glob("discontinuity_*.bin.rank.*"))
    if not files:
        raise SystemExit(f"no discontinuity files in {src}")
    nfaces_total = 0
    for f in files:
        if not f.name.startswith("discontinuity_el"):
            raise SystemExit(f"{f}: this example has solid faces only")
        n = f.stat().st_size // 4
        nfaces, rest = divmod(n, nt * NFIELD * NGLL2 * NCOMP)
        if rest or nfaces == 0:
            raise SystemExit(f"{f}: {n} values is not {nt} records of whole faces")
        a = np.memmap(f, dtype=np.float32, mode="r", shape=(nt, NFIELD, nfaces * NGLL2 * NCOMP))
        out = np.memmap(dst / f.name, dtype=np.float32, mode="w+", shape=a.shape)
        for it0 in range(0, nt, 500):
            sl = slice(it0, min(nt, it0 + 500))
            for k, s in enumerate(SCALE):
                out[sl, k] = a[sl, k] * np.float32(s)
        out.flush()
        del a, out
        nfaces_total += nfaces
    print(f"BC_FIELD/: {len(files)} rank files, {nfaces_total} faces, {nt} records")


if __name__ == "__main__":
    main()
