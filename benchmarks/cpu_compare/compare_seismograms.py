#!/usr/bin/env python3
"""Compare the seismograms of two runs: compare_seismograms.py <dir a> <dir b>"""
import sys
from pathlib import Path

import h5py
import numpy as np


def read(folder):
    out = {}
    for f in sorted(Path(folder).glob("seismograms_*.h5")):
        with h5py.File(f) as h:
            h.visititems(lambda n, o: out.__setitem__(f"{f.name}/{n}", o[()])
                         if isinstance(o, h5py.Dataset) and o.dtype.kind == "f" and o.size else None)
    return out


a, b = read(sys.argv[1]), read(sys.argv[2])
if not a or a.keys() != b.keys():
    sys.exit("CHECK FAILED: no seismograms, or not the same datasets")
worst, used, broken = 0.0, 0, 0
for k in a:
    # (time, value) pairs: compare the values
    x, y = (d[k][..., -1] if d[k].ndim > 1 and d[k].shape[-1] == 2 else d[k] for d in (a, b))
    peak = np.abs(x).max()
    if not (np.isfinite(peak) and np.isfinite(y).all()):
        broken += 1
        continue
    if peak == 0:       # a component the wave does not excite, no evidence either way
        continue
    used += 1
    diff = np.abs(x - y).max() / peak
    worst = max(worst, diff)
    print(f"   {k}: peak {peak:.4g}, max |difference| / peak = {diff:.2e}")
ok = used > 0 and broken == 0 and worst < 1e-3
print(f"CHECK {'PASSED' if ok else 'FAILED'}: worst relative difference {worst:.2e} over "
      f"{used} nonzero traces, {broken} not finite")
