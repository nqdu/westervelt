#!/usr/bin/env python3
"""The fluid of the Westervelt FD case: water (rho 1.03, vp 1.5) with beta = 3.5,
tapered to 0 within R_IN of the point source (smoothstep up to R_OUT).

A point source's pressure is singular at the source: its SEM value at the source node
is ~30 times that 10 m away, so a source strong enough for 2 beta p / kappa0 ~ 0.1
between source and receivers would lose the nonlinear mass margin (26) at the source
node itself. Making the medium linear there keeps the margin while the nonlinear
interaction happens where the kernels are tested.

    python3 make_model.py <file> [--beta B] [--alpha0 A]
writes a tomography file: tag_mat 0, columns rho vp alpha0 beta (tag_att 0), or with
--alpha0 a power-law fluid, tag_att 1, columns rho vp Qk alpha0 beta (Qk unused).
"""
import argparse
import numpy as np

SRC = np.array([0.0, 0.0, -67.15])
R_IN, R_OUT = 5.0, 11.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--beta", type=float, default=3.5)
    ap.add_argument("--alpha0", type=float, default=None)
    a = ap.parse_args()
    out, beta0 = a.out, a.beta
    x = np.linspace(-50, 50, 51)
    y = np.linspace(-50, 50, 51)
    z = np.linspace(-100, 0, 51)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")      # ix fastest when flattened
    r = np.sqrt((X - SRC[0]) ** 2 + (Y - SRC[1]) ** 2 + (Z - SRC[2]) ** 2)
    s = np.clip((r - R_IN) / (R_OUT - R_IN), 0.0, 1.0)
    beta = beta0 * s * s * (3.0 - 2.0 * s)
    att = a.alpha0 is not None
    with open(out, "w") as f:
        f.write(f"-50 50 -50 50 -100 0\n51 51 51\n0 {1 if att else 0}\n")
        cols = [X.ravel(), Y.ravel(), Z.ravel(), np.full(X.size, 1.03), np.full(X.size, 1.5)]
        if att:
            cols.append(np.full(X.size, 9999.0))           # Qk, not used by the power law
        cols += [np.full(X.size, a.alpha0 if att else 0.0), beta.ravel()]
        rows = np.column_stack(cols)
        np.savetxt(f, rows, fmt="%.6g")


if __name__ == "__main__":
    main()
