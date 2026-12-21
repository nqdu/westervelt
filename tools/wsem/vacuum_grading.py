"""Radial grading of the finite vacuum layer, shared by the whole-Earth mesh generators.

The reference gravity g is the lumped L2 projection of -grad(Phi) (Elasto_Gravity.pdf
Eq. 78): at a node of the free surface it averages the gradients of the elements on
both sides with their quadrature volumes as weights, so a vacuum element much thicker
than the element below the surface dominates the average, and the surface value of g,
and with it H in the top layer, has the error of the thick element. Making the first
vacuum element as thick as the top element of the body, and the others thicker by a
constant ratio, removes that error at the same number of elements: in a 1-D test on a
uniform sphere with 4 elements and a top layer of 0.05 R, the error of H_rr in that layer
falls from 1e-2 to 2e-5 of 4 pi G rho.
"""

from __future__ import annotations


def add_grading_argument(ap) -> None:
    ap.add_argument("--vacuum-grading", choices=("geometric", "equal"),
                    default="geometric",
                    help="radial spacing of the vacuum elements: geometric (default) "
                         "makes the first one as thick as the top element of the body "
                         "and the others thicker by a constant ratio, which the "
                         "projected reference gravity needs at the free surface; equal "
                         "is the spacing of earlier versions")


def vacuum_fractions(height: float, n: int, h_first: float, grading: str) -> list[float]:
    """n+1 fractions 0..1 of the radial nodes of a vacuum layer of thickness `height`.

    Equal elements are kept when they are already no thicker than `h_first`.
    """
    if n < 1:
        raise SystemExit("--vacuum-elements must be >= 1")
    if grading == "equal" or n * h_first >= height:
        return [m / n for m in range(n + 1)]
    # ratio q > 1 of h_first (1 + q + ... + q^(n-1)) = height, by bisection
    def total(q: float) -> float:
        return h_first * sum(q**m for m in range(n))
    if n == 1:
        return [0.0, 1.0]
    lo, hi = 1.0, 2.0
    while total(hi) < height:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if total(mid) < height:
            lo = mid
        else:
            hi = mid
    q = 0.5 * (lo + hi)
    frac, s = [0.0], 0.0
    for m in range(n - 1):
        s += h_first * q**m
        frac.append(s / height)
    return frac + [1.0]


def describe(fractions: list[float], height: float) -> str:
    """one line for the generators' output"""
    h = [(b - a) * height for a, b in zip(fractions[:-1], fractions[1:])]
    return (f"{len(h)} vacuum elements, {h[0]:.6g} thick at the surface to {h[-1]:.6g}"
            + (f" (ratio {h[1] / h[0]:.3f})" if len(h) > 1 else ""))
