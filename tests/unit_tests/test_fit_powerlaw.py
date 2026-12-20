"""Tests of tools/wsem/attenuation/fit_powerlaw.py: python3 tests/unit_tests/test_fit_powerlaw.py -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "wsem" / "attenuation"))
import fit_powerlaw as pl  # noqa: E402


def fit_at(y):
    return pl.fit_normalized(2, 40, 10, y, 6, 0, 1, 200)


class CalibrationTests(unittest.TestCase):
    def test_six_pole_example(self):
        fit = fit_at(1.5)
        chk = pl.check(fit, 8e-4, 1500)
        r = chk["restore"]
        self.assertAlmostEqual(r["gamma"], 0.9613732442, places=8)
        self.assertAlmostEqual(r["relaxed"], 1.0476132300, places=8)
        self.assertAlmostEqual(r["sum_a"], 0.4679194408, places=8)
        self.assertAlmostEqual(chk["err_alpha_max"], 0.03061618, places=7)
        self.assertAlmostEqual(chk["err_alpha_rms"], 0.01205146, places=7)
        self.assertAlmostEqual(chk["err_cp_max"], 0.00035325, places=7)
        np.testing.assert_allclose(r["a"], r["gamma"] * chk["eps0"] * fit["a0"])
        np.testing.assert_allclose(r["dfactor"], r["relaxed"] * r["a"] * fit["w_sls"])
        self.assertAlmostEqual(r["scale"], r["relaxed"] * (1 - r["sum_a"]))

    def test_center_and_normalization(self):
        for y in (0.8, 1 - 1e-8, 1, 1 + 1e-8, 1.5, 2):
            fit = fit_at(y)
            chk = pl.check(fit, 2e-4, 1500)
            self.assertLess(chk["err_wc"], 1e-14)
            # The calibrated model depends only on relative normalized strengths.
            other = pl.restore(dict(fit, a0=10 * fit["a0"]), chk["eps0"])
            np.testing.assert_allclose(other["dfactor"], chk["restore"]["dfactor"])
            self.assertAlmostEqual(other["scale"], chk["restore"]["scale"])

    def test_zero_loss_and_passivity(self):
        fit = fit_at(1.5)
        r = pl.check(fit, 0, 1500)["restore"]
        self.assertIsNone(r["gamma"])
        self.assertEqual(r["relaxed"], 1)
        self.assertEqual(r["scale"], 1)
        np.testing.assert_array_equal(r["dfactor"], 0)
        with self.assertRaisesRegex(ValueError, "nonpassive"):
            pl.restore(fit, 0.1)
        with self.assertRaisesRegex(ValueError, "B > 0"):
            pl.restore(dict(fit, a0=np.zeros(6)), 0.01)

    def test_largest_eps0_is_the_passivity_limit(self):
        for y in (0.5, 1, 1.1, 1.5, 2):
            fit = fit_at(y)
            e = pl.largest_eps0(fit)
            self.assertGreater(pl.restore(fit, e * (1 - 1e-9))["scale"], 0)
            with self.assertRaises(ValueError):
                pl.restore(fit, e * (1 + 1e-9))

    def test_adjoint_material_chain_rule(self):
        # Same fixed-pole table and interpolation in the forward and adjoint maps.
        grid = np.linspace(0.75, 1.75, 41)
        table = PchipInterpolator(grid, [fit_at(y)["a0"] for y in grid])
        fit = fit_at(1.5)
        wc, w0 = fit["wc"], fit["w0"]
        h = 1j * wc / (fit["w_sls"] + 1j * wc)
        rho, c0 = 1000., 1500.
        k0 = rho * c0**2
        I0, Il, Ib, Ir = k0, np.linspace(-0.3, 1.2, 6)*k0, 0.2*k0**2, 0.7*rho

        def interaction(k, density, alpha, y, beta):
            # Solve (20) independently for kappa_R^-1 and kappa_R^-1 gamma eps0.
            target = pl.kappa_pl_inv(wc, y, alpha, np.sqrt(k/density), w0, density)
            b = table(y) @ h
            r, u = np.linalg.solve([[1., -b.real], [0., -b.imag]],
                                   [target.real, target.imag])
            weights = u * table(y)
            return (-(r - weights.sum()) * I0 - Il @ weights
                    - Ir/density + Ib*beta/k**2)

        for y in (0.97, 1, 1 + 1e-8, 1.321, 1.5):
            for alpha, beta in [(8e-4, 3.5), (0., 0.)]:
                local = dict(fit, y0=y, a0=table(y))
                kernels = pl.model_kernels(local, alpha, c0, rho, beta,
                                           table.derivative()(y), I0, Il, Ib, Ir)
                base = np.array([k0, rho, alpha, y, beta])
                for i, key in enumerate(("log_kappa0", "log_rho", "log_alpha0", "y0", "log_beta")):
                    with self.subTest(y=y, alpha=alpha, param=key):
                        step = 1e-7 if key == "y0" else 1e-5
                        plus, minus = base.copy(), base.copy()
                        if key == "y0":
                            plus[i] += step
                            minus[i] -= step
                        else:
                            plus[i] *= np.exp(step)
                            minus[i] *= np.exp(-step)
                        fd = (interaction(*plus) - interaction(*minus)) / (2*step)
                        np.testing.assert_allclose(kernels[key], fd, rtol=1e-6, atol=1e-8)
                if alpha == 0.:
                    step = 1e-7
                    def loss(a):
                        return interaction(k0, rho, a, y, beta)
                    fd = (-3*loss(0) + 4*loss(step) - loss(2*step)) / (2*step)
                    self.assertNotEqual(kernels["alpha0"], 0)
                    np.testing.assert_allclose(kernels["alpha0"], fd, rtol=1e-7)
                    self.assertEqual(kernels["y0"], 0)
                    self.assertAlmostEqual(kernels["beta"], 0.2)


if __name__ == "__main__":
    unittest.main()
