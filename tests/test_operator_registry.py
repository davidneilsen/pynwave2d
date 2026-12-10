"""
The data-driven compact-operator registry (nwave/data/operator_coeffs.json).

Run from the repository root:  python -m pytest tests/test_operator_registry.py
Full per-operator convergence study:  python tests/verify_operators.py
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "bssn")]

import bssnutils
from nwave.cd import (
    COMPACT_OPERATOR_REGISTRY,
    NCompactDerivative,
    build_derivative,
    derivative_order,
    registry_handle,
)
from nwave.types import CFDSolve, DerivType

REG = {1: "first_order", 2: "second_order"}


def handles():
    for order, reg in REG.items():
        for key in COMPACT_OPERATOR_REGISTRY[reg]:
            yield order, (reg, key)


def exact(x, order):
    f = np.sin(3 * x + 0.2)
    return f, (3 * np.cos(3 * x + 0.2) if order == 1 else -9 * f)


class RegistryTests(unittest.TestCase):
    def test_registry_is_loaded(self):
        self.assertEqual(len(COMPACT_OPERATOR_REGISTRY["first_order"]), 251)
        self.assertEqual(len(COMPACT_OPERATOR_REGISTRY["second_order"]), 207)

    def test_every_operator_builds_in_banded_storage(self):
        # build_derivative raises if any coefficient falls outside the bands.
        x = np.linspace(-1.0, 1.0, 40)
        for order, h in handles():
            with self.subTest(handle=h):
                self.assertEqual(derivative_order(h), order)
                d = NCompactDerivative.deriv(x, h, CFDSolve.LUSOLVE)
                self.assertTrue(np.all(np.isfinite(d.grad(np.cos(x)))))

    def test_banded_solve_matches_dense_solve(self):
        x = np.linspace(-1.0, 1.0, 61)
        f = np.exp(0.3 * x) + np.sin(4 * x)
        for name, order in (("BYU_A6_1ST_R065_OP15", 1), ("C6_4", 1),
                            ("2C6_1", 2), ("BYU_C6_2nd_r_060_Op2", 2)):
            h = registry_handle(name, order)
            for method in (CFDSolve.LUSOLVE, CFDSolve.SCIPY):
                d = NCompactDerivative.deriv(x, h, method)
                P = np.zeros((len(x), len(x)))
                kl, ku = d.Pbands
                for i in range(len(x)):
                    for j in range(max(0, i - kl), min(len(x), i + ku + 1)):
                        P[i, j] = d.P[ku + i - j, j]
                dense = np.linalg.solve(P, d.get_Q() @ f) * d.denom
                with self.subTest(name=name, method=method):
                    np.testing.assert_allclose(d.grad(f), dense, rtol=1e-10, atol=1e-10)

    def test_sixth_order_interior_convergence(self):
        for name, order in (("BYU_A6_1ST_R065_OP15", 1), ("JTP6", 2)):
            h = registry_handle(name, order)
            errs = []
            for n in (41, 81, 161):
                x = np.linspace(-1.0, 1.0, n)
                f, df = exact(x, order)
                e = np.abs(NCompactDerivative.deriv(x, h, CFDSolve.LUSOLVE).grad(f) - df)
                errs.append(e[np.abs(x) < 0.5].max())
            rates = np.log2(np.divide(errs[:-1], errs[1:]))
            with self.subTest(name=name):
                self.assertTrue(np.all(rates > 5.5), rates)

    def test_hand_written_names_win_and_others_fall_back(self):
        self.assertIs(bssnutils.get_d1_type("JP6"), DerivType.D1_JP6)
        self.assertIs(bssnutils.get_d1_type("C6_4"), DerivType.D1_C6_4)
        self.assertIs(bssnutils.get_d2_type("2C6_1"), DerivType.D2_2C6_1)
        self.assertEqual(bssnutils.get_d1_type("BYU_A6_1ST_R065_OP15"),
                         ("first_order", "BYU_A6_1ST_R065_OP15"))
        self.assertEqual(bssnutils.get_d2_type("2A6_1"), ("second_order", "2A6_1"))
        with self.assertRaises(ValueError):
            bssnutils.get_d1_type("NOT_AN_OPERATOR")
        with self.assertRaises(ValueError):
            bssnutils.get_d1_type("2A6_1")  # second-order only

    def test_hand_written_twins_give_identical_derivatives(self):
        # The hand-written first derivatives store their bottom boundary rows
        # with the opposite sign in both P and Q (P parity -1, Q parity +1).
        # That is the same equation, so the derivatives agree exactly.
        x = np.linspace(-1.0, 1.0, 81)
        f = np.exp(0.3 * x) + np.sin(4 * x)
        for name, order, dtype in (("C6_4", 1, DerivType.D1_C6_4),
                                   ("C4_1", 1, DerivType.D1_C4_1),
                                   ("A4_3", 1, DerivType.D1_A4_3),
                                   ("2C6_1", 2, DerivType.D2_2C6_1),
                                   ("2C4_1", 2, DerivType.D2_2C4_1),
                                   ("2A_1", 2, DerivType.D2_2A_1)):
            reg = NCompactDerivative.deriv(x, registry_handle(name, order), CFDSolve.LUSOLVE)
            hand = NCompactDerivative.deriv(x, dtype, CFDSolve.LUSOLVE)
            with self.subTest(name=name):
                np.testing.assert_allclose(reg.grad(f), hand.grad(f), rtol=1e-12, atol=1e-12)

    def test_registry_operators_work_with_bhmask(self):
        x = np.linspace(-2.0, 2.0, 97)
        # BYUP6 has consistent boundary rows (see test_boundary_consistency).
        params = {"D1": ["BYUP6", "ME642"], "D2": ["BYUP6", "ME642"],
                  "BHMask": True, "BHMaskPos": 0.0, "BHMaskWidth": 0.05}
        D, DD = bssnutils.init_derivative_operators(x, params)
        np.testing.assert_allclose(D.grad(x), 1.0, rtol=0, atol=1e-10)
        np.testing.assert_allclose(DD.grad(x * x), 2.0, rtol=0, atol=1e-7)
        self.assertEqual(D.dtype, ("first_order", "BYUP6"))
        self.assertEqual(DD.dtype, ("second_order", "BYUP6"))

    def test_registry_operators_work_without_bhmask(self):
        x = np.linspace(-2.0, 2.0, 97)
        params = {"D1": ["BYUP6"], "D2": ["BYUP6"], "BHMask": False}
        D, DD = bssnutils.init_derivative_operators(x, params)
        np.testing.assert_allclose(D.grad(x), 1.0, rtol=0, atol=1e-10)
        np.testing.assert_allclose(DD.grad(x * x), 2.0, rtol=0, atol=1e-7)

    def test_boundary_consistency(self):
        # Many Dendro operators have slightly inconsistent boundary rows (as in
        # the C++ source): e.g. 2A6_1's first Q boundary row sums to 1.3e-9, not
        # 0, so its boundary error on x^2 grows under refinement instead of
        # staying at round-off.  BYUP6 is consistent.  Recorded here so that
        # regenerating operator_coeffs.json with fixed coefficients is noticed.
        def err(name, order, n):
            x = np.linspace(-1.0, 1.0, n)
            f, df = (x, 1.0) if order == 1 else (x * x, 2.0)
            d = NCompactDerivative.deriv(x, registry_handle(name, order), CFDSolve.LUSOLVE)
            return np.abs(d.grad(f) - df).max()
        self.assertLess(err("BYUP6", 1, 385), 1e-10)
        self.assertLess(err("JTP6", 2, 385), 1e-8)
        self.assertGreater(err("2A6_1", 2, 385), 1e-4)
        self.assertGreater(err("2A6_1", 2, 385), 4 * err("2A6_1", 2, 97))
        self.assertGreater(err("C6_4", 1, 385), 1e-6)


if __name__ == "__main__":
    unittest.main()
