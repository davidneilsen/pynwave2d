"""Opt-in alternation-gated KO6 (ko_gate).

Run: python -m unittest discover -s tests -p test_ko_gate.py -v
"""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(os.environ.get("BSSN_TEST_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT / 'bssn'), str(ROOT)]
import bssneqs as b
import bssnutils as butil
from nwave import Grid1D, BCType, RK4


def setup(ko_gate=(), log_ko=False, ftype='KO6', nx=161, xmax=8.0):
  p = {'D1': 'E642', 'D2': 'E642', 'BHMask': False, 'Mass': 1.0,
       'collapsed_lapse': True, 'initial_data': 'Puncture', 'Nx': nx,
       'NGhost': 3, 'Xmin': 0.0, 'Xmax': xmax,
       'filters': [{'type': ftype, 'apply': 'Rhs', 'sigma': 0.5,
                    'filter_boundary': False}]}
  g = Grid1D(p, cell_centered=True)
  r = g.xi[0]
  D1, D2 = butil.init_derivative_operators(r, p)
  g.set_D1(D1)
  g.set_D2(D2)
  g.set_filter(butil.init_filter(r, p))
  e = b.BSSN(g, 1.0, 2.0, False, BCType.FUNCTION, log_ko=log_ko,
             ko_gate=ko_gate)
  e.initialize(g, p)
  return e, g


def gated(e, g, u, i):
  return e.filter_rhs(i, u, g.Filter[0])


class KOGateTests(unittest.TestCase):
  def test_default_is_plain_filter(self):
    e, g = setup()
    fx = g.Filter[0]
    for i, ui in enumerate(e.u):
      np.testing.assert_array_equal(e.filter_rhs(i, ui, fx), fx.filter(ui))

  def test_validation(self):
    g = setup()[1]
    for bad in ("chi", ["chi", "nope"], [1]):
      with self.assertRaises(ValueError):
        b.BSSN(g, 1.0, 2.0, False, BCType.FUNCTION, ko_gate=bad)
    with self.assertRaises(ValueError):
      b.BSSN(g, 1.0, 2.0, False, BCType.FUNCTION, log_ko=True, ko_gate=["grr"])
    e, g8 = setup(ko_gate=["chi"], ftype='KO8')
    with self.assertRaises(ValueError):
      gated(e, g8, e.u[e.U_CHI], e.U_CHI)

  def test_ungated_fields_unchanged(self):
    e, g = setup(ko_gate=["chi", "alpha"])
    fx = g.Filter[0]
    for i, ui in enumerate(e.u):
      if i not in (e.U_CHI, e.U_ALPHA):
        np.testing.assert_array_equal(e.filter_rhs(i, ui, fx), fx.filter(ui))

  def test_power_laws_not_dissipated(self):
    # |x - x0|^p on a line, any sub-cell offset and asymmetric amplitudes:
    # KO6 kicks, the gate gives (round-off) zero.
    e, g = setup(ko_gate=["chi"])
    fx = g.Filter[0]
    h = fx.dx
    x = (np.arange(-40, 41)) * h
    for p in (1.0, 1.09, 2.0, 3.0, 4.0, 6.0):
      for x0 in (0.0, 0.1, 0.25, 0.5):
        d = x - x0 * h
        u = np.where(d < 0, 1.0, 3.0) * np.abs(d) ** p
        ko = np.max(np.abs(fx.filter(u)[3:-3]))
        gt = np.max(np.abs(gated(e, g, u, e.U_CHI)[3:-3]))
        self.assertLess(gt, 1e-12 * max(ko, 1e-300) + 1e-300, (p, x0))

  def test_nyquist_is_full_ko6(self):
    e, g = setup(ko_gate=["chi"])
    fx = g.Filter[0]
    u = 1.0 + 1e-3 * (-1.0) ** np.arange(e.u[0].size)
    np.testing.assert_allclose(gated(e, g, u, e.U_CHI)[6:-6],
                               fx.filter(u)[6:-6], rtol=1e-12)

  def test_frozen_operator_dissipative(self):
    # u . D(u) <= 0 for rough data (the gated operator is -c d3^T W d3).
    e, g = setup(ko_gate=["chi"])
    rng = np.random.default_rng(5)
    for _ in range(20):
      u = rng.standard_normal(e.u[0].size)
      self.assertLessEqual(u @ gated(e, g, u, e.U_CHI), 1e-12)

  def test_keeps_chi_positive_where_ko6_fails(self):
    # Puncture evolution, h = .05: standard KO6 drives chi < 0 within a few
    # steps at the first cell; gating chi and alpha keeps every stage >= 0.
    mins = {}
    for gate in ((), ("chi", "alpha")):
      e, g = setup(ko_gate=gate)
      seen = []
      orig = e.apply_bcs

      def spy(u, gg, orig=orig, seen=seen, e=e):
        seen.append(u[e.U_CHI][3:-3].min())
        orig(u, gg)
      e.apply_bcs = spy
      rk = RK4(e, g)
      for _ in range(40):
        rk.step(e, g, 0.1 * g.dx[0])
      mins[gate] = min(seen)
    self.assertLess(mins[()], 0.0)
    self.assertGreater(mins[("chi", "alpha")], 0.0)


if __name__ == "__main__":
  unittest.main()
