"""Opt-in lapse positivity limiter (lapse_positivity).

Run: python -m unittest discover -s tests -p test_lapse_positivity.py -v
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
import gauges
from nwave import Grid1D, BCType, RK4

KO = [{'type': 'KO6', 'apply': 'Rhs', 'sigma': 0.5, 'filter_boundary': False}]


def setup(lp=False, ko=True, ko_gate=(), nx=161, xmax=8.0):
  p = {'D1': 'E642', 'D2': 'E642', 'BHMask': False, 'Mass': 1.0,
       'collapsed_lapse': True, 'initial_data': 'Puncture', 'Nx': nx,
       'NGhost': 3, 'Xmin': 0.0, 'Xmax': xmax, 'filters': KO if ko else []}
  g = Grid1D(p, cell_centered=True)
  r = g.xi[0]
  D1, D2 = butil.init_derivative_operators(r, p)
  g.set_D1(D1)
  g.set_D2(D2)
  g.set_filter(butil.init_filter(r, p))
  e = b.BSSN(g, 1.0, 2.0, False, BCType.FUNCTION, lapse_positivity=lp,
             ko_gate=ko_gate)
  e.initialize(g, p)
  e.positivity_tau = 0.1 * g.dx[0]
  return e, g


def spike(e, g):
  # The native failure: a one-cell lapse bump beside a collapsed (~0)
  # region, with a small outward shift.  KO6 and the upwind stencil both
  # push cells next to the bump below zero.
  ng = g.nghost
  a = e.u[e.U_ALPHA]
  a[:] = 1e-6
  a[ng + 1] = 0.02
  a[ng + 2] = 0.007
  e.u[e.U_SHIFT][:] = 0.01 * np.tanh(g.xi[0])
  e.apply_bcs(e.u, g)


def stage_min_alpha(e, g, n):
  seen = []
  orig = e.apply_bcs

  def spy(u, gg):
    seen.append(u[e.U_ALPHA][g.nghost:-g.nghost].min())
    orig(u, gg)
  e.apply_bcs = spy
  rk = RK4(e, g)
  for _ in range(n):
    rk.step(e, g, e.positivity_tau)
  e.apply_bcs = orig
  return min(seen)


class LapsePositivityTests(unittest.TestCase):
  def test_validation(self):
    g = setup()[1]
    with self.assertRaises(ValueError):
      b.BSSN(g, 1.0, 2.0, False, BCType.FUNCTION, lapse_positivity=1)
    with self.assertRaises(ValueError):
      b.BSSN(g, 1.0, 2.0, False, BCType.FUNCTION, lapse_positivity=True,
             lapse_gauge=gauges.LAPSE_GAUGES["telegrapher"]())
    e, g = setup(lp=True)
    e.positivity_tau = None
    with self.assertRaises(ValueError):
      RK4(e, g).step(e, g, 0.1 * g.dx[0])

  def test_no_crossing_rate_unchanged(self):
    # Smooth puncture data, nothing near zero: theta = 1 everywhere, so the
    # total alpha rate (RHS + KO) equals the unlimited one to round-off.
    rates = []
    for lp in (False, True):
      e, g = setup(lp=lp)
      e.u[e.U_SHIFT][:] = 0.01 * np.tanh(g.xi[0])
      dtu = [np.zeros_like(x) for x in e.u]
      e.rhs(dtu, e.u, g)
      ia = e.U_ALPHA
      rates.append(dtu[ia] + e.filter_rhs(ia, e.u[ia], g.Filter[0]))
    np.testing.assert_allclose(rates[1], rates[0], rtol=1e-12, atol=1e-14)

  def test_limit_kernel_guarantee(self):
    # a + tau (base + theta X) >= 0 for nonnegative a whenever base alone
    # keeps it nonnegative (the first-order part).
    rng = np.random.default_rng(1)
    n, tau = 200, 0.01
    for _ in range(20):
      a = rng.uniform(0, 1e-3, n)
      base = rng.uniform(-1, 1, n) * a / tau * 0.9
      xadv = rng.standard_normal(n)
      ko = rng.standard_normal(n)
      out = b._lapse_limit(a, base, xadv, ko, tau, 3)
      new = a + tau * (base + xadv + out)
      self.assertGreaterEqual(new[3:-3].min(), -1e-15)

  def test_keeps_alpha_nonnegative(self):
    for ko, gate in ((True, ()), (True, ("chi", "alpha")), (False, ())):
      mins = {}
      for lp in (False, True):
        e, g = setup(lp=lp, ko=ko, ko_gate=gate)
        spike(e, g)
        mins[lp] = stage_min_alpha(e, g, 20)
      self.assertLess(mins[False], 0.0, (ko, gate))
      self.assertGreaterEqual(mins[True], -1e-15, (ko, gate))


if __name__ == "__main__":
  unittest.main()
