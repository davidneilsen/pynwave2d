"""det(gtilde) diagnostics (pop_det_stats): output only, and what they measure.

Run: python -m unittest discover -s tests -p test_det_diagnostics.py -v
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

KO = [{'type': 'KO6', 'apply': 'Rhs', 'sigma': 0.5, 'filter_boundary': False}]


def setup(ext=False, ko=True, log_ko=False, enforce_det=True, nx=161, xmax=8.0,
          det_diagnostics=True):
  p = {'D1': 'E642', 'D2': 'E642', 'BHMask': False, 'Mass': 1.0,
       'collapsed_lapse': True, 'initial_data': 'Puncture',
       'filters': KO if ko else [], 'Nx': nx, 'NGhost': 3,
       'Xmin': -xmax if ext else 0.0, 'Xmax': xmax}
  g = Grid1D(p, cell_centered=True)
  r = g.xi[0]
  D1, D2 = butil.init_derivative_operators(r, p)
  g.set_D1(D1)
  g.set_D2(D2)
  g.set_filter(butil.init_filter(r, p))
  e = b.BSSN(g, 1.0, 2.0, ext, BCType.FUNCTION,
             enforce_det=enforce_det, log_ko=log_ko)
  p["det_diagnostics"] = det_diagnostics
  e.initialize(g, p)
  return e, g


def perturb_unit_det(e, g, seed=3):
  # Puncture data is conformally flat (g_rr = 1, g_tt = r^2), which KO6
  # annihilates; give the metric a det = 1 grid-scale perturbation.
  r = g.xi[0]
  a = 1.0 + 0.1 * np.random.default_rng(seed).uniform(-1, 1, r.size)
  e.u[e.U_GRR][:] = a
  e.u[e.U_GTT][:] = r * r / np.sqrt(a)


def evolve(e, g, n, dt=None):
  rk = RK4(e, g)
  dt = 0.1 * g.dx[0] if dt is None else dt
  for _ in range(n):
    rk.step(e, g, dt)


class DetDiagnosticsTests(unittest.TestCase):
  def test_output_only(self):
    # Recording must not change the evolution, bitwise.
    on, g1 = setup()
    off, g2 = setup()
    off._record_det_stats = lambda u, g: None
    evolve(on, g1, 30)
    evolve(off, g2, 30)
    for a, c in zip(on.u, off.u):
      np.testing.assert_array_equal(a, c)

  def test_disabled_skips_recording_and_keeps_projection(self):
    for ext in (False, True):
      for enforce in (False, True):
        with self.subTest(ext=ext, enforce_det=enforce):
          on, g1 = setup(ext=ext, enforce_det=enforce)
          off, g2 = setup(ext=ext, enforce_det=enforce, det_diagnostics=False)
          perturb_unit_det(on, g1)
          perturb_unit_det(off, g2)
          evolve(on, g1, 5)
          evolve(off, g2, 5)
          for a, c in zip(on.u, off.u):
            self.assertEqual(a.tobytes(), c.tobytes())
          self.assertTrue(np.isfinite(on.pop_det_stats()["det_rate"]))
          self.assertTrue(all(np.isnan(v) for v in off.pop_det_stats().values()))
          self.assertFalse(off._det_rate_fresh)
          np.testing.assert_array_equal(off._det_rate_rhs, 0.0)
          np.testing.assert_array_equal(off._det_rate_ko, 0.0)
          default = b.BSSN(g2, 1.0, 2.0, ext, BCType.FUNCTION)
          self.assertFalse(default.det_diagnostics)
          self.assertTrue(default.enforce_det)

  def test_solver_columns(self):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_constraint_diagnostics import CONFIG, RUN
    import csv, subprocess, tempfile
    for option in ("", "det_diagnostics=false\n", "det_diagnostics=true\n"):
      with self.subTest(option=option), tempfile.TemporaryDirectory() as d:
        par = Path(d) / "params.toml"
        par.write_text(CONFIG + option + f'output_dir="{d}/out"\n')
        p = subprocess.run([sys.executable, "-c", RUN, str(ROOT), str(par)],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        with (Path(d) / "out_0/bssn_constraints.dat").open() as f:
          rows = list(csv.DictReader(f))
        present = [k for k in b.BSSN.DET_STAT_KEYS if k in rows[0]]
        if option == "det_diagnostics=true\n":
          self.assertEqual(present, list(b.BSSN.DET_STAT_KEYS))
          self.assertTrue(np.isfinite(float(rows[-1]["det_rate"])))
        else:
          self.assertEqual(present, [])

  def test_keys_and_reset(self):
    e, g = setup()
    evolve(e, g, 3)
    st = e.pop_det_stats()
    self.assertEqual(tuple(st), b.BSSN.DET_STAT_KEYS)
    self.assertTrue(all(np.isfinite(v) for v in st.values()))
    self.assertTrue(all(np.isnan(v) for v in e.pop_det_stats().values()))

  def test_rhs_rate_vanishes_without_shift(self):
    # Lagrangian system: d ln det/dt from the RHS is pure advection error,
    # so with beta = 0 (initial puncture data) and no KO it is round-off.
    for ext in (False, True):
      e, g = setup(ext=ext, ko=False)
      self.assertTrue(np.all(e.u[e.U_SHIFT] == 0.0))
      evolve(e, g, 1, dt=1e-12)  # first stage sees the initial state
      st = e.pop_det_stats()
      self.assertLess(st["det_rate"], 1e-10)
      self.assertEqual(st["det_rate_ko"], 0.0)

  def test_ko_rate_matches_filter_term(self):
    # det_rate_ko is max |K_rr/g_rr + 2 K_tt/g_tt| of the KO term.
    e, g = setup()
    perturb_unit_det(e, g)
    ng = g.nghost
    fx = g.Filter[0]
    a, q = e.u[e.U_GRR].copy(), e.u[e.U_GTT].copy()
    want = np.max(np.abs(fx.filter(a) / a + 2 * fx.filter(q) / q)[ng:-ng])
    evolve(e, g, 1, dt=1e-12)
    st = e.pop_det_stats()
    self.assertGreater(want, 1e-6)
    np.testing.assert_allclose(st["det_rate_ko"], want, rtol=1e-6)

  def test_log_ko_is_det_neutral_on_unit_det(self):
    std, _ = setup()
    lk, g = setup(log_ko=True)
    for e in (std, lk):
      perturb_unit_det(e, g)
      evolve(e, g, 1, dt=1e-12)
    ko_std = std.pop_det_stats()["det_rate_ko"]
    ko_log = lk.pop_det_stats()["det_rate_ko"]
    self.assertGreater(ko_std, 1e-3)
    self.assertLess(ko_log, 1e-10 * ko_std)

  def test_records_pre_rescale_det(self):
    e, g = setup()
    e.pop_det_stats()
    i = g.nghost + 10
    e.u[e.U_GRR][i] *= 1.01
    e.apply_bcs(e.u, g)
    st = e.pop_det_stats()
    self.assertAlmostEqual(st["det_corr"], np.log(1.01), places=12)
    self.assertAlmostEqual(st["det_dev"], 0.01, places=12)
    self.assertLess(abs(st["det_min"] - 1.0), 1e-12)
    # and the rescale then restored det = 1
    e.apply_bcs(e.u, g)
    self.assertLess(e.pop_det_stats()["det_corr"], 1e-13)


if __name__ == "__main__":
  unittest.main()
