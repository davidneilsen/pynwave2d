"""Sommerfeld-only derivatives agree bitwise with full-grid derivatives."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(os.environ.get("BSSN_TEST_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT / "bssn"), str(ROOT)]
import bssneqs as b
import bssnutils as butil
from nwave import Grid1D, BCType, RK4, FilterApply

KO = {"type": "KO6", "apply": "Rhs", "sigma": 0.5, "filter_boundary": False}


def setup(ext=True, bc="Sommerfeld", tail=True, deriv="E642", ng=3, filtered=False):
    p = {"D1": deriv, "D2": deriv, "BHMask": False, "Mass": 1.0,
         "collapsed_lapse": True, "initial_data": "Puncture",
         "filters": [KO], "Nx": 161, "NGhost": ng,
         "Xmin": -8.0 if ext else 0.0, "Xmax": 8.0}
    g = Grid1D(p, cell_centered=True)
    d1, d2 = butil.init_derivative_operators(g.xi[0], p)
    g.set_D1(d1)
    g.set_D2(d2)
    filters = butil.init_filter(g.xi[0], p)
    if filtered:
        filters = list(filters) + [SimpleNamespace(
            apply_filter=FilterApply.APPLY_DERIVS, filter=lambda x: 0.9 * x,
            get_apply_filter=lambda: FilterApply.APPLY_DERIVS)]
    g.set_filter(filters)
    e = b.BSSN(g, 1.0, 2.0, ext, BCType.FUNCTION,
               outer_bc=b.BSSNOuterBCType(b.bssn_outer_bc_map[bc]),
               sommerfeld_tail=tail)
    e.initialize(g, p)
    r = g.xi[0]
    e.u[e.U_ARR][:] += 1e-4 * np.sin(r)
    e.u[e.U_SHIFT][:] += 1e-4 * np.sin(0.3 * r)
    return e, g


def reference(e, g):
    e._sommerfeld_grad = lambda grid, values: grid.D1.grad(values)


@pytest.mark.parametrize("ng", [2, 3, 4])
@pytest.mark.parametrize("ext", [False, True])
@pytest.mark.parametrize("tail", [False, True])
def test_derivative_matches_full_grid_where_used(ng, ext, tail):
    e, g = setup(ext=ext, tail=tail, ng=ng)
    rng = np.random.default_rng(7)
    n = len(g.xi[0])
    width = ng + int(tail)
    idx = list(range(n - width, n))
    if ext:
        idx = list(range(width)) + idx
    for scale in (1.0, 1e-12):
        u = scale * rng.normal(size=n)
        got = e._sommerfeld_grad(g, u)
        want = g.D1.grad(u)
        assert got[idx].tobytes() == want[idx].tobytes()
        unused = np.setdiff1d(np.arange(n), idx)
        assert np.all(got[unused] == 0.0)


@pytest.mark.parametrize("ext", [False, True])
@pytest.mark.parametrize("bc,tail", [
    ("Sommerfeld", False), ("Sommerfeld", True), ("Sponge", False), ("Sponge", True)])
@pytest.mark.parametrize("deriv,filtered", [
    ("E642", False), ("E642", True), ("JP6", False), ("JP6", True), ("E44", False)])
def test_each_rk_stage_and_evolution(ext, bc, tail, deriv, filtered):
    e, g = setup(ext, bc, tail, deriv, filtered=filtered)
    ref, gr = setup(ext, bc, tail, deriv, filtered=filtered)
    reference(ref, gr)

    used, used_ref = [], []
    for eq, grid, record in ((e, g, used), (ref, gr, used_ref)):
        fn = eq._sommerfeld_grad
        rhs = eq.rhs

        def counted(grid, values, fn=fn, record=record):
            record.append(1)
            return fn(grid, values)

        eq._sommerfeld_grad = counted
        stages = []

        def traced(dtu, u, grid, rhs=rhs, stages=stages):
            rhs(dtu, u, grid)
            stages.append(np.array(dtu))

        eq.rhs = traced
        eq._stages = stages

    rk, rr = RK4(e, g), RK4(ref, gr)
    for _ in range(3):
        rk.step(e, g, 0.25 * g.dx[0])
        rr.step(ref, gr, 0.25 * g.dx[0])

    assert len(e._stages) == 12
    for a, c in zip(e._stages, ref._stages):
        assert a.tobytes() == c.tobytes()
    assert np.array(e.u).tobytes() == np.array(ref.u).tobytes()
    if bc == "Sponge":
        expected = 0
    else:
        upwinded = g.D1.HAVE_ADVECTIVE_DERIV or e._advec_fn is not None
        expected = 12 * (3 if filtered or upwinded else 1)
    assert len(used) == len(used_ref) == expected


def test_centered_advection_reuses_existing_derivatives():
    e, g = setup(ext=True, tail=True)
    g.D1.HAVE_ADVECTIVE_DERIV = False
    e._advec_fn = None
    calls = []
    fn = e._sommerfeld_grad
    e._sommerfeld_grad = lambda grid, u: (calls.append(1), fn(grid, u))[1]
    e.rhs([np.zeros_like(x) for x in e.u], e.u, g)
    assert len(calls) == 1
