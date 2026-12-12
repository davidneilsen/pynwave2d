#!/usr/bin/env python3
"""
Test 1: flat space (M = 0) stays flat to round-off.

Runs 200 RK4 steps on the level-0 c2 grid with E4 + KO6 (and optionally a
compact operator) for conformal_var = chi and dchi, both Gamma-driver
variants, and reports max |u - u_flat| over all fields.

Usage:  python tests/test_flat.py
"""
import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_here, "..")))
from solver import setup  # noqa: E402
from nwave import RK4  # noqa: E402


def run(cv, driver, d1="E4", d2="E4", nsteps=200):
    p = {"Nx": 3000, "Xmin": -120.0, "Xmax": 120.0, "level": 0, "NGhost": 3, "cfl": 0.1,
         "Nt": nsteps, "D1": d1, "D2": d2, "BHMask": False, "Mass": 0.0,
         "collapsed_lapse": True, "initial_data": "Puncture",
         "conformal_var": cv, "gamma_driver": driver,
         "filters": [{"type": "KO6", "apply": "Rhs", "sigma": 0.1, "filter_boundary": False}],
         "lapse": {"type": "1+log", "k": 2.0}, "shift_damping": {"type": "constant", "eta": 2.0}}
    g, e = setup(p)
    flat = [np.full_like(e.u[0], v) for v in e.u_inf]
    rk = RK4(e, g)
    dt = 0.1 * g.dx[0]
    for _ in range(nsteps):
        rk.step(e, g, dt)
    dev = max(np.max(np.abs(u - f)) for u, f in zip(e.u, flat))
    e.cal_constraints(e.u, g)
    cmax = max(np.max(np.abs(c)) for c in e.C)
    return dev, cmax


if __name__ == "__main__":
    ok = True
    for d1, d2 in (("E4", "E4"), ("C4_1", "2C4_1")):
        for cv in ("chi", "dchi"):
            for drv in ("covariant", "brown"):
                dev, cmax = run(cv, drv, d1, d2)
                good = dev < 1e-13 and cmax < 1e-12
                ok &= good
                print(f"{d1:5s} {cv:5s} {drv:9s}: max|u - flat| = {dev:.3e}, "
                      f"max|C| = {cmax:.3e}  {'OK' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
