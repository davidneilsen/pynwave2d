#!/usr/bin/env python3
"""
Hamiltonian constraint at t = 0 for the Schwarzschild puncture (M = 1) on
the c2 grid ([-120, 120], Nx = 3000 * 2^level + 1, cell centred), E4
operators: bssn/ (Brown variables) vs RFBSSN (conformal_var = chi, dchi).

Reports the fixed-window rms over 5 < |r| < 50 (as bssn/window_norms.py:
sqrt(mean(C^2)) over the window points) and the rms of every term of H
in that window, so one can see which term sets the round-off floor.

Usage:  python tests/ham_floor_t0.py [--levels 1 2 3] [--d1 E4 --d2 E4]
"""
import argparse
import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_here, "..")))
sys.path.append(os.path.abspath(os.path.join(_here, "..", "..")))
sys.path.append(os.path.abspath(os.path.join(_here, "..", "..", "bssn")))

from nwave import *  # noqa: E402,F403
import bssnutils as butil  # noqa: E402
import bssneqs  # noqa: E402
import gauges  # noqa: E402
from solver import setup  # noqa: E402

R_IN, R_OUT = 5.0, 50.0


def base_params(level, d1, d2):
    return {"Nx": 3000, "Xmin": -120.0, "Xmax": 120.0, "level": level, "NGhost": 3,
            "cfl": 0.1, "Nt": 1, "D1": d1, "D2": d2, "BHMask": False,
            "Mass": 1.0, "collapsed_lapse": True, "initial_data": "Puncture",
            "filters": [{"type": "KO6", "apply": "Rhs", "sigma": 0.1, "filter_boundary": False}],
            "lapse": {"type": "1+log", "k": 2.0}, "shift_damping": {"type": "constant", "eta": 2.0}}


def rms(c, sel):
    return float(np.sqrt(np.mean(c[sel] ** 2)))


def bssn_ham(level, d1, d2):
    p = base_params(level, d1, d2)
    p["Nx"] = (1 << level) * 3000 + 1
    g = Grid1D(p, cell_centered=True)
    r = g.xi[0]
    D1, D2 = butil.init_derivative_operators(r, p)
    g.set_D1(D1)
    g.set_D2(D2)
    lg, sd = gauges.build_gauges(p)
    e = bssneqs.BSSN(g, 1.0, sd, True, BCType.FUNCTION, bssneqs.GBSSNSystem(1, 1, 1),
                     lapse_gauge=lg)
    e.initialize(g, p)
    e.cal_constraints(e.u, g)
    chi, grr, gtt = e.u[0], e.u[1], e.u[2]
    dc, d2c = D1.grad(chi), D2.grad(chi)
    dgrr, dgtt, d2gtt = D1.grad(grr), D1.grad(gtt), D2.grad(gtt)
    terms = {
        "-5/2 chi'^2/(grr chi)": -2.5 * dc**2 / (grr * chi),
        "2 chi''/grr": 2 * d2c / grr,
        "2 chi/gtt": 2 * chi / gtt,
        "-2 chi gtt''/(grr gtt)": -2 * chi * d2gtt / (grr * gtt),
        "2 chi' gtt'/(grr gtt)": 2 * dc * dgtt / (grr * gtt),
        "chi grr' gtt'/(grr^2 gtt)": chi * dgrr * dgtt / (grr**2 * gtt),
        "-chi' grr'/grr^2": -dc * dgrr / grr**2,
        "chi gtt'^2/(2 grr gtt^2)": chi * dgtt**2 / (2 * grr * gtt**2),
    }
    return r, e.C[0].copy(), terms


def rf_ham(level, d1, d2, conformal_var):
    p = base_params(level, d1, d2)
    p["conformal_var"] = conformal_var
    g, e = setup(p)
    e.cal_constraints(e.u, g)
    return g.xi[0], e.C[0].copy(), e.ham_terms(e.u, g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--d1", default="E4")
    ap.add_argument("--d2", default="E4")
    args = ap.parse_args()
    summary = []
    for level in args.levels:
        h = 240.0 / (3000 * (1 << level))
        print(f"\n===== level {level}, h = {h:g} =====")
        for label, fn in (("bssn", lambda: bssn_ham(level, args.d1, args.d2)),
                          ("RFBSSN chi", lambda: rf_ham(level, args.d1, args.d2, "chi")),
                          ("RFBSSN dchi", lambda: rf_ham(level, args.d1, args.d2, "dchi"))):
            r, H, terms = fn()
            sel = (np.abs(r) > R_IN) & (np.abs(r) < R_OUT)
            near = (np.abs(r) > 0.5) & (np.abs(r) < 2.0)
            hw = rms(H, sel)
            print(f"-- {label}: Ham rms(5<|r|<50) = {hw:.3e}   rms(0.5<|r|<2) = {rms(H, near):.3e}")
            for k, v in terms.items():
                print(f"     {k:28s} rms = {rms(v, sel):.3e}")
            summary.append((h, label, hw, rms(H, near)))
    print("\nSummary: h, code, Ham rms 5<|r|<50, Ham rms 0.5<|r|<2")
    for row in summary:
        print(f"  {row[0]:<6g} {row[1]:12s} {row[2]:.3e}  {row[3]:.3e}")


if __name__ == "__main__":
    main()
