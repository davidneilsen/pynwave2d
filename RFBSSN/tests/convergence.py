#!/usr/bin/env python3
"""
Self-convergence of RFBSSN puncture runs (three levels, h, h/2, h/4).

Cell-centred grids are not nested: every level-L point lies midway between
two level-(L+1) points, so finer data are brought to the coarse points by
6-point midpoint Lagrange interpolation (weights (3,-25,150,150,-25,3)/256,
6th order).  Q = ||u_h - u_h/2|| / ||u_h/2 - u_h/4|| (rms over the window);
Q = 16 for 4th order.  Constraint norms: ratio ||C_h|| / ||C_h/2||.

Usage: python tests/convergence.py runs/conv/E4 --time 20 [--rmin 5 --rmax 50]
       (runs/conv/E4 -> runs/conv/E4_0, _1, _2)
"""
import argparse
import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(_here, "..", "..", "bssn")))
from window_norms import read_curve  # noqa: E402  (bssn/, reused)

W = np.array([3, -25, 150, 150, -25, 3]) / 256.0


def to_coarse(xf, uf, xc):
    """Values of fine data at coarse points (each a fine midpoint)."""
    hf = xf[1] - xf[0]
    j = np.rint((xc - xf[0]) / hf - 0.5).astype(int)   # xc between xf[j], xf[j+1]
    assert np.allclose(xf[j] + hf / 2, xc, atol=1e-9 * hf)
    out = np.zeros_like(xc)
    for k, w in enumerate(W):
        out += w * uf[j - 2 + k]
    return out


def load(run, level, time, names, cadence):
    step = int(round(time * cadence * (1 << level)))
    fn = f"{run}_{level}/bssn_{step:04d}.curve"
    t, d = read_curve(fn, set(names))
    return t, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--time", type=float, default=20.0)
    ap.add_argument("--rmin", type=float, default=5.0)
    ap.add_argument("--rmax", type=float, default=50.0)
    ap.add_argument("--levels", type=int, nargs=3, default=[0, 1, 2])
    ap.add_argument("--steps-per-M", type=float, default=125.0, help="level-0 steps per unit time")
    args = ap.parse_args()
    fields = ["chi", "dchi", "ha", "hb", "Aa", "K", "Lam", "alpha", "beta", "B"]
    cons = ["ham", "mom", "gamcom"]
    data = [load(args.run, L, args.time, fields + cons, args.steps_per_M) for L in args.levels]
    print(f"times: {[round(d[0], 6) for d in data]}  window {args.rmin} < |r| < {args.rmax}")
    xc = data[0][1]["alpha"][0]
    sel = (np.abs(xc) > args.rmin) & (np.abs(xc) < args.rmax)
    for f in fields:
        if f not in data[0][1]:
            continue
        u0 = data[0][1][f][1]
        u1 = to_coarse(data[1][1][f][0], data[1][1][f][1], xc[sel])
        u2 = to_coarse(data[2][1][f][0], data[2][1][f][1], xc[sel])
        e01 = np.sqrt(np.mean((u0[sel] - u1) ** 2))
        e12 = np.sqrt(np.mean((u1 - u2) ** 2))
        print(f"  {f:6s} |u_h - u_h/2| = {e01:.3e}  |u_h/2 - u_h/4| = {e12:.3e}  "
              f"Q = {e01 / e12:6.2f}  (order {np.log2(e01 / e12):.2f})")
    for c in cons:
        n = []
        for L, d in zip(args.levels, data):
            x, v = d[1][c]
            s = (np.abs(x) > args.rmin) & (np.abs(x) < args.rmax)
            n.append(np.sqrt(np.mean(v[s] ** 2)))
        print(f"  {c:6s} rms = " + ", ".join(f"{v:.3e}" for v in n)
              + "  ratios " + ", ".join(f"{n[i] / n[i + 1]:.2f}" for i in range(2)))


if __name__ == "__main__":
    main()
