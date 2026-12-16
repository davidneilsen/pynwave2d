#!/usr/bin/env python3
"""
Compare RFBSSN and bssn constraint norms at given times.

For each run prints, at each time,
  solver norms (bssn_constraints.dat: sqrt(sum dx C^2) over r_AH < |r| < 50),
  window rms (bssn/window_norms.py: ah window r_AH < |r| < 50 and fixed 5 < |r| < 50),
  r_AH and M_AH.
bssn runs are read from their existing window_norms.csv cache (read-only; nothing
is written into bssn/).  RFBSSN window norms are computed (and cached in the run dir).

Usage: python tests/compare_bssn.py --bssn ../bssn/puncture/c2/E4_1 --rf runs/e4chi/E4_1
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(_here, "..", "..", "bssn")))
from window_norms import window_norms  # noqa: E402


def solver_rows(run):
    return list(csv.DictReader(open(Path(run) / "bssn_constraints.dat")))


def at(rows, t, key="time"):
    return min(rows, key=lambda x: abs(float(x[key]) - t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bssn", nargs="*", default=[])
    ap.add_argument("--rf", nargs="*", default=[])
    ap.add_argument("--times", type=float, nargs="+", default=[10, 20, 30, 40, 50])
    a = ap.parse_args()
    runs = [(r, "bssn") for r in a.bssn] + [(r, "rf") for r in a.rf]
    print(f"{'run':28s} {'t':>5s} | {'Ham':>9s} {'Mom':>9s} {'Gam':>9s} | "
          f"{'ham_ah':>9s} {'ham_fix':>9s} {'mom_fix':>9s} {'gam_fix':>9s} | {'r_AH':>6s} {'M_AH':>9s}")
    for run, kind in runs:
        rows = solver_rows(run)
        if kind == "bssn":
            w = np.genfromtxt(Path(run) / "window_norms.csv", delimiter=",", names=True)
        else:
            w = window_norms(run)
        for t in a.times:
            s = at(rows, t)
            if abs(float(s["time"]) - t) > 0.5:
                continue
            j = int(np.argmin(np.abs(w["time"] - t)))
            print(f"{str(run)[-28:]:28s} {float(s['time']):5.1f} | {float(s['Ham']):9.2e} "
                  f"{float(s['Mom']):9.2e} {float(s['Gamcon']):9.2e} | {w['ham_ah'][j]:9.2e} "
                  f"{w['ham_fix'][j]:9.2e} {w['mom_fix'][j]:9.2e} {w['gam_fix'][j]:9.2e} | "
                  f"{float(s['radius_bh']):6.3f} {float(s['mass_bh']):9.6f}")


if __name__ == "__main__":
    main()
