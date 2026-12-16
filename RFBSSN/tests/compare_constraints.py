#!/usr/bin/env python3
"""Print constraint norms / horizon from bssn_constraints.dat files at given times.
Usage: python tests/compare_constraints.py run_dir1 run_dir2 ... [--times 0 10 20 50]"""
import argparse
import csv

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--times", type=float, nargs="+", default=[0, 5, 10, 20, 30, 40, 50])
a = ap.parse_args()
for f in a.runs:
    rows = list(csv.DictReader(open(f.rstrip("/") + "/bssn_constraints.dat")))
    print(f)
    for t in a.times:
        r = min(rows, key=lambda x: abs(float(x["time"]) - t))
        print(f"  t={float(r['time']):6.2f} Ham={float(r['Ham']):.3e} Mom={float(r['Mom']):.3e} "
              f"Gam={float(r['Gamcon']):.3e} rAH={float(r['radius_bh']):.4f} M_AH={float(r['mass_bh']):.6f}")
