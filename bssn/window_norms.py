#!/usr/bin/env python3
"""
window_norms.py

Constraint norms from the .curve snapshots of a puncture run, normalized by
the window length (an rms: sqrt(sum dx C^2 / L), L = total length of the
window, both sides of the puncture), in two windows:

  ah  : k * r_AH(t) < |r| < r_out   (the solver's window; r_AH from
        bssn_constraints.dat, mask_inner_radius at the same time)
  fix : r_fix < |r| < r_out          (fixed in time; default 5 < |r| < 50)

The solver's own bssn_constraints.dat norms use the ah window but are not
normalized (sqrt(sum dx C^2)), so they change when the window shrinks.

Writes <run>/window_norms.csv (time, r_AH, {ham,mom,gam}_{ah,fix}) and
caches it: a run is recomputed only if a .curve file is newer.

Usage:
    python window_norms.py puncture/c2/E4_2 puncture/c6w50/C4h_2 ...
    python window_norms.py --campaign c6w50 --configs A4h C4h C6h
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

FIELDS = {"ham": "ham", "mom": "mom", "gam": "gamcom"}


def read_curve(fn, wanted):
    """Return time and {name: (x, y)} for the wanted fields of a .curve file."""
    text = Path(fn).read_text()
    out, t = {}, np.nan
    for block in text.split("# ")[1:]:
        head, _, body = block.partition("\n")
        head = head.strip()
        if head.startswith("TIME"):
            t = float(head.split()[1])
            continue
        if head in wanted:
            a = np.array(body.split(), dtype=float).reshape(-1, 2)
            out[head] = (a[:, 0], a[:, 1])
    return t, out


def curve_files(run):
    fs = list(Path(run).glob("bssn_*.curve"))
    return sorted(fs, key=lambda f: int(re.findall(r"(\d+)\.curve$", f.name)[0]))


def read_rah(run):
    f = Path(run) / "bssn_constraints.dat"
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["time"]) for r in rows])
    key = "mask_inner_radius" if "mask_inner_radius" in rows[0] else "radius_bh"
    rah = np.array([float(r[key]) for r in rows])
    return t, rah


def rms(c, sel):
    n = np.count_nonzero(sel)
    return np.sqrt(np.mean(c[sel] ** 2)) if n else np.nan


def window_norms(run, r_out=50.0, r_fix=5.0, k=1.0, force=False):
    run = Path(run)
    cache = run / "window_norms.csv"
    files = curve_files(run)
    if cache.exists() and not force and (
            not files or cache.stat().st_mtime > max(f.stat().st_mtime for f in files)):
        return np.genfromtxt(cache, delimiter=",", names=True)   # archives keep only the cache
    if not files:
        raise FileNotFoundError(f"no .curve files or window_norms.csv in {run}")
    tc, rah = read_rah(run)
    rows = []
    for f in files:
        t, d = read_curve(f, set(FIELDS.values()))
        i = int(np.argmin(np.abs(tc - t)))
        r_in = k * rah[i]
        row = [t, rah[i]]
        x = np.abs(d["ham"][0])
        sel_ah = (x > r_in) & (x < r_out)
        sel_fix = (x > r_fix) & (x < r_out)
        for name, fld in FIELDS.items():
            c = d[fld][1]
            row += [rms(c, sel_ah), rms(c, sel_fix)]
        rows.append(row)
    names = ["time", "r_AH"] + [f"{n}_{w}" for n in FIELDS for w in ("ah", "fix")]
    with open(cache, "w") as fh:
        fh.write(",".join(names) + "\n")
        for row in rows:
            fh.write(",".join(f"{v:.10e}" for v in row) + "\n")
    return np.genfromtxt(cache, delimiter=",", names=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--campaign")
    ap.add_argument("--configs", nargs="+", default=[])
    ap.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--r-out", type=float, default=50.0)
    ap.add_argument("--r-fix", type=float, default=5.0)
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    runs = list(a.runs)
    if a.campaign:
        root = Path(__file__).resolve().parent / "puncture" / a.campaign
        runs += [root / f"{c}_{L}" for c in a.configs for L in a.levels]
    print(f"{'run':24s} {'t':>6s} {'ham_ah':>9s} {'ham_fix':>9s} "
          f"{'mom_ah':>9s} {'mom_fix':>9s} {'gam_ah':>9s} {'gam_fix':>9s}")
    for r in runs:
        if not Path(r).exists():
            continue
        try:
            w = window_norms(r, a.r_out, a.r_fix, a.k, a.force)
        except (FileNotFoundError, KeyError) as e:
            print(f"{str(r):24s} skipped ({e})", file=sys.stderr)
            continue
        last = w[-1]
        print(f"{str(r)[-24:]:24s} {last['time']:6.1f} "
              + " ".join(f"{last[n]:9.2e}" for n in
                         ["ham_ah", "ham_fix", "mom_ah", "mom_fix", "gam_ah", "gam_fix"]))


if __name__ == "__main__":
    main()
