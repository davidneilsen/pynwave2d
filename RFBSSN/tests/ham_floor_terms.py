#!/usr/bin/env python3
"""
Which terms of the Hamiltonian constraint set the round-off floor at t = 0?

Puncture data (M = 1), c2 grid, E4 interior stencils.  For each term T of H,
over 5 < |r| < 50:
    T64  = the term as the code computes it (float64 data, grid from the
           solver's Grid1D/linspace, nwave E4 operators);
    Tmp  = the same discrete E4 stencils evaluated in 30-digit mpmath on the
           exact grid r_i = x0 + i h with exactly sampled data
           (pure truncation error, no round-off);
    round-off(T) = rms(T64 - Tmp).
Also: rms of H64 (what the code reports), Hmp (truncation part) and
H64 - Hmp (round-off part).

Codes: bssn/ (chi, g_rr, g_tt) and RFBSSN with conformal_var = chi, dchi.

Usage:  python tests/ham_floor_terms.py [--levels 1 2 3]
"""
import argparse
import os
import sys

import mpmath as mp
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
from ham_floor_t0 import bssn_ham, rf_ham, R_IN, R_OUT  # noqa: E402

mp.mp.dps = 30


def e4_d1(u, i, h):
    return (u[i - 2] - 8 * u[i - 1] + 8 * u[i + 1] - u[i + 2]) / (12 * h)


def e4_d2(u, i, h):
    return (-u[i - 2] + 16 * u[i - 1] - 30 * u[i] + 16 * u[i + 1] - u[i + 2]) / (12 * h * h)


def mp_terms(level, idx, ntot):
    """Exact-arithmetic discrete terms at grid indices idx."""
    h = mp.mpf(240) / (3000 * 2**level)
    x0 = mp.mpf(-120) - h / 2 - 3 * h
    need = sorted({j for i in idx for j in range(i - 2, i + 3)})
    rr = {j: x0 + j * h for j in need}
    chi = {j: (1 + 1 / (2 * abs(rr[j]))) ** -4 for j in need}
    gtt = {j: rr[j] ** 2 for j in need}
    out_b, out_rf = [], []
    for i in idx:
        r = rr[i]
        c, dc, d2c = chi[i], e4_d1(chi, i, h), e4_d2(chi, i, h)
        g, dg, d2g = gtt[i], e4_d1(gtt, i, h), e4_d2(gtt, i, h)
        out_b.append({
            "-5/2 chi'^2/(grr chi)": -2.5 * dc**2 / c,
            "2 chi''/grr": 2 * d2c,
            "2 chi/gtt": 2 * c / g,
            "-2 chi gtt''/(grr gtt)": -2 * c * d2g / g,
            "2 chi' gtt'/(grr gtt)": 2 * dc * dg / g,
            "chi gtt'^2/(2 grr gtt^2)": c * dg**2 / (2 * g * g),
        })
        out_rf.append({
            "2 chi''/a": 2 * d2c,
            "4 chi'/(ra)": 4 * dc / r,
            "-5/2 chi'^2/(a chi)": -2.5 * dc**2 / c,
        })
    return out_b, out_rf


def report(label, r, H, terms, mpt, sel_idx):
    Hmp = np.array([float(sum(t.values())) for t in mpt])
    H64 = H[sel_idx]
    print(f"-- {label}: rms H64 = {np.sqrt(np.mean(H64**2)):.3e}  "
          f"truncation rms Hmp = {np.sqrt(np.mean(Hmp**2)):.3e}  "
          f"round-off rms(H64 - Hmp) = {np.sqrt(np.mean((H64 - Hmp)**2)):.3e}")
    for k in mpt[0]:
        tm = np.array([float(t[k]) for t in mpt])
        t64 = terms[k][sel_idx]
        print(f"     {k:28s} |T| rms = {np.sqrt(np.mean(t64**2)):.2e}   "
              f"round-off rms = {np.sqrt(np.mean((t64 - tm)**2)):.2e}")
    return np.sqrt(np.mean(H64**2)), np.sqrt(np.mean(Hmp**2)), np.sqrt(np.mean((H64 - Hmp)**2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()
    rows = []
    for level in args.levels:
        h = 240.0 / (3000 * (1 << level))
        print(f"\n===== level {level}, h = {h:g} =====")
        r, Hb, tb = bssn_ham(level, "E4", "E4")
        sel_idx = np.nonzero((np.abs(r) > R_IN) & (np.abs(r) < R_OUT))[0]
        mb, mrf = mp_terms(level, sel_idx, len(r))
        rows.append((h, "bssn") + report("bssn", r, Hb, tb, mb, sel_idx))
        for cv in ("chi", "dchi"):
            r2, Hr, tr = rf_ham(level, "E4", "E4", cv)
            assert np.allclose(r2, r)
            rows.append((h, f"RFBSSN {cv}") + report(f"RFBSSN {cv}", r2, Hr, tr, mrf, sel_idx))
    print("\nSummary (rms over 5<|r|<50): h, code, H as computed, truncation part, round-off part")
    for row in rows:
        print(f"  {row[0]:<6g} {row[1]:12s} {row[2]:.3e}  {row[3]:.3e}  {row[4]:.3e}")


if __name__ == "__main__":
    main()
