#!/usr/bin/env python3
"""
static_trumpet_tests.py

Static D1/D2 errors on the RFBSSN trumpet (t = 50) at h = 0.04, by radius.
The fields come from the full-precision final state of the E6 h = 0.02 run
(RFBSSN/runs/rf11/E6_2/final_state.npz; the .curve files keep only 8 digits,
which gives a 1e-5 floor in D2), moved to the h = 0.04 staggered grid by one-sided (same sign of r) degree-9 Lagrange
interpolation, so the kink at r = 0 is not smeared.  Reference derivatives:
ME6 at h = 0.02 (error ~ 2^6 below the h = 0.04 errors), interpolated the
same way.  Reports the rms error of each operator in radial bins (r > 0).

Usage: python static_trumpet_tests.py [--time 50] [--fields alpha dchi ...]
"""
import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nwave import DerivType, CFDSolve  # noqa: E402
from nwave.cd import NCompactDerivative  # noqa: E402

RUN = HERE.parent / "RFBSSN" / "runs" / "rf11" / "E6_2"
BINS = [0.5, 1.0, 1.35, 2.0, 3.0, 5.0, 10.0]


def read_state():
    d = np.load(RUN / "final_state.npz")
    return {k: np.column_stack([d["r"], d[k]]) for k in d.files if k not in ("r", "time")}


def read_snapshot(ti):
    fs = sorted(glob.glob(str(RUN / "bssn_*.curve")),
                key=lambda f: int(re.findall(r"(\d+)\.curve", f)[0]))
    out = {}
    for blk in open(fs[ti]).read().split("#")[2:]:
        lines = blk.strip().split("\n")
        a = np.array([list(map(float, l.split())) for l in lines[1:] if l.strip()])
        out[lines[0].strip()] = a
    return out


def interp_onesided(xs, fs, xq, npts=10):
    """Lagrange interpolation using only source points with the sign of xq."""
    out = np.empty_like(xq)
    for s in (1, -1):
        src = s * xs > 0
        xsrc, fsrc = xs[src], fs[src]
        order = np.argsort(xsrc)
        xsrc, fsrc = xsrc[order], fsrc[order]
        q = s * xq > 0
        idx = np.searchsorted(xsrc, xq[q])
        lo = np.clip(idx - npts // 2, 0, len(xsrc) - npts)
        res = np.zeros(q.sum())
        for j in range(npts):
            xj = xsrc[lo + j]
            w = np.ones_like(res)
            for m in range(npts):
                if m != j:
                    xm = xsrc[lo + m]
                    w *= (xq[q] - xm) / (xj - xm)
            res += w * fsrc[lo + j]
        out[q] = res
    return out


def ops(r, order):
    m = CFDSolve.D_LU
    nd = NCompactDerivative
    if order == 1:
        E4, E6, C4, C6 = (DerivType.D1_ME44, DerivType.D1_ME642,
                          DerivType.D1_C4_1, DerivType.D1_C6_4)
    else:
        E4, E6, C4, C6 = (DerivType.D2_ME44, DerivType.D2_ME642,
                          DerivType.D2_2C4_1, DerivType.D2_2C6_1)
    return {
        "E4": nd.deriv(r, E4, m), "C4": nd.deriv(r, C4, m),
        "C4h": nd.bh_deriv(r, C4, E4, m, 0.0, 0.5),
        "E6": nd.deriv(r, E6, m), "C6": nd.deriv(r, C6, m),
        "C6h": nd.bh_deriv(r, C6, E6, m, 0.0, 0.5),
        "C6h(1,2)": nd.bh_deriv(r, C6, E6, m, 0.0, 0.5, core=1.0, transition=2.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", nargs="+", default=["alpha", "dchi", "ha", "beta", "K"])
    args = ap.parse_args()
    snap = read_state()
    xs = snap["alpha"][:, 0]
    hs = xs[1] - xs[0]
    N = 6008
    h = 0.04
    r = (np.arange(N) - N / 2 + 0.5) * h
    ref_ops = {1: NCompactDerivative.deriv(xs, DerivType.D1_ME642, CFDSolve.D_LU),
               2: NCompactDerivative.deriv(xs, DerivType.D2_ME642, CFDSolve.D_LU)}
    rpos = r > 0
    print(f"t = 50, source h = {hs:.3g}, target h = {h}; rms error in r bins (r > 0)")
    for order in (1, 2):
        O = ops(r, order)
        for fld in args.fields:
            f_s = snap[fld][:, 1]
            f = interp_onesided(xs, f_s, r)
            dref = interp_onesided(xs, ref_ops[order].grad(f_s), r)
            print(f"\nD{order} {fld}")
            print("%-10s" % "r bin" + "".join("%10s" % k for k in O))
            errs = {k: o.grad(f) - dref for k, o in O.items()}
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                b = rpos & (r > lo) & (r < hi)
                print("%-10s" % f"{lo}-{hi}"
                      + "".join("%10.1e" % np.sqrt(np.mean(e[b] ** 2)) for e in errs.values()))


if __name__ == "__main__":
    main()
