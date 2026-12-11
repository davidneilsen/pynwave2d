#!/usr/bin/env python
"""
verify_operators.py — batch-verify every registry compact derivative operator.

For each operator in nwave/data/operator_coeffs.json this builds the operator,
applies it to a smooth analytic function on a sequence of refined grids, and
measures the observed convergence order (interior, away from the one-sided
boundary closures). A mechanical import of hundreds of machine-generated
operators is expected to contain some unstable / degenerate ones; this harness
tells us which operators are trustworthy for the paper.

It also records boundary consistency: the largest error, at any point, in
differentiating x (D1) or x^2 (D2) on [-1, 1] with N = 385.  A consistent
closure gets this to round-off.  Many Dendro operators do not: their boundary
rows are slightly inconsistent (e.g. Q boundary row sums of 1e-9 instead of 0,
as in the C++ source), so the boundary error grows under refinement.  PASS/CHECK
is still decided by the interior study; boundary_ok is reported separately.

Outputs tests/operator_verification.csv and prints a summary.
Run: python tests/verify_operators.py
"""
import csv
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nwave.cd import NCompactDerivative, COMPACT_OPERATOR_REGISTRY
from nwave.types import CFDSolve

# Deliberately COARSE grids: a 6th-order operator saturates near machine
# precision (~1e-11) by a few hundred points, which corrupts the measured order.
# These keep the interior error in the clean convergent regime (~1e-3..1e-8).
LEVELS = [24, 48, 96, 192]      # grid sizes (points) for the refinement study
XMIN, XMAX = -5.0, 5.0
NSKIP = 6                       # interior margin: skip this many pts each end
SAT_FLOOR = 1e-10               # errors below this are precision-saturated, not convergent


def analytic(x):
    """Smooth non-periodic test function + exact 1st/2nd derivatives."""
    g = np.exp(-0.1 * x * x)
    f = g * np.cos(2.0 * x)
    df = g * (-0.2 * x * np.cos(2.0 * x) - 2.0 * np.sin(2.0 * x))
    d2f = g * ((0.04 * x * x - 0.2 - 4.0) * np.cos(2.0 * x)
               + 0.8 * x * np.sin(2.0 * x))
    return f, df, d2f


def design_order(name):
    """Best-effort design order from the operator name (first digit after A/B/C/E)."""
    m = re.search(r"[ABCE](\d)", name.upper())
    if m:
        return int(m.group(1))
    m = re.search(r"[A-Z](\d)_", name.upper())
    return int(m.group(1)) if m else None


def interior_err(order, handle):
    """Interior Linf error at each level; None if the operator fails to build/run."""
    errs = []
    for n in LEVELS:
        x = np.linspace(XMIN, XMAX, n)
        f, df, d2f = analytic(x)
        exact = df if order == 1 else d2f
        try:
            op = NCompactDerivative.deriv(x, handle, CFDSolve.LUSOLVE)
            g = op.grad(f)
        except Exception as e:
            return None, f"build/run error: {type(e).__name__}: {e}"
        if not np.all(np.isfinite(g)):
            return None, "non-finite output"
        errs.append(np.max(np.abs(g[NSKIP:-NSKIP] - exact[NSKIP:-NSKIP])))
    return errs, None


BOUNDARY_N = 385
BOUNDARY_TOL = 1e-9


def boundary_poly_err(order, handle):
    """Max error, boundary points included, on the lowest polynomial that the
    operator must differentiate exactly: x for D1, x^2 for D2."""
    x = np.linspace(-1.0, 1.0, BOUNDARY_N)
    f, exact = (x, 1.0) if order == 1 else (x * x, 2.0)
    op = NCompactDerivative.deriv(x, handle, CFDSolve.LUSOLVE)
    return float(np.max(np.abs(op.grad(f) - exact)))


def observed_order(errs):
    """Convergence order = least-squares slope of log2(err) vs level, using only
    the levels still above the saturation floor (so precision-limited fine grids
    don't corrupt the estimate)."""
    lv = [(i, e) for i, e in enumerate(errs) if e > SAT_FLOOR]
    if len(lv) < 2:
        # fully saturated: the operator is already at machine precision -> treat
        # as converged (report a nominal high order via the coarse pair)
        if errs[0] > 0 and errs[-1] > 0 and errs[0] > errs[-1]:
            return math.log2(errs[0] / errs[-1]) / (len(errs) - 1)
        return float("nan")
    idx = np.array([i for i, _ in lv], dtype=float)
    ly = np.log2(np.array([e for _, e in lv], dtype=float))
    slope = np.polyfit(idx, ly, 1)[0]
    return -slope


def main():
    rows = []
    for reg, order in (("first_order", 1), ("second_order", 2)):
        for name in sorted(COMPACT_OPERATOR_REGISTRY.get(reg, {})):
            entry = COMPACT_OPERATOR_REGISTRY[reg][name]
            handle = (reg, name)
            errs, err_msg = interior_err(order, handle)
            d = design_order(name)
            if errs is None:
                rows.append(dict(name=name, order=order, source=entry.get("source", ""),
                                 design=d or "", observed="", finest_err="",
                                 status="FAIL", note=err_msg,
                                 boundary_err="", boundary_ok=""))
                continue
            berr = boundary_poly_err(order, handle)
            p = observed_order(errs)
            finest = errs[-1]
            # PASS if it converged to a small error AND (either it clearly reached
            # high accuracy, or the measured order meets design within tolerance).
            ok = (np.isfinite(p) and finest < 1e-3
                  and (finest < 1e-7 or d is None or p >= d - 1.0))
            rows.append(dict(name=name, order=order, source=entry.get("source", ""),
                             design=d or "", observed=f"{p:.2f}", finest_err=f"{finest:.2e}",
                             status="PASS" if ok else "CHECK",
                             note="" if ok else "low order / large error",
                             boundary_err=f"{berr:.2e}",
                             boundary_ok="yes" if berr < BOUNDARY_TOL else "no"))

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "operator_verification.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "order", "source", "design",
                                           "observed", "finest_err", "status", "note",
                                           "boundary_err", "boundary_ok"])
        w.writeheader()
        w.writerows(rows)

    npass = sum(r["status"] == "PASS" for r in rows)
    ncheck = sum(r["status"] == "CHECK" for r in rows)
    nfail = sum(r["status"] == "FAIL" for r in rows)
    print(f"wrote {out}")
    print(f"  total operators: {len(rows)}")
    print(f"  PASS  (>= design-1, err<1e-3): {npass}")
    print(f"  CHECK (low order/large error) : {ncheck}")
    print(f"  FAIL  (build/run/non-finite)  : {nfail}")
    for order in (1, 2):
        sub = [r for r in rows if r["order"] == order and r["boundary_ok"]]
        nok = sum(r["boundary_ok"] == "yes" for r in sub)
        print(f"  D{order} boundary consistent (x^{order} error < {BOUNDARY_TOL:g} "
              f"at N={BOUNDARY_N}): {nok} of {len(sub)}")
    # show the paper-relevant operators explicitly
    focus = {"A6_2", "C6_4", "C4_1", "A4_3", "2C6_1", "2A_1",
             "BYU_A6_1ST_R065_OP15", "BYU_C6_2nd_r_085_Op2"}
    print("\n  paper / target operators:")
    for r in rows:
        if r["name"] in focus:
            print(f"    {r['name']:24s} ord={r['order']} design={r['design']} "
                  f"observed={r['observed']} err={r['finest_err']} {r['status']} "
                  f"boundary_err={r['boundary_err']}")
    if nfail or ncheck:
        print("\n  first 15 non-PASS:")
        for r in rows:
            if r["status"] != "PASS":
                print(f"    {r['status']} {r['name']:26s} ord={r['order']} "
                      f"obs={r['observed']} err={r['finest_err']} {r['note']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
