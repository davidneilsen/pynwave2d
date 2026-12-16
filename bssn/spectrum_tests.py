#!/usr/bin/env python3
"""
spectrum_tests.py

Eigenvalues of the semi-discrete advection operator

    L u = beta(r) * A u  +  KO(sigma) u

for the explicit, compact and hybrid first derivatives, as a model for the
beta^r d_r terms of BSSN near the puncture.  A is the advection derivative
a run would use:
    centred      A = D1 (what compact and hybrid runs use)
    upwind       A = the E4 (or E6) lopsided stencil (what E4/E6 runs use)
    masked       A = m D1 + (1 - m) upwind  (upwind_region = "mask")
beta(r) is the shift of a late-time puncture run (t = 50, interpolated),
tapered to zero for |r| > 14 so the outer boundary closures do not enter.

A mode with Re(lambda) > 0 grows; we report the largest Re(lambda), split
into modes concentrated near the puncture (>= 50% of |v|^2 in |r| < 3) and
the rest, and where the most unstable mode lives (rms |r| of |v|^2).

Usage:
    python spectrum_tests.py [--h 0.04 0.02] [--beta rf|bssn]
"""
import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from nwave import Grid1D  # noqa: E402
from nwave.filters import KreissOligerFilterO6_1D, KreissOligerFilterO8_1D  # noqa: E402
from nwave.explicitderivs import ExplicitFirst44_1D, ExplicitFirst642_1D  # noqa: E402
import bssnutils as butil  # noqa: E402
from window_norms import read_curve, curve_files  # noqa: E402

XMAX = 20.0
BETA_RUNS = {"rf": HERE.parent / "RFBSSN/runs/rf1/E4_1",
             "bssn": HERE / "puncture/c2/E4_1"}

PURE = {"E4": ("E4", 4), "A4": ("A4_3", 4), "C4": ("C4_1", 4),
        "E6": ("E6", 6), "C6": ("C6_4", 6)}
HYB = {"A4h": ("A4_3", "ME4", 4), "C4h": ("C4_1", "ME4", 4), "C6h": ("C6_4", "ME6", 6)}


def grid(h):
    n = int(round(2 * XMAX / h))
    p = {"Nx": n + 1, "Xmin": -XMAX, "Xmax": XMAX, "NGhost": 3}
    with redirect_stdout(io.StringIO()):
        g = Grid1D(p, cell_centered=True)
    return g.xi[0]


def matrix(apply, n):
    M = np.empty((n, n))
    e = np.zeros(n)
    for j in range(n):
        e[j] = 1.0
        M[:, j] = apply(e)
        e[j] = 0.0
    return M


def d1(r, name, blend=None, profile="tanh"):
    if blend is None:
        p = {"D1": PURE[name][0], "D2": "E4"}
    else:
        bg, bh, _ = HYB[name]
        p = {"D1": [bg, bh], "D2": ["2C4_1", "ME4"] if bh == "ME4" else ["2C6_1", "ME6"],
             "BHMask": True, "BHMaskPos": 0.0, "BHMaskWidth": blend[0],
             "BHMaskCore": blend[0], "BHMaskTransition": blend[1], "BHMaskProfile": profile}
    with redirect_stdout(io.StringIO()):
        D1, _ = butil.init_derivative_operators(r, p)
    return D1


def beta_profile(r, which):
    run = BETA_RUNS[which]
    t, d = read_curve(curve_files(run)[-1], {"beta"})
    x, b = d["beta"]
    beta = np.interp(r, x, b)
    taper = 0.5 * (1 - np.tanh((np.abs(r) - 14.0) / 1.0))
    return beta * taper, t


def spectrum(L, r):
    lam, V = np.linalg.eig(L)
    w = np.abs(V) ** 2
    w /= w.sum(axis=0)
    near = (w[np.abs(r) < 3.0].sum(axis=0) >= 0.5)
    rloc = np.sqrt((w * r[:, None] ** 2).sum(axis=0))
    re = lam.real
    i = int(np.argmax(re))
    mx_near = re[near].max() if near.any() else -np.inf
    mx_far = re[~near].max() if (~near).any() else -np.inf
    # smoothness of the most unstable mode: 1 = smooth, 0 = grid-scale (+-)
    v = V[:, i]
    sm = 1.0 - np.sum(np.abs(np.diff(v)) ** 2) / (4.0 * np.sum(np.abs(v) ** 2))
    # where it lives: |v|^2-weighted mean |r|
    rmean = float((w[:, i] * np.abs(r)).sum())
    return re[i], rmean, mx_near, mx_far, int((re > 1e-8).sum()), sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", nargs="+", type=float, default=[0.04, 0.02])
    ap.add_argument("--beta", default="rf", choices=list(BETA_RUNS))
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--out", default=str(HERE / "static_tests/spectrum.txt"))
    a = ap.parse_args()
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    blends = [(0.25, 0.25), (0.5, 0.5), (0.5, 0.25), (1.0, 1.0)]
    for h in a.h:
        r = grid(h)
        n = r.size
        dx = r[1] - r[0]
        beta, tb = beta_profile(r, a.beta)
        ko = {4: matrix(KreissOligerFilterO6_1D(dx, a.sigma, filter_boundary=False).filter, n),
              6: matrix(KreissOligerFilterO8_1D(dx, a.sigma, filter_boundary=False).filter, n)}
        up = {}
        for order, cls in ((4, ExplicitFirst44_1D), (6, ExplicitFirst642_1D)):
            def f(u, cls=cls):
                du = np.empty_like(u)
                cls.advec_grad(du, u, beta, dx)
                return du
            up[order] = matrix(f, n)
        B = np.diag(beta)
        log(f"\n=== h = {dx:.4f}, N = {n}, beta from {a.beta} run at t = {tb:.0f}, "
            f"max|beta| = {np.abs(beta).max():.3f}, KO sigma = {a.sigma} ===")
        log("Re(lambda) of L = beta*A + KO.  'near' = modes with >=50% of |v|^2 in |r|<3.")
        log(f"{'case':34s} {'maxRe':>9s} {'near':>9s} {'#>0':>4s} "
            f"| {'no KO: maxRe':>12s} {'<|r|>':>6s} {'smooth':>6s} {'#>0':>4s}")

        def report(label, A, order):
            res = spectrum(B @ A + ko[order], r)
            res0 = spectrum(B @ A, r)
            log(f"{label:34s} {res[0]:9.2e} {res[2]:9.2e} {res[4]:4d} "
                f"| {res0[0]:12.2e} {res0[1]:6.2f} {res0[5]:6.2f} {res0[4]:4d}")

        for name, (_, order) in PURE.items():
            D = matrix(d1(r, name).grad, n)
            report(f"{name} centred", D, order)
            if name.startswith("E"):
                report(f"{name} upwind (as in E runs)", up[order], order)
        for name, (_, _, order) in HYB.items():
            for b in blends:
                D1 = d1(r, name, b)
                D = matrix(D1.grad, n)
                m = np.asarray(D1.mask)
                report(f"{name}({b[0]:g},{b[1]:g}) centred", D, order)
                report(f"{name}({b[0]:g},{b[1]:g}) masked upwind",
                       m[:, None] * D + (1 - m)[:, None] * up[order], order)
            for prof in ("cubic", "linear"):
                D = matrix(d1(r, name, (0.5, 0.5), prof).grad, n)
                report(f"{name}(0.5,0.5) {prof} centred", D, order)
    Path(a.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
