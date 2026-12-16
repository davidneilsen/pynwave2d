#!/usr/bin/env python3
"""
static_deriv_tests.py

Static (no evolution) tests of how far the non-smooth puncture contaminates
first and second derivatives, for the explicit, compact and hybrid
operators, on the solver's own grid (cell-centred, [-120, 120], h = 0.08/2^L).

Two kinds of test function:

  kink k   f = |r|^k exp(-r^2/4).  Its smooth extension s = r^k exp(-r^2/4)
           agrees with f for r > 0, so  C = D f - D s  (r > 0) is exactly
           the error that the kink at r = 0 adds.  k = 1 mimics the trumpet
           lapse (alpha ~ |r|), k = 3 the t = 0 lapse, k = 5 the t = 0 chi.
  punct    the t = 0 puncture data chi = psi^-4, alpha = psi^-2 (M = 1),
           error D u - u_exact.

For each operator we report, per test function and derivative order, the
contamination width in grid points: the smallest n such that for every
point i >= n (counted from r = h/2) out to r = 10,
  |C_i| < tol                 (tol = 1e-6, 1e-10), and
  |C_i| < |D s - s'|_i        (the kink adds less than the operator's own
                               truncation error on smooth data: "N_trunc").
Hybrids are given by their core radius and transition width in M.

Outputs (bssn/static_tests/): summary.txt, contamination_*.pdf, punct_*.pdf.

Usage:
    python static_deriv_tests.py                 # levels 1 2 3, default set
    python static_deriv_tests.py --levels 2
"""
import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from nwave import Grid1D  # noqa: E402
import bssnutils as butil  # noqa: E402

NX_BASE, XMIN, XMAX, NGHOST = 3000, -120.0, 120.0, 3
RMAX_TEST = 10.0

PURE = {
    "E4": ("E4", "E4"), "A4": ("A4_3", "2A_1"), "C4": ("C4_1", "2C4_1"),
    "E6": ("E6", "E6"), "C6": ("C6_4", "2C6_1"),
}
HYB = {"A4h": ("A4_3", "2A_1", "ME4"), "C4h": ("C4_1", "2C4_1", "ME4"),
       "C6h": ("C6_4", "2C6_1", "ME6")}
# (core, transition) in M
BLENDS = [(0.25, 0.25), (0.5, 0.5), (0.25, 0.75), (0.5, 0.25), (0.75, 0.5), (1.0, 1.0)]


def grid(level):
    p = {"Nx": (1 << level) * NX_BASE + 1, "Xmin": XMIN, "Xmax": XMAX, "NGhost": NGHOST}
    with redirect_stdout(io.StringIO()):
        g = Grid1D(p, cell_centered=True)
    return g.xi[0]


def operators(r, name, blend=None):
    if blend is None:
        d1, d2 = PURE[name]
        p = {"D1": d1, "D2": d2}
    else:
        d1, d2, bh = HYB[name]
        core, trans = blend
        p = {"D1": [d1, bh], "D2": [d2, bh], "BHMask": True, "BHMaskPos": 0.0,
             "BHMaskWidth": core, "BHMaskCore": core, "BHMaskTransition": trans}
    with redirect_stdout(io.StringIO()):
        return butil.init_derivative_operators(r, p)


def kink(r, k):
    """f, s, s', s'' for f = |r|^k g, s = r^k g, g = exp(-r^2/4)."""
    g = np.exp(-r * r / 4.0)
    gp = -0.5 * r * g
    gpp = (0.25 * r * r - 0.5) * g
    rk = r ** k
    rk1 = k * r ** (k - 1)
    rk2 = k * (k - 1) * r ** (k - 2) if k >= 2 else 0.0 * r
    s = rk * g
    return np.abs(r) ** k * g, s, rk1 * g + rk * gp, rk2 * g + 2 * rk1 * gp + rk * gpp


def puncture(r, M=1.0):
    """chi, alpha and their exact first/second derivatives (t = 0)."""
    a = np.abs(r)
    sg = np.sign(r)
    psi = 1.0 + M / (2 * a)
    p1 = -sg * M / (2 * a * a)
    p2 = M / a ** 3
    chi = psi ** -4
    chi1 = -4 * psi ** -5 * p1
    chi2 = 20 * psi ** -6 * p1 ** 2 - 4 * psi ** -5 * p2
    al = psi ** -2
    al1 = -2 * psi ** -3 * p1
    al2 = 6 * psi ** -4 * p1 ** 2 - 2 * psi ** -3 * p2
    return {"chi": (chi, chi1, chi2), "alpha": (al, al1, al2)}


def width(c, ref, tol=None):
    """Smallest n with |c_i| < bound_i for all i >= n (c, ref on r > 0)."""
    bad = np.abs(c) >= (tol if tol is not None else np.abs(ref))
    idx = np.nonzero(bad)[0]
    return 0 if idx.size == 0 else int(idx[-1]) + 1


def contamination(r, D1, D2, k):
    f, s, s1, s2 = kink(r, k)
    pos = (r > 0) & (r < RMAX_TEST)
    c1 = (D1.grad(f) - D1.grad(s))[pos]
    c2 = (D2.grad(f) - D2.grad(s))[pos]
    t1 = (D1.grad(s) - s1)[pos]
    t2 = (D2.grad(s) - s2)[pos]
    return r[pos], c1, c2, t1, t2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--out", default=str(HERE / "static_tests"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log("Contamination width in grid points from the puncture (r > 0).")
    log("N(1e-6), N(1e-10): last point with |kink error| >= tol, +1.")
    log("Ntr: last point where the kink error >= the operator's own")
    log("truncation error on the smooth extension, +1.")
    store = {}
    for L in a.levels:
        r = grid(L)
        h = r[1] - r[0]
        log(f"\n=== level {L}, h = {h:.4f} ===")
        log(f"{'operator':16s} {'k':>2s} | {'D1: N6':>7s} {'N10':>5s} {'Ntr':>5s} "
            f"{'max|C|':>8s} | {'D2: N6':>7s} {'N10':>5s} {'Ntr':>5s} {'max|C|':>8s}")
        cases = [(n, None) for n in PURE] + [(n, b) for n in HYB for b in BLENDS]
        for name, blend in cases:
            D1, D2 = operators(r, name, blend)
            label = name if blend is None else f"{name}({blend[0]:g},{blend[1]:g})"
            for k in (1, 3, 5):
                rp, c1, c2, t1, t2 = contamination(r, D1, D2, k)
                store[(L, label, k)] = (rp, c1, c2, t1, t2)
                log(f"{label:16s} {k:2d} | {width(c1, None, 1e-6):7d} {width(c1, None, 1e-10):5d} "
                    f"{width(c1, t1):5d} {np.max(np.abs(c1)):8.1e} | "
                    f"{width(c2, None, 1e-6):7d} {width(c2, None, 1e-10):5d} "
                    f"{width(c2, t2):5d} {np.max(np.abs(c2)):8.1e}")
            # puncture data: max error in the compact region beyond 2 M
            pdat = puncture(r)
            pos = (r > 0) & (r < RMAX_TEST)
            errs = []
            for fld, (u, u1, u2) in pdat.items():
                e1 = np.abs(D1.grad(u) - u1)[pos]
                e2 = np.abs(D2.grad(u) - u2)[pos]
                store[(L, label, fld)] = (r[pos], e1, e2)
                far = r[pos] > 2.0
                errs.append(f"{fld}: D1 {e1[far].max():.1e} D2 {e2[far].max():.1e}")
            log(f"{label:16s} punct, max err for 2<r<10 | " + "; ".join(errs))

    (out / "summary.txt").write_text("\n".join(lines) + "\n")

    # Figures: contamination |C| vs points from the puncture, k = 1, each level
    for L in a.levels:
        for dname, j in (("D1", 1), ("D2", 2)):
            fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
            for ax, group in zip(axs, (["E4", "A4", "C4"], ["E6", "C6"])):
                for i, name in enumerate(group):
                    rp, *cs = store[(L, name, 1)]
                    n = np.arange(rp.size)
                    ax.semilogy(n, np.abs(cs[j - 1]) + 1e-300, lw=1.6, label=f"{name} kink")
                    ax.semilogy(n, np.abs(cs[j + 1]) + 1e-300, ":", lw=1.2,
                                color=ax.lines[-1].get_color(), label=f"{name} trunc.")
                ax.set_xlim(0, 60)
                ax.set_ylim(1e-17, 1e1)
                ax.set_xlabel("points from the puncture")
                ax.grid(True, alpha=0.4)
                ax.legend(fontsize=8, ncol=2)
            axs[0].set_ylabel(f"|{dname} error|, f = |r| exp(-r²/4)")
            fig.suptitle(f"Kink contamination vs truncation, level {L} (h = {0.08 / 2**L:g})")
            fig.tight_layout()
            fig.savefig(out / f"contamination_{dname}_L{L}.pdf")
            plt.close(fig)
        # hybrids: kink error vs r for several blends (C4h, D1 and D2)
        for name in HYB:
            fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
            for ax, j, dname in ((axs[0], 0, "D1"), (axs[1], 1, "D2")):
                for b in BLENDS:
                    lab = f"{name}({b[0]:g},{b[1]:g})"
                    rp, c1, c2, t1, t2 = store[(L, lab, 1)]
                    ax.semilogy(rp, np.abs((c1, c2)[j]) + 1e-300, lw=1.2,
                                label=f"core {b[0]:g}, trans {b[1]:g}")
                pure = name[:-1]
                rp, c1, c2, t1, t2 = store[(L, pure, 1)]
                ax.semilogy(rp, np.abs((c1, c2)[j]) + 1e-300, "k--", lw=1, label=f"{pure} (pure)")
                ax.semilogy(rp, np.abs((t1, t2)[j]) + 1e-300, "k:", lw=1, label=f"{pure} trunc.")
                ax.set_xlim(0, 4)
                ax.set_ylim(1e-17, 1e1)
                ax.set_xlabel("r")
                ax.set_title(dname)
                ax.grid(True, alpha=0.4)
            axs[0].set_ylabel("|kink error|, f = |r| exp(-r²/4)")
            axs[1].legend(fontsize=7)
            fig.suptitle(f"{name}: kink contamination vs blend, level {L} (h = {0.08 / 2**L:g})")
            fig.tight_layout()
            fig.savefig(out / f"hybrid_{name}_L{L}.pdf")
            plt.close(fig)
    print(f"\nwrote {out}/summary.txt and figures")


if __name__ == "__main__":
    main()
