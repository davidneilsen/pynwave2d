#!/usr/bin/env python3
"""
puncture_numbers.py

Recompute every number quoted in the CFD paper's puncture section
(experiments.tex, Sec. "Black hole puncture", and appendix_puncture.tex)
from the stored run data, and print each one next to the text that quotes it.

The paper rounds for readers; this script prints the raw values.  It reads
only the reduced data the figures use (window_norms.csv, bssn_constraints.dat,
rf11/E6_2/final_state.npz) plus the static kink test, so it runs in seconds.

The appendix eigenvalue numbers (Re(lambda) = 0.02-0.2/M, 10-80x, 100x,
sigma_0 >= 0.005, |r| = 1.2-1.9M) come from spectrum_tests.py; run that
separately (slow: dense eigenvalue problems).

Runs: RFBSSN/runs/{rf1, rf11, rf13, rf13base, rf16_cfl05, rf16_cfl05base}.
Usage: python puncture_numbers.py [--out FILE]
"""
import argparse
import io
import sys
from contextlib import redirect_stdout

import numpy as np

from plot_puncture_section import LEV, RF, SETS, norms, run_dir
from window_norms import read_rah, window_norms

LINES = []


def out(s=""):
    LINES.append(s)
    print(s)


def head(s):
    out()
    out(s)
    out("-" * len(s))


def at(w, key, t):
    """Value of window norm `key` at the output time nearest t."""
    return w[key][np.argmin(np.abs(w["time"] - t))]


def table(key):
    """{(order, label): {h: ||key||_AH at t = 50}} for the four runs at each order."""
    tab = {}
    for order in (4, 6):
        for lab, cfg, kind, *_ in SETS[order]:
            row = {}
            for lev, h in LEV.items():
                w = norms(run_dir(cfg, lev, kind))
                if w is not None:
                    row[h] = w[f"{key}_ah"][-1]
            tab[order, lab.split()[0]] = row
    return tab


def fmt_row(vals, f="{:9.2e}"):
    return " ".join(f.format(v) if np.isfinite(v) else f"{'-':>9}" for v in vals)


HS = sorted(LEV.values(), reverse=True)    # 0.04, 0.03, 0.02, 0.01


def ratios(tab, num, den):
    return [tab[num].get(h, np.nan) / tab[den].get(h, np.nan) for h in HS]


def orders(row):
    hs = [h for h in HS if h in row]
    return [np.log(row[a] / row[b]) / np.log(a / b) for a, b in zip(hs, hs[1:])]


# ------------------------------------------------------------------ sections
def resolution():
    head("Resolution (Setup; Sec. on the hybrid operators)")
    t, rah = read_rah(run_dir("C4h", "2", "bko"))
    r_ah = rah[np.argmin(np.abs(t - 50))]
    out(f'r_AH at t=50 (C4h-bKO, h=0.02) = {r_ah:.4f} M     [text: "r_AH ~ 1.34M"]')
    for h in HS:
        N = round(240 / h)
        out(f"h={h:<5} N={N:6d}   points across AH diameter 2 r_AH/h = {2 * r_ah / h:6.1f}"
            f"   points across core r_c/h (r_c=0.5M) = {0.5 / h:5.1f}")
    out('[text: "6000 to 24000 grid points"; "70-100 points across the apparent horizon"'
        ' (diameter, rounded up); "12 to 50 points across the core"]')


def kink():
    head("Static kink test (Fig. puncture_kink)")
    import static_deriv_tests as sdt
    for level in (2, 1):
        r = sdt.grid(level)
        h = r[1] - r[0]
        for name in ("C4", "C6", "E4", "E6"):
            D1, D2 = sdt.operators(r, name)
            rp, c1, *_ = sdt.contamination(r, D1, D2, 1)
            n = sdt.width(c1, None, tol=1e-6)
            rr = rp[n - 1] if n else 0.0
            out(f"h={h:.2f} {name}: |D1 f - D1 f_s| >= 1e-6 out to {n:3d} points (r = {rr:.2f} M)")
    out('[text: C6 "more than 20 points", C4 "almost 30 points" (h=0.02);'
        ' "h=0.04 ... C4 extends to r=1.2M"]')


def sigma_eff():
    head("Effective dissipation of standard E6 (Fig. puncture_upwind_ko(b))")
    d = np.load(RF / "rf11/E6_2/final_state.npz")
    r, beta = d["r"], np.abs(d["beta"])
    s = (r > 0) & (r < 5)
    i = np.argmax(beta[s])
    rm, bm = r[s][i], beta[s][i]
    out(f"max |beta^r| for 0<r<5M at t=50 (E6, h=0.02) = {bm:.3f} at r = {rm:.2f} M"
        f"  -> sigma_eff = 0.1 + 32/15 |beta| = {0.1 + 32 / 15 * bm:.3f}")
    j = np.argmin(np.abs(r - 1.34))
    out(f"at r_AH=1.34M: |beta^r| = {beta[j]:.3f}, sigma_eff = {0.1 + 32 / 15 * beta[j]:.3f}")
    far = (r > 40) & (r < 50)
    out(f"40<r<50M: max sigma_eff = {0.1 + 32 / 15 * beta[far].max():.3f}")
    out('[text: "sigma_eff ~ 0.55 near the hole, where |beta^r| ~ 0.2, and 0.1 far away"]')


def ham_t():
    head("||H||_AH(t) at h=0.02 (Fig. puncture_ham_t)")
    W = {lab: window_norms(run_dir(cfg, "2", kind))
         for order in (4, 6) for lab, cfg, kind, *_ in SETS[order]}
    W = {k.split()[0]: v for k, v in W.items()}
    t = W["E6"]["time"]
    for lo in (10, 20):
        sel = t >= lo
        rr = W["E6"]["ham_ah"][sel] / W["C6h-βKO"]["ham_ah"][sel]
        out(f"E6 / C6h-bKO for t>={lo}M: min {rr.min():.2f}, median {np.median(rr):.2f},"
            f" max {rr.max():.2f}")
    out('[text: "after t~10M ... 2-3 times more accurate than E6"]')
    for o in (4, 6):
        a, b = f"C{o}h", f"C{o}h-βKO"
        out(f"t=50: {a} / {b} = {at(W[a], 'ham_ah', 50) / at(W[b], 'ham_ah', 50):7.1f}")
    out('[text: "at t=50M the constraint violation for C6h is 140 times that of C6h-bKO"]')


def convergence():
    for key, sym in (("gam", "G^r"), ("ham", "H")):
        tab = table(key)
        head(f"||{sym}||_AH at t=50 (Fig. puncture_conv{'_G' if key == 'gam' else ''})")
        out(f"{'run':<10} " + " ".join(f"{'h=' + str(h):>9}" for h in HS) + "   observed orders")
        for (order, lab), row in tab.items():
            out(f"{lab:<10} " + fmt_row([row.get(h, np.nan) for h in HS]) + "   "
                + " ".join(f"{p:5.2f}" for p in orders(row)))
        out("ratios (h = " + ", ".join(map(str, HS)) + "):")
        for num, den in ((("4", "E4"), ("4", "C4h-βKO")), (("4", "E4c-βKO"), ("4", "C4h-βKO")),
                         (("4", "E4"), ("4", "E4c-βKO")),
                         (("6", "E6"), ("6", "C6h-βKO")), (("6", "E6c-βKO"), ("6", "C6h-βKO")),
                         (("6", "C6h"), ("6", "C6h-βKO"))):
            n, d = (int(num[0]), num[1]), (int(den[0]), den[1])
            out(f"  {num[1]:>8} / {den[1]:<8} " + fmt_row(ratios(tab, n, d), "{:9.2f}"))
        if key == "gam":
            out('[text: "All runs converge up to h=0.01"; "C6h-bKO is 1.6-4.4x below E6 at every'
                ' resolution"]')
        else:
            out('[text: C4h-bKO "between 50 and 70 times" below E4; "about a factor of 8" below'
                ' E4c-bKO (Summary: "about 7 ... and 8-9"); C6h-bKO "equals E6 at h=0.04 and is'
                ' 2 to 3 times more accurate at h=0.03 and 0.02"]')
            roundoff(tab)


def roundoff(tab):
    v = [tab[6, lab][0.01] for lab in ("E6", "E6c-βKO", "C6h", "C6h-βKO") if 0.01 in tab[6, lab]]
    out(f"round-off: sixth order ||H||_AH at h=0.01 = " + ", ".join(f"{x:.2e}" for x in v)
        + f"; geometric mean {np.exp(np.mean(np.log(v))):.2e}")
    out('[text: round-off "~1.1e-11 (0.01/h)^2", estimated from the h=0.01 plateau]')


def dt_check():
    head("Time-step check: cfl 0.05 vs 0.1 (rf16; not quoted in the text)")
    for cfg, kind, half in (("E4", "std", "rf16_cfl05base"), ("E6", "std", "rf16_cfl05base"),
                            ("C4h", "bko", "rf16_cfl05"), ("C6h", "bko", "rf16_cfl05")):
        for lev in ("1", "2"):
            a, b = norms(run_dir(cfg, lev, kind)), norms(RF / half / f"{cfg}_{lev}")
            if a is None or b is None:
                continue
            x, y = a["ham_ah"][-1], b["ham_ah"][-1]
            out(f"{cfg}{'-bKO' if kind == 'bko' else '':5} h={LEV[lev]}: ||H||_AH(t=50) "
                f"cfl0.1 {x:.3e}, cfl0.05 {y:.3e}, rel. diff {abs(x - y) / y:.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--out", help="also write the report to this file")
    args = ap.parse_args()
    for f in (resolution, kink, sigma_eff, ham_t, convergence, dt_check):
        f()
    if args.out:
        with open(args.out, "w") as fh:
            fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
