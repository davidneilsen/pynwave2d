#!/usr/bin/env python3
"""Figures for the 2026-12-11 collaborator slides (papers/puncture_notes/slides_2026-12-11)."""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from window_norms import read_curve, curve_files, read_rah  # noqa: E402
import static_deriv_tests as sdt  # noqa: E402

OUT = HERE / "papers/puncture_notes/slides_2026-12-11/figs"
OUT.mkdir(parents=True, exist_ok=True)
RF = HERE.parent / "RFBSSN/runs"
COL = {"E4": "tab:red", "E6": "tab:blue", "A4": "tab:green", "C4": "tab:orange",
       "C6": "tab:orange", "A6": "tab:green", "cen": "0.55"}
LS = {1: ":", 2: "--", 3: "-"}
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "legend.fontsize": 10})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def snap(run, t_want, fields):
    fs = curve_files(run)
    best = None
    for f in fs:
        t, d = read_curve(f, fields)
        if best is None or abs(t - t_want) < abs(best[0] - t_want):
            best = (t, d)
    return best


def kink_figs():
    r = sdt.grid(2)
    h = r[1] - r[0]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for name, c in [("E4", COL["E4"]), ("E6", COL["E6"]), ("A4", COL["A4"]),
                    ("C4", COL["C4"]), ("C6", "tab:purple")]:
        D1, _ = sdt.operators(r, name)
        rp, c1, c2, t1, t2 = sdt.contamination(r, D1, None or D1, 1) if False else \
            sdt.contamination(r, D1, sdt.operators(r, name)[1], 1)
        n = np.arange(rp.size)
        ax.semilogy(n, np.abs(c1) + 1e-300, color=c, lw=2, label=name)
        if name == "C4":
            ax.semilogy(n, np.abs(t1), ":", color=c, lw=1.5, label="C4 truncation (smooth f)")
    ax.set_xlim(0, 70)
    ax.set_ylim(1e-14, 1)
    ax.set_xlabel("grid points from the puncture")
    ax.set_ylabel(r"$|D_1 f - D_1 f_{\rm smooth}|$")
    ax.set_title(r"Kink error, $f=|r|\,e^{-r^2/4}$, $h=0.02$")
    ax.grid(True, alpha=0.35)
    ax.legend(ncol=2)
    save(fig, "kink_pure")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, name in zip(axs, ("C4h", "C6h")):
        pure = name[:-1]
        D1, D2 = sdt.operators(r, pure)
        rp, c1, *_ = sdt.contamination(r, D1, D2, 1)
        n = np.arange(rp.size)
        ax.semilogy(n, np.abs(c1) + 1e-300, "k--", lw=1.5, label=f"{pure} (no core)")
        for j, npts in enumerate((2, 3, 4, 6)):
            core = (npts - 0.5) * h
            D1, D2 = sdt.operators(r, name, (core, core))
            rp, c1, *_ = sdt.contamination(r, D1, D2, 1)
            ax.semilogy(n, np.abs(c1) + 1e-300, color=cmap(j / 3.6), lw=2,
                        label=f"core {npts} points")
        ax.set_xlim(0, 60)
        ax.set_ylim(1e-14, 1)
        ax.set_xlabel("grid points from the puncture")
        ax.set_title(f"{name}, D1, h = 0.02")
        ax.grid(True, alpha=0.35)
    axs[0].set_ylabel("|kink error|")
    axs[1].legend()
    save(fig, "kink_hybrid")


def gauge_fig():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
    for t, ls in ((10, "--"), (50, "-")):
        tb, db = snap(HERE / "puncture/c2/E4_2", t, {"alpha", "grr"})
        tr, dr = snap(RF / "rf1/E4_2", t, {"alpha", "ha"})
        for ax, (x, y), lab in ((axs[0], db["alpha"], "bssn"), (axs[1], db["grr"], "bssn")):
            s = (x > 0) & (x < 8)
            ax.plot(x[s], y[s], ls, color="tab:red", lw=2)
        x, y = dr["alpha"]
        s = (x > 0) & (x < 8)
        axs[0].plot(x[s], y[s], ls, color="tab:blue", lw=2)
        x, y = dr["ha"]
        axs[1].plot(x[s], 1 + y[s], ls, color="tab:blue", lw=2)
    axs[0].set_ylabel(r"$\alpha$")
    axs[1].set_ylabel(r"$\bar g_{rr}$")
    for ax in axs:
        ax.set_xlabel("r / M")
        ax.grid(True, alpha=0.35)
    h = [Line2D([], [], color="tab:red", lw=2, label="bssn (Brown driver)"),
         Line2D([], [], color="tab:blue", lw=2, label="RFBSSN (covariant driver)"),
         Line2D([], [], color="k", ls="--", label="t = 10"),
         Line2D([], [], color="k", ls="-", label="t = 50")]
    axs[1].legend(handles=h, loc="upper right")
    axs[1].set_yscale("log")
    save(fig, "gauge_compare")


def rf_ham_r():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    runs = [("E4", RF / "rf1/E4_1", COL["E4"], "-"),
            ("C4h centred", RF / "rf1/C4h_1", COL["cen"], "-"),
            ("C4hm masked upwind", RF / "rf2/C4hm_1", COL["C4"], "-")]
    for ax, t in zip(axs, (10, 50)):
        for lab, run, c, ls in runs:
            tt, d = snap(run, t, {"ham"})
            x, y = d["ham"]
            s = (x > 0) & (x < 10) & (y != 0)
            ax.semilogy(x[s], np.abs(y[s]), ls, color=c, lw=1.4, label=lab)
        rah = read_rah(RF / "rf1/E4_1")
        ax.axvspan(0, 0.5, color="0.88", zorder=0)
        ax.set_title(f"RFBSSN, h = 0.04, t = {t}")
        ax.set_xlabel("r / M")
        ax.grid(True, alpha=0.35)
        ax.set_ylim(1e-12, 1)
    axs[0].set_ylabel("|H|")
    axs[0].legend(loc="upper right")
    save(fig, "rf_ham_r_L1")


def rf_ham_t():
    import csv

    def load(run):
        with open(Path(run) / "window_norms.csv") as f:
            rows = list(csv.DictReader(f))
        return (np.array([float(r["time"]) for r in rows]),
                np.array([float(r["ham_ah"]) for r in rows]))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    sets = [[("E4", "rf1/E4", COL["E4"]), ("C4h centred", "rf1/C4h", COL["cen"]),
             ("C4hm masked", "rf2/C4hm", COL["C4"])],
            [("E6", "rf1/E6", COL["E6"]), ("C6h centred", "rf1/C6h", COL["cen"]),
             ("C6hm masked", "rf2/C6hm", COL["C6"])]]
    for ax, st, title in zip(axs, sets, ("4th order", "6th order")):
        for lab, run, c in st:
            for L in (1, 2, 3):
                p = RF / f"{run}_{L}"
                if not (p / "window_norms.csv").exists():
                    continue
                t, y = load(p)
                ax.semilogy(t, y, LS[L], color=c, lw=1.8)
        ax.set_title(f"RFBSSN, {title}")
        ax.set_xlabel("t / M")
        ax.grid(True, alpha=0.35)
        h = [Line2D([], [], color=c, lw=2, label=l) for l, _, c in st]
        h += [Line2D([], [], color="k", ls=LS[L], label=f"h = {0.08 / 2**L:g}") for L in (1, 2, 3)]
        ax.legend(handles=h, fontsize=9, ncol=2, loc="upper right")
    axs[0].set_ylabel(r"$\|H\|$, $r_{AH}<|r|<50$")
    axs[0].set_ylim(1e-13, 1e-3)
    save(fig, "rf_ham_t")


def rf_core6_t():
    """C4h6m (ME6 core, E6 masked upwind) vs C4hm and E4: ||H|| vs t in
    both windows, h = 0.04, 0.02 (0.01 when finished).  Window norms are
    computed (and cached) only for runs that reached t = 50."""
    from window_norms import window_norms
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    sets = [("E4", "rf1/E4", COL["E4"]), ("C4hm (ME4 core)", "rf2/C4hm", COL["C4"]),
            ("C4h6m (ME6 core)", "rf4/C4h6m", "#6B4E9B"),
            ("E4h6m (E4 + ME6 core)", "rf7/E4h6m", "0.45")]
    have = set()
    for ax, key, title in zip(axs, ("ham_ah", "ham_fix"),
                              (r"horizon window $r_{AH}<|r|<50$", r"fixed window $5<|r|<50$")):
        for lab, run, c in sets:
            for L in (1, 2, 3):
                p = RF / f"{run}_{L}"
                try:   # skip unfinished runs before computing norms
                    last = (p / "bssn_constraints.dat").read_text().strip().splitlines()[-1]
                    if float(last.split(",")[0]) < 50 - 1e-6:
                        continue
                    w = window_norms(p)
                except (OSError, ValueError, IndexError):
                    continue
                ax.semilogy(w["time"], w[key], LS[L], color=c, lw=1.8)
                have.add(lab)
        ax.set_title(f"RFBSSN 4th order, {title}", fontsize=11)
        ax.set_xlabel("t / M")
        ax.grid(True, alpha=0.35)
    h = [Line2D([], [], color=c, lw=2, label=l) for l, _, c in sets if l in have]
    h += [Line2D([], [], color="k", ls=LS[L], label=f"h = {0.08 / 2**L:g}") for L in (1, 2, 3)]
    axs[1].legend(handles=h, fontsize=9, ncol=2, loc="upper right")
    axs[0].set_ylabel(r"$\|H\|$")
    axs[0].set_ylim(1e-12, 1e-5)
    save(fig, "rf_core6_t")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["core6"]:
        rf_core6_t()
        raise SystemExit
    kink_figs()
    gauge_fig()
    rf_ham_r()
    rf_ham_t()
    rf_core6_t()
    print("wrote", OUT)
