#!/usr/bin/env python3
"""
plot_puncture_section.py

Figures for the CFD paper's puncture section (RFBSSN, shift-weighted KO).
Writes papers/overleaf/687f1e176bdb28fa5bf57c40/figures/puncture_*.pdf:

  puncture_profiles   alpha, chi on [-10, 10] at several times (C4h-bKO, h = 0.02)
  puncture_kink       static kink test: (a) plain operators; (b) C4h core sizes
  puncture_upwind_ko  lopsided E6 = centred + KO8(sigma = 32/15 |beta|); sigma_eff(r)
  puncture_conv       ||H||_AH at t = 50 vs h, 4th and 6th order, with fair controls
  puncture_conv_G     ||G^r||_AH at t = 50 vs h (connection constraint, no 2nd derivatives)
  puncture_ham_t      ||H||_AH(t), h = 0.04 and 0.02, 4th and 6th order
  puncture_ham_r      |H|(r) at t = 0, 10, 50 (h = 0.02)

Runs: RFBSSN/runs/{rf1, rf2, rf11, rf13, rf13base}.  "-bKO" = ko_shift = 1
(sigma = 0.1 + c_p |beta|).
Usage: python plot_puncture_section.py [--only conv ham_t ...]
(PUNCTURE_RUNS / PUNCTURE_FIGS override the run and figure directories.)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from window_norms import window_norms, read_curve, curve_files, read_rah  # noqa: E402

# Environment overrides, e.g. to rebuild from the reproducibility archive:
#   PUNCTURE_RUNS=<archive>/runs PUNCTURE_FIGS=<dir> python plot_puncture_section.py
OUT = Path(os.environ.get("PUNCTURE_FIGS", HERE / "papers/overleaf/687f1e176bdb28fa5bf57c40/figures"))
RF = Path(os.environ.get("PUNCTURE_RUNS", HERE.parent / "RFBSSN/runs"))
LEV = {"1": 0.04, "h0.03": 0.03, "2": 0.02, "3": 0.01}
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "legend.fontsize": 10,
                     "mathtext.fontset": "dejavusans"})

# APS lettering: >= 2 mm (~8 pt) at printed size.  Single-column figures are drawn
# 8 in wide and printed at 3.4 in (x0.425); two-column figures 13 in -> 7.06 in (x0.54).
# Sizes below are native points: (tick, axis label, legend) ~ (8, 9, 7) pt printed.
FS1 = dict(tick=19, label=21, legend=17)   # single column
FS2 = dict(tick=15, label=17, legend=13)   # two column (figure*)


def panel_label(ax, s, fs, loc="ul", x=None):
    """(a), (b) label inside the axes; loc = ul, ur, ll, lr (x overrides the inset)."""
    x0, ha = (0.015, "left") if loc[1] == "l" else (0.985, "right")
    x = x0 if x is None else x
    y, va = (0.97, "top") if loc[0] == "u" else (0.04, "bottom")
    ax.text(x, y, s, transform=ax.transAxes, fontsize=fs, va=va, ha=ha,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5), zorder=10)


COL = {"E4": "tab:red", "E6": "tab:blue", "ctl": "0.45", "Cold": "#a6dba0",
       "C": "#238b45", "A": "tab:green", "C6_kink": "#74c476"}


def run_dir(cfg, lev, kind):
    """kind 'bko': rf13 (ko_shift = 1); 'std': baselines (rf1, rf2, rf13base)."""
    if kind == "bko":
        return RF / "rf13" / f"{cfg}_{lev}"
    if lev == "h0.03":
        return RF / "rf13base" / f"{cfg}_{lev}"
    camp = {"E4": "rf1", "E6": "rf1", "C4h": "rf1", "C6h": "rf1", "A4h": "rf1",
            "C4hm": "rf2", "C6hm": "rf2"}[cfg]
    return RF / camp / f"{cfg}_{lev}"


# label, config, kind, colour, linewidth
SETS = {
    4: [("E4", "E4", "std", COL["E4"], 2.0),
        ("E4c-βKO (control)", "E4c", "bko", COL["ctl"], 2.0),
        ("C4h", "C4h", "std", COL["Cold"], 1.6),
        ("C4h-βKO", "C4h", "bko", COL["C"], 2.6)],
    6: [("E6", "E6", "std", COL["E4"], 2.0),   # explicit = red in ham_t/conv (blue too close to green)
        ("E6c-βKO (control)", "E6c", "bko", COL["ctl"], 2.0),
        ("C6h", "C6h", "std", COL["Cold"], 1.6),
        ("C6h-βKO", "C6h", "bko", COL["C"], 2.6)],
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def norms(p):
    if not p.exists():
        return None
    w = window_norms(p)
    return w if w["time"][-1] > 49 else None


def snapshots(run, names):
    out = {}
    for f in curve_files(run):
        t, d = read_curve(f, set(names))
        if abs(t - round(t)) < 1e-6:
            out[round(t)] = d
    return out


# ---------------------------------------------------------------- F1
def fig_profiles(times=(0, 5, 10, 20, 50)):
    run = RF / "rf13/C4h_2"
    snaps = snapshots(run, ["alpha", "dchi"])
    tc, rah = read_rah(run)
    fig, axs = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    cmap = plt.cm.viridis
    for j, t in enumerate(times):
        c = cmap(j / (len(times) - 1))
        x, a = snaps[t]["alpha"]
        _, dchi = snaps[t]["dchi"]
        s = np.abs(x) < 10
        axs[0].plot(x[s], a[s], color=c, lw=1.8, label=f"$t={t}M$")
        axs[1].plot(x[s], 1.0 - dchi[s], color=c, lw=1.8)
    ra = rah[np.argmin(np.abs(tc - 50))]
    for ax in axs:
        ax.axvline(0, color="0.3", lw=0.8, ls=":")
        for sgn in (-1, 1):
            ax.axvline(sgn * ra, color="0.6", lw=2.0, ls="--")
        ax.grid(True, alpha=0.4)
        ax.set_xlim(-10, 10)
    axs[0].text(ra + 0.15, 0.05, r"$r_{\rm AH}(50M)$", color="0.4", fontsize=FS1["label"])
    axs[0].set_ylabel(r"$\alpha$", fontsize=FS1["label"] + 2)
    axs[1].set_ylabel(r"$\chi$", fontsize=FS1["label"] + 2)
    axs[1].set_xlabel(r"$r/M$", fontsize=FS1["label"])
    for ax, s in zip(axs, "ab"):
        ax.tick_params(labelsize=FS1["tick"])
        panel_label(ax, f"({s})", FS1["label"], "ll")
    axs[1].set_xticks([-10, -5, 0, 5, 10])
    axs[0].legend(ncol=5, frameon=False, fontsize=14, loc="upper center",
                  bbox_to_anchor=(0.5, 1.28), handlelength=1.5, columnspacing=1.2)
    save(fig, "puncture_profiles")


# ---------------------------------------------------------------- F2
def fig_kink():
    import static_deriv_tests as sdt
    r = sdt.grid(2)
    h = r[1] - r[0]
    fig, axs = plt.subplots(2, 1, figsize=(8, 6.6), sharex=True)
    ax = axs[0]
    for name, c in [("E4", COL["E4"]), ("E6", COL["E6"]),
                    ("C4", COL["C"]), ("C6", COL["C6_kink"])]:
        D1, D2 = sdt.operators(r, name)
        rp, c1, *_ = sdt.contamination(r, D1, D2, 1)
        n = np.arange(rp.size)
        ax.semilogy(n, np.abs(c1) + 1e-300, color=c, lw=2, label=name)
    ax.legend(ncol=2, fontsize=13, loc="upper right")
    cmap = plt.get_cmap("viridis")
    for ax, name, lab in ((axs[1], "C4h", "(b) C4h"),):
        D1, D2 = sdt.operators(r, name[:-1])
        rp, c1, *_ = sdt.contamination(r, D1, D2, 1)
        n = np.arange(rp.size)
        ax.semilogy(n, np.abs(c1) + 1e-300, "k--", lw=1.5, label=f"{name[:-1]} (no core)")
        for j, npts in enumerate((2, 3, 4, 6)):
            core = (npts - 0.5) * h
            D1, D2 = sdt.operators(r, name, (core, core))
            rp, c1, *_ = sdt.contamination(r, D1, D2, 1)
            if npts == 6:   # the result: brick red (tab:red, as E4 in panel a), on top
                kw = dict(color=COL["E4"], lw=3.0, zorder=5)
            else:
                kw = dict(color=cmap(j / 3.6), lw=1.8)
            ax.semilogy(n, np.abs(c1) + 1e-300, label=f"core {npts} points", **kw)
        ax.legend(ncol=2, fontsize=12, loc="upper right")
    for ax in axs:
        ax.set_xlim(0, 70)
        ax.set_ylim(1e-14, 1)
        ax.grid(True, alpha=0.35)
        ax.tick_params(labelsize=FS1["tick"])
    axs[0].set_ylabel(r"$|D_1 f - D_1 f_{\rm s}|$", fontsize=FS1["label"])
    axs[1].set_ylabel(r"Hybrid $|D_1 f - D_1 f_{\rm s}|$", fontsize=FS1["label"])
    for ax, s in zip(axs, "ab"):
        panel_label(ax, f"({s})", FS1["label"], "ll", x=0.07)   # clear of the origin spikes
    axs[1].set_xlabel("grid points from the puncture", fontsize=FS1["label"])
    save(fig, "puncture_kink")


# ---------------------------------------------------------------- F3
def fig_upwind_ko():
    th = np.linspace(0, np.pi, 400)
    c = np.array([2, -24, -35, 80, -30, 8, -1]) / 60
    S = sum(cj * np.exp(1j * o * th) for cj, o in zip(c, range(-2, 5)))
    fig, axs = plt.subplots(2, 1, figsize=(8, 6.6))
    ax = axs[0]
    b = 0.2
    ax.plot(th / np.pi, 0.1 * np.sin(th / 2) ** 8, color=COL["ctl"], lw=2, label=r"KO8, $\sigma=0.1$")
    ax.plot(th / np.pi, -b * S.real, color=COL["E6"], lw=2.5,
            label=r"upwinded E6 advection, $|\beta|=0.2$")
    ax.plot(th / np.pi, (32 / 15) * b * np.sin(th / 2) ** 8, "k:", lw=2,
            label=r"KO8, $\sigma=\frac{32}{15}|\beta|$")
    ax.set_xlabel(r"$kh/\pi$", fontsize=FS1["label"])
    ax.set_ylabel(r"damping rate $\times h$", fontsize=FS1["label"])
    ax.tick_params(labelsize=FS1["tick"])
    panel_label(ax, "(a)", FS1["label"], "lr")
    ax.legend(loc="upper left", fontsize=13)
    ax.grid(True, alpha=0.35)
    ax = axs[1]
    d = np.load(RF / "rf11/E6_2/final_state.npz")
    r, beta = d["r"], d["beta"]
    s = r > 0
    ax.plot(r[s], np.abs(beta[s]), color="k", lw=2, label=r"$|\beta^r|$ at $t=50M$")
    ax.plot(r[s], 0.1 + (32 / 15) * np.abs(beta[s]), color=COL["E6"], lw=2,
            label=r"effective $\sigma$ of E6")
    ax.axhline(0.1, color=COL["ctl"], lw=2, ls="--", label=r"centered CFD, $\sigma=0.1$")
    ax.axvline(1.34, color="0.6", lw=2.5, ls=":")
    ax.text(1.42, 0.31, r"$r_{\rm AH}$", color="0.4", fontsize=FS1["label"])
    ax.set_xscale("log")
    ax.set_xlim(0.1, 50)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(r"$r/M$", fontsize=FS1["label"])
    ax.set_ylabel("Effective dissipation", fontsize=FS1["label"])
    ax.tick_params(labelsize=FS1["tick"])
    panel_label(ax, "(b)", FS1["label"])
    ax.legend(loc="upper right", fontsize=13)
    ax.grid(True, alpha=0.35)
    save(fig, "puncture_upwind_ko")


# ---------------------------------------------------------------- F4
def fig_conv(key="ham"):
    """||H||_AH (key 'ham') or ||G^r||_AH (key 'gam') at t = 50 against h."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
    for ax, order in zip(axs, (4, 6)):
        for lab, cfg, kind, col, lw in SETS[order]:
            hs, ys = [], []
            for lev, h in LEV.items():
                w = norms(run_dir(cfg, lev, kind))
                if w is not None:
                    hs.append(h)
                    ys.append(w[f"{key}_ah"][-1])
            if hs:
                ax.loglog(hs, ys, "o-", color=col, lw=lw, ms=6, label=lab)
        hr = np.array([0.04, 0.01])
        y0 = {"ham": {4: 2e-7, 6: 2e-9}, "gam": {4: 1e-7, 6: 2e-10}}[key][order]
        ax.loglog(hr, y0 * (hr / 0.04) ** order, "k--", lw=1)
        below = key == "gam" and order == 6     # above the line it sits on the curves
        ax.text(0.021, y0 * (0.021 / 0.04) ** order * (0.12 if below else 2.2), f"$h^{order}$",
                fontsize=FS2["legend"])
        if order == 6 and key == "ham":
            hf = np.array([0.01, 0.04])
            ax.loglog(hf, 1.1e-11 * (0.01 / hf) ** 2, color="0.6", lw=6, alpha=0.35, zorder=0)
            ax.text(0.0235, 5.5e-13, r"round-off $\approx 1.1\times10^{-11}(0.01/h)^2$",
                    fontsize=FS2["legend"] - 1, color="0.35", ha="center")
        ax.set_xticks([0.01, 0.02, 0.03, 0.04])
        ax.set_xticklabels(["0.01", "0.02", "0.03", "0.04"])
        ax.minorticks_off()
        ax.set_xlabel(r"$h$", fontsize=FS2["label"])
        ax.tick_params(labelsize=FS2["tick"])
        ax.grid(True, alpha=0.35)
        ax.legend(loc="lower right" if order == 4 else "upper left", fontsize=FS2["legend"])
        panel_label(ax, f"({'a' if order == 4 else 'b'})", FS2["label"],
                    "ul" if order == 4 else "lr")
    sym = {"ham": r"\mathcal{H}", "gam": r"\mathcal{G}^r"}[key]
    axs[0].set_ylabel(rf"$\|{sym}\|_{{\rm AH}}$ at $t=50M$", fontsize=FS2["label"])
    axs[0].set_ylim(*{"ham": (1e-13, 3e-6), "gam": (1e-14, 3e-6)}[key])
    save(fig, "puncture_conv" if key == "ham" else "puncture_conv_G")


# ---------------------------------------------------------------- F5
def fig_ham_t(lev="2"):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for i, order in enumerate((4, 6)):
        ax = axs[i]
        for lab, cfg, kind, col, lw in SETS[order]:
            if cfg.startswith("A"):
                continue
            p = run_dir(cfg, lev, kind)
            if not p.exists():
                continue
            w = window_norms(p)
            ax.semilogy(w["time"], w["ham_ah"], color=col, lw=lw, label=lab)
        ax.grid(True, alpha=0.35)
        ax.set_xlim(0, 50)
        ax.set_xlabel(r"$t/M$", fontsize=FS2["label"])
        ax.set_ylabel(r"$\|\mathcal{H}\|_{\rm AH}$", fontsize=FS2["label"])
        ax.tick_params(labelsize=FS2["tick"])
        panel_label(ax, f"({'ab'[i]})", FS2["label"])
        ax.legend(loc="lower left" if order == 4 else "upper right", fontsize=12)
    fig.tight_layout()
    save(fig, "puncture_ham_t")


# ---------------------------------------------------------------- F6
def fig_ham_r(times=(0, 10, 50)):
    fig, axs = plt.subplots(2, 1, figsize=(8, 6.6), sharex=True)
    cmap = plt.cm.viridis
    for ax, (order, pair) in zip(axs, ((4, [("E4", "E4", "std"), ("C4h-βKO", "C4h", "bko")]),
                                       (6, [("E6", "E6", "std"), ("C6h-βKO", "C6h", "bko")]))):
        for k, (lab, cfg, kind) in enumerate(pair):
            run = run_dir(cfg, "2", kind)
            snaps = snapshots(run, ["ham"])
            tc, rah = read_rah(run)
            for j, t in enumerate(times):
                c = cmap(j / (len(times) - 1) * 0.85)
                x, y = snaps[t]["ham"]
                s = (x > 0) & (x < 10) & (y != 0.0)
                ax.semilogy(x[s], np.abs(y[s]), "-" if k == 0 else "--", color=c, lw=1.5)
                if k == 0:
                    ra = rah[int(np.argmin(np.abs(tc - t)))]
                    ax.plot([ra], [1.0], marker="v", color=c, ms=8,
                            transform=ax.get_xaxis_transform(), clip_on=False)
        h_t = [Line2D([], [], color=cmap(j / (len(times) - 1) * 0.85), lw=2, label=f"$t={t}M$")
               for j, t in enumerate(times)]
        h_o = [Line2D([], [], color="k", ls="-" if k == 0 else "--", lw=1.6, label=lab)
               for k, (lab, _, _) in enumerate(pair)]
        l1 = ax.legend(handles=h_t, loc="upper right", fontsize=12, frameon=False)
        ax.add_artist(l1)
        ax.legend(handles=h_o, loc="upper right", bbox_to_anchor=(0.76, 1.0), fontsize=12, frameon=False)
        ax.set_ylabel(r"$|\mathcal{H}|$", fontsize=17)
        ax.tick_params(labelsize=14)
        ax.set_title(f"({'a' if order == 4 else 'b'}) {order}th order, $h=0.02$")
        ax.grid(True, alpha=0.35)
        ax.set_xlim(0, 10)
        ax.set_ylim(bottom=1e-13)
    axs[1].set_xlabel(r"$r/M$", fontsize=17)
    save(fig, "puncture_ham_r")


FIGS = {"profiles": fig_profiles, "kink": fig_kink, "upwind_ko": fig_upwind_ko,
        "conv": fig_conv, "conv_G": lambda: fig_conv("gam"), "ham_t": fig_ham_t, "ham_r": fig_ham_r}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=list(FIGS))
    a = ap.parse_args()
    for k in a.only:
        FIGS[k]()
