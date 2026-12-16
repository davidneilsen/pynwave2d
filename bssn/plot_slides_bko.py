#!/usr/bin/env python3
"""Figures for the shift-weighted KO results (slides, 2026-12-11 update).

Writes into papers/puncture_notes/slides_2026-12-11/figs:
  bko_damping.png   damping of the lopsided E6 stencil vs KO8, and sigma_eff(r)
  bko_conv.png      horizon-window ||H|| at t = 50 vs h, 4th and 6th order
  bko_ham_t_4th.png ||H||(t), horizon window, h = 0.04 and 0.02 (4th order)
  bko_ham_t_6th.png same, 6th order
Runs: RFBSSN/runs/{rf1, rf2, rf10, rf13, rf13base}.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from window_norms import window_norms  # noqa: E402

OUT = HERE / "papers/puncture_notes/slides_2026-12-11/figs"
OUT.mkdir(parents=True, exist_ok=True)
RF = HERE.parent / "RFBSSN/runs"
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "legend.fontsize": 10})

LEV = {"1": 0.04, "h0.03": 0.03, "2": 0.02, "3": 0.01}

# run label -> (campaign per level, dir config name, colour, linestyle-weight)
def src(cfg, lev, kind):
    """Directory of a run. kind: 'std' (baseline campaigns) or 'bko' (rf13)."""
    if kind == "bko":
        return RF / "rf13" / f"{cfg}_{lev}"
    if lev == "h0.03":
        return RF / "rf13base" / f"{cfg}_{lev}"
    camp = {"E4": "rf1", "E6": "rf1", "C4h": "rf1", "C6h": "rf1", "C4hm": "rf2",
            "C6hm": "rf2", "E4cm": "rf10", "E6cm": "rf10"}[cfg]
    return RF / camp / f"{cfg}_{lev}"


SETS = {
    4: [("E4 (standard)", "E4", "std", "tab:red", 2.0),
        ("E4c + βKO (control)", "E4c", "bko", "0.45", 2.0),
        ("C4h (centred, old)", "C4h", "std", "#f2c48d", 1.5),
        ("C4hm (masked upwind)", "C4hm", "std", "tab:purple", 1.8),
        ("C4h + βKO", "C4h", "bko", "tab:orange", 2.6)],
    6: [("E6 (standard)", "E6", "std", "tab:blue", 2.0),
        ("E6c + βKO (control)", "E6c", "bko", "0.45", 2.0),
        ("C6h (centred, old)", "C6h", "std", "#f2c48d", 1.5),
        ("C6hm (masked upwind)", "C6hm", "std", "tab:purple", 1.8),
        ("C6h + βKO", "C6h", "bko", "tab:orange", 2.6)],
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def norms(p):
    return window_norms(p) if p.exists() else None


def damping_fig():
    th = np.linspace(0, np.pi, 400)
    off = range(-2, 5)
    c = np.array([2, -24, -35, 80, -30, 8, -1]) / 60
    S = sum(cj * np.exp(1j * o * th) for cj, o in zip(c, off))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    b = 0.2
    ax.plot(th / np.pi, 0.1 * np.sin(th / 2) ** 8, color="0.45", lw=2, label="KO8, σ = 0.1 (all runs)")
    ax.plot(th / np.pi, -b * S.real, color="tab:blue", lw=2,
            label="lopsided E6 advection, |β| = 0.2")
    ax.plot(th / np.pi, (32 / 15) * b * np.sin(th / 2) ** 8, "k:", lw=2,
            label="KO8 with σ = (32/15)|β|")
    ax.set_xlabel(r"wavenumber $kh/\pi$")
    ax.set_ylabel(r"damping rate $\times\,h$")
    ax.set_title("Upwinding = centred + KO8 with σ ∝ |β|")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper left")
    ax = axs[1]
    d = np.load(RF / "rf11/E6_2/final_state.npz")
    r, beta = d["r"], d["beta"]
    s = r > 0
    ax.plot(r[s], np.abs(beta[s]), color="k", lw=2, label=r"$|\beta^r|$ at $t = 50M$")
    ax.plot(r[s], 0.1 + (32 / 15) * np.abs(beta[s]), color="tab:blue", lw=2,
            label=r"E6 effective $\sigma = 0.1 + \frac{32}{15}|\beta|$")
    ax.axhline(0.1, color="0.45", lw=2, ls="--", label="CFD runs: σ = 0.1")
    ax.axvline(1.34, color="0.6", lw=1, ls=":")
    ax.text(1.4, 0.55, r"$r_{\rm AH}$", color="0.4")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 50)
    ax.set_ylim(0, 0.65)
    ax.set_xlabel(r"$r/M$")
    ax.set_title("Where the extra dissipation acts")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper right")
    save(fig, "bko_damping")


def conv_fig():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, order in zip(axs, (4, 6)):
        for lab, cfg, kind, col, lw in SETS[order]:
            hs, ys = [], []
            for lev, h in LEV.items():
                w = norms(src(cfg, lev, kind))
                if w is None or w["time"][-1] < 49:
                    continue
                hs.append(h)
                ys.append(w["ham_ah"][-1])
            ax.loglog(hs, ys, "o-", color=col, lw=lw, ms=6, label=lab)
        hr = np.array([0.04, 0.01])
        y0 = 2e-7 if order == 4 else 2e-9
        ax.loglog(hr, y0 * (hr / 0.04) ** order, "k--", lw=1)
        ax.text(0.021, y0 * (0.021 / 0.04) ** order * 2.2, f"$h^{order}$")
        if order == 6:
            # round-off floor of H ~ eps/h^2, anchored at the h = 0.01 plateau (1.1e-11)
            hf = np.array([0.01, 0.04])
            ax.loglog(hf, 1.1e-11 * (0.01 / hf) ** 2, color="0.6", lw=6, alpha=0.35, zorder=0)
            ax.text(0.0235, 5.5e-13, r"round-off floor $\approx 1.1\times10^{-11}(0.01/h)^2$",
                    fontsize=9, color="0.35", ha="center")
        ax.set_xlabel("h")
        ax.set_xticks([0.01, 0.02, 0.03, 0.04])
        ax.set_xticklabels(["0.01", "0.02", "0.03", "0.04"])
        ax.minorticks_off()
        ax.set_title(f"{order}th order: ‖H‖ at t = 50, horizon window")
        ax.grid(True, alpha=0.35, which="both")
        ax.legend(loc="lower right" if order == 4 else "upper left", fontsize=9)
    axs[0].set_ylabel(r"$\|\mathcal{H}\|_{\rm AH}$")
    axs[0].set_ylim(3e-13, 3e-6)
    save(fig, "bko_conv")


def ham_t_fig(order):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, lev in zip(axs, ("1", "2")):
        for lab, cfg, kind, col, lw in SETS[order]:
            w = norms(src(cfg, lev, kind))
            if w is None:
                continue
            ax.semilogy(w["time"], w["ham_ah"], color=col, lw=lw, label=lab)
        ax.set_title(f"h = {LEV[lev]:g}")
        ax.set_xlabel(r"$t/M$")
        ax.grid(True, alpha=0.35)
        ax.set_xlim(0, 50)
    axs[0].set_ylabel(r"$\|\mathcal{H}\|_{\rm AH}$")
    axs[0].legend(loc="upper right", fontsize=9)
    save(fig, f"bko_ham_t_{order}th")


if __name__ == "__main__":
    damping_fig()
    conv_fig()
    ham_t_fig(4)
    ham_t_fig(6)
    print("figures in", OUT)
