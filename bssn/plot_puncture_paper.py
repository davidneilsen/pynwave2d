#!/usr/bin/env python3
"""
plot_puncture_paper.py

Figures for the CFD paper's puncture section, in the style of the paper's
other test figures (log error vs time, one color per operator, line style
per resolution, split legend).  Norms are window-length-normalized rms
constraint violations from window_norms.py, in either window:
  ah  : r_AH(t) < |r| < 50,   fix : 5 < |r| < 50.

Usage:
    python plot_puncture_paper.py --out papers/puncture_notes/brown_figures
    python plot_puncture_paper.py --out /tmp/x --set pure    # sigma 0.4 pure CFD
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from window_norms import window_norms

HERE = Path(__file__).resolve().parent
P = HERE / "puncture"

# paper colors: A green, C orange, E4 red, E6 blue
COLORS = {"A4": "tab:green", "C4": "tab:orange", "E4": "tab:red",
          "C6": "tab:orange", "A6": "tab:green", "E6": "tab:blue",
          "Ccen": "0.55"}   # centred hybrid, when shown next to the masked one
LSTYLE = {1: ":", 2: "--", 3: "-"}
DX0 = 0.08

# Run sets: label -> (run dir prefix, color key, is_cfd)
SETS = {
    # paper configuration: sigma 0.1, hybrid width 0.5
    "hybrid": {
        "4th": [("A4h", P / "c6w50/A4h", "A4", True),
                ("C4h", P / "c6w50/C4h", "C4", True),
                ("E4", P / "c2/E4", "E4", False)],
        "6th": [("C6h", P / "c6w50/C6h", "C6", True),
                ("E6", P / "c2/E6", "E6", False)],
        "sigma": 0.1,
    },
    # pure CFD everywhere, sigma 0.4
    "pure": {
        "4th": [("A4", P / "c1/A4", "A4", True),
                ("C4", P / "c1/C4", "C4", True),
                ("E4", P / "c1/E4", "E4", False)],
        "6th": [("C6", P / "c1/C6", "C6", True),
                ("E6", P / "c1/E6", "E6", False)],
        "sigma": 0.4,
    },
}

# reference-metric code (pynwave2d/RFBSSN): sigma 0.1, core 0.5, 1 - chi.
RF = HERE.parent / "RFBSSN/runs"
SETS["rf"] = {
    "4th": [("C4h", RF / "rf1/C4h", "Ccen", True),
            ("C4hm", RF / "rf2/C4hm", "C4", True),
            ("E4", RF / "rf1/E4", "E4", False)],
    "6th": [("C6h", RF / "rf1/C6h", "Ccen", True),
            ("C6hm", RF / "rf2/C6hm", "C6", True),
            ("E6", RF / "rf1/E6", "E6", False)],
    "sigma": 0.1,
}

FIELD_LABEL = {"ham": r"$\|\mathcal{H}\|$", "mom": r"$\|\mathcal{M}_r\|$",
               "gam": r"$\|\mathcal{G}^r\|$"}


def style_axes(ax):
    ax.set_yscale("log")
    ax.grid(True, which="major", alpha=0.6)
    ax.grid(True, which="minor", alpha=0.25)
    ax.tick_params(labelsize=12)


def legend(ax, runs, levels):
    cfd = [(lab, COLORS[c]) for lab, _, c, is_cfd in runs if is_cfd]
    exp = [(lab, COLORS[c]) for lab, _, c, is_cfd in runs if not is_cfd]
    h1 = [Line2D([], [], color=c, lw=2, label=l) for l, c in cfd]
    h2 = [Line2D([], [], color=c, lw=2, label=l) for l, c in exp]
    h3 = [Line2D([], [], color="k", ls=LSTYLE[L], lw=2,
                 label=rf"$L_{L}$: $h={DX0 / 2**L:g}$") for L in levels]
    kw = dict(frameon=False, fontsize=9, columnspacing=1.0, title_fontproperties={"weight": "bold"},
              handlelength=2.5)
    # above the axes, so no curve is hidden
    l1 = ax.legend(handles=h1, title="CFDs:", loc="lower left", ncol=len(h1),
                   bbox_to_anchor=(0.0, 1.0), **kw)
    ax.add_artist(l1)
    l2 = ax.legend(handles=h2, title="Explicit:", loc="lower left",
                   bbox_to_anchor=(0.25, 1.0), **kw)
    ax.add_artist(l2)
    ax.legend(handles=h3, title="Resolution:", loc="lower left", ncol=len(h3),
              bbox_to_anchor=(0.40, 1.0), **kw)


def draw_roundoff_floor(ax, runs, levels, min_level=2):
    """Gray lines at the round-off floor of the Hamiltonian constraint.

    The puncture data satisfy H = 0 exactly, so H at t = 0 in the fixed
    window 5 < |r| < 50 is round-off in the second derivatives
    (~ eps sum|c| / h^2, x4 per level).  Use the mean over the plotted
    runs at each level >= min_level, drawn with that level's line style.
    """
    for L in levels:
        if L < min_level:
            continue
        vals = []
        for _, prefix, _, _ in runs:
            d = Path(f"{prefix}_{L}")
            if d.exists():
                vals.append(window_norms(d)["ham_fix"][0])
        if not vals:
            continue
        v = float(np.mean(vals))
        ax.axhline(v, color="0.45", ls=LSTYLE[L], lw=1.2, zorder=0)
        ax.text(49.5, v * 0.78, rf"round-off, $L_{L}$", color="0.35",
                fontsize=8, ha="right", va="top")


def plot(set_name, order, field, window, levels, out, ylim=None):
    runs = SETS[set_name][order]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for lab, prefix, ckey, _ in runs:
        for L in levels:
            d = Path(f"{prefix}_{L}")
            if not d.exists():
                continue
            w = window_norms(d)
            ax.plot(w["time"], w[f"{field}_{window}"], LSTYLE[L],
                    color=COLORS[ckey], lw=1.8)
    if field == "ham":
        draw_roundoff_floor(ax, runs, levels)
    style_axes(ax)
    ax.set_xlim(0, 50)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Time", fontsize=13, weight="bold")
    win = r"$r_{\rm AH}<|r|<50$" if window == "ah" else r"$5<|r|<50$"
    ax.set_ylabel(f"{FIELD_LABEL[field]}  ({win})", fontsize=12, weight="bold")
    legend(ax, runs, levels)
    fig.tight_layout()
    fn = Path(out) / f"puncture_{set_name}_{order}_{field}_{window}.pdf"
    fig.savefig(fn)
    plt.close(fig)
    return fn


def read_curve_fields(fn, names):
    from window_norms import read_curve
    return read_curve(fn, set(names))


def plot_profiles(run, out, times=(0, 5, 10, 20, 50), fname="puncture_profiles"):
    """Lapse and conformal factor vs r at several times (one run).
    RFBSSN runs store dchi = 1 - chi; convert."""
    from window_norms import curve_files
    fs = {}
    for f in curve_files(run):
        t, d = read_curve_fields(f, ["alpha", "chi", "dchi"])
        if "chi" not in d and "dchi" in d:
            x, y = d["dchi"]
            d["chi"] = (x, 1.0 - y)
        fs[round(t)] = d
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    cmap = plt.cm.viridis
    for j, t in enumerate(times):
        if t not in fs:
            continue
        c = cmap(j / max(1, len(times) - 1))
        for ax, name in zip(axs, ["alpha", "chi"]):
            x, y = fs[t][name]
            sel = (x > 0) & (x < 10)
            ax.plot(x[sel], y[sel], color=c, lw=1.8, label=f"$t={t}$")
    axs[0].set_ylabel(r"$\alpha$", fontsize=13)
    axs[1].set_ylabel(r"$\chi$", fontsize=13)
    for ax in axs:
        ax.set_xlabel(r"$r$", fontsize=13, weight="bold")
        ax.grid(True, alpha=0.4)
        ax.set_xlim(0, 10)
        ax.tick_params(labelsize=11)
    axs[0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fn = Path(out) / f"{fname}.pdf"
    fig.savefig(fn)
    plt.close(fig)
    return fn


def plot_ham_profiles(pair, out, name, level=2, times=(0, 5, 10, 20, 50), fprefix="puncture_ham_r"):
    """|H| vs r at several times for an (explicit, CFD) pair, same times and
    r-range as plot_profiles.  Color = time, line style = operator; a
    triangle on the top axis marks r_AH(t) (from the explicit run)."""
    from window_norms import curve_files, read_rah
    styles = ["-", "--"]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    cmap = plt.cm.viridis
    for k, (lab, prefix) in enumerate(pair):
        run = Path(f"{prefix}_{level}")
        fs = {}
        for f in curve_files(run):
            t, d = read_curve_fields(f, ["ham"])
            if round(t) in times and abs(t - round(t)) < 1e-6:
                fs[round(t)] = d["ham"]
        tc, rah = read_rah(run)
        for j, t in enumerate(times):
            if t not in fs:
                continue
            c = cmap(j / max(1, len(times) - 1))
            x, y = fs[t]
            # bssneqs.get_constraints zeroes H for |r| < 0.5: don't plot it
            sel = (x > 0) & (x < 10) & (y != 0.0)
            ax.plot(x[sel], np.abs(y[sel]), styles[k], color=c, lw=1.4)
            if k == 0:
                ra = rah[int(np.argmin(np.abs(tc - t)))]
                ax.plot([ra], [1.0], marker="v", color=c, ms=8,
                        transform=ax.get_xaxis_transform(), clip_on=False)
    ax.set_yscale("log")
    ax.set_xlim(0, 10)
    ax.axvspan(0, 0.5, color="0.85", zorder=0)
    ax.text(0.25, 0.5, "not computed", rotation=90, ha="center", va="center",
            fontsize=8, color="0.4", transform=ax.get_xaxis_transform())
    ax.grid(True, which="major", alpha=0.6)
    ax.grid(True, which="minor", alpha=0.2)
    ax.tick_params(labelsize=12)
    ax.set_xlabel(r"$r$", fontsize=13, weight="bold")
    ax.set_ylabel(r"$|\mathcal{H}|$", fontsize=13, weight="bold")
    h_t = [Line2D([], [], color=cmap(j / max(1, len(times) - 1)), lw=2,
                  label=f"$t={t}$") for j, t in enumerate(times)]
    h_o = [Line2D([], [], color="k", ls=styles[k], lw=1.6, label=lab)
           for k, (lab, _) in enumerate(pair)]
    kw = dict(frameon=False, fontsize=9, title_fontproperties={"weight": "bold"})
    l1 = ax.legend(handles=h_t, title="Time:", loc="upper right", ncol=1, **kw)
    ax.add_artist(l1)
    ax.legend(handles=h_o, title="Operator:", loc="upper right",
              bbox_to_anchor=(0.86, 1.0), **kw)
    fig.tight_layout()
    fn = Path(out) / f"{fprefix}_{name}.pdf"
    fig.savefig(fn)
    plt.close(fig)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "papers/puncture_notes/brown_figures"))
    ap.add_argument("--set", nargs="+", default=["hybrid"])
    ap.add_argument("--fields", nargs="+", default=["ham", "gam"])
    ap.add_argument("--windows", nargs="+", default=["ah", "fix"])
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--profiles", default=str(P / "c6w50/C4h_2"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if "rf" in a.set:
        print(plot_profiles(RF / "rf2/C4hm_2", a.out, fname="puncture_rf_profiles"))
        print(plot_ham_profiles([("E4", RF / "rf1/E4"), ("C4hm", RF / "rf2/C4hm")], a.out, "4th",
                                fprefix="puncture_rf_ham_r"))
        print(plot_ham_profiles([("E6", RF / "rf1/E6"), ("C6hm", RF / "rf2/C6hm")], a.out, "6th",
                                fprefix="puncture_rf_ham_r"))
    if "hybrid" in a.set:
        print(plot_profiles(a.profiles, a.out))
        print(plot_ham_profiles([("E4", P / "c2/E4"), ("C4h", P / "c6w50/C4h")], a.out, "4th"))
        print(plot_ham_profiles([("E6", P / "c2/E6"), ("C6h", P / "c6w50/C6h")], a.out, "6th"))
    for s in a.set:
        for order in ("4th", "6th"):
            for f in a.fields:
                for w in a.windows:
                    print(plot(s, order, f, w, a.levels, a.out))


if __name__ == "__main__":
    main()
