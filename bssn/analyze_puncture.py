#!/usr/bin/env python3
"""
analyze_puncture.py

Summarize a gen_puncture_runs.py campaign:
  * run status (final time, aborted) and wall time per run;
  * constraint norms Ham, Mom, Gamcon vs time per level (from
    bssn_constraints.dat; norms already exclude r < r_AH and r > 50);
  * horizon mass error |M_AH - 1|;
  * windowed three-level self-convergence (scripts/cvtest.py) for
    levels (0,1,2) and (1,2,3).

Writes puncture/<campaign>/analysis/{summary.txt, conv_<cfg>_<field>.csv,
*.pdf}.

Usage:
    python analyze_puncture.py --campaign c1
    python analyze_puncture.py --campaign c1 --fields ham chi alpha --no-conv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cvtest  # noqa: E402

LEVELS = [0, 1, 2, 3]
STYLES = {0: ":", 1: "-.", 2: "--", 3: "-"}
GROUPS = {
    "4th": ["E4", "A4", "C4", "A4h", "C4h", "A4u", "C4u", "A4hu", "C4hu"],
    "6th": ["E6", "C6", "C6h", "A6C6", "A6C6h", "C6u", "C6hu", "A6C6u", "A6C6hu"],
}


def read_constraints(d):
    f = d / "bssn_constraints.dat"
    if not f.exists():
        return None
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for key in ["time", "Ham", "Mom", "Gamcon", "mass_bh", "radius_bh"]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[key]))
            except (KeyError, ValueError, TypeError):
                vals.append(np.nan)
        out[key] = np.array(vals)
    return out


def read_timing(d):
    f = d / "timing.dat"
    info = {}
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                info[k.strip()] = v.strip()
    return info


def level_dirs(root, cfg):
    return {L: root / f"{cfg}_{L}" for L in LEVELS if (root / f"{cfg}_{L}").exists()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="c1")
    ap.add_argument("--fields", nargs="+", default=["ham", "mom", "chi", "alpha"])
    ap.add_argument("--no-conv", action="store_true")
    ap.add_argument("--r-out", type=float, default=50.0)
    ap.add_argument("--k", type=float, default=1.0)
    args = ap.parse_args()

    root = Path("puncture") / args.campaign
    outdir = root / "analysis"
    outdir.mkdir(parents=True, exist_ok=True)
    cfgs = sorted({p.name.rsplit("_", 1)[0] for p in root.iterdir()
                   if p.is_dir() and p.name[-1].isdigit()})
    lines = []

    # --- status table ---
    lines.append(f"campaign {args.campaign}")
    lines.append(f"{'config':8s} {'L':>2s} {'t_end':>7s} {'abort':>6s} {'wall[s]':>9s} "
                 f"{'Ham(50)':>10s} {'Mom(50)':>10s} {'Gam(50)':>10s} {'|M-1|':>10s}")
    cons = {}
    for cfg in cfgs:
        for L, d in level_dirs(root, cfg).items():
            c = read_constraints(d)
            t = read_timing(d)
            cons[(cfg, L)] = c
            if c is None or len(c["time"]) == 0:
                lines.append(f"{cfg:8s} {L:2d}  (no data)")
                continue
            i = -1
            lines.append(
                f"{cfg:8s} {L:2d} {c['time'][i]:7.2f} {t.get('aborted', '?'):>6s} "
                f"{float(t.get('wall_seconds', 'nan')):9.0f} "
                f"{c['Ham'][i]:10.3e} {c['Mom'][i]:10.3e} {c['Gamcon'][i]:10.3e} "
                f"{abs(c['mass_bh'][i] - 1):10.3e}")

    # --- constraint plots per order ---
    for grp, members in GROUPS.items():
        members = [m for m in members if m in cfgs]
        if not members:
            continue
        for key in ["Ham", "Mom", "Gamcon"]:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for j, cfg in enumerate(members):
                col = plt.cm.tab10(j % 10)
                for L in LEVELS:
                    c = cons.get((cfg, L))
                    if c is None:
                        continue
                    ax.semilogy(c["time"], c[key], STYLES[L], color=col,
                                label=cfg if L == 3 else None, lw=1)
            ax.set_xlabel("t / M")
            ax.set_ylabel(f"||{key}||, r_AH < r < 50")
            ax.set_title(f"{grp} order, {args.campaign}  (: L0  -. L1  -- L2  - L3)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(outdir / f"{grp}_{key}.pdf")
            plt.close(fig)

    # --- self-convergence ---
    if not args.no_conv:
        lines.append("")
        lines.append(f"windowed self-convergence Q (r in [k r_AH, {args.r_out}], k={args.k}), "
                     "median over t and value at last common t")
        for cfg in cfgs:
            dirs = level_dirs(root, cfg)
            for trip in [(0, 1, 2), (1, 2, 3)]:
                if not all(L in dirs for L in trip):
                    continue
                for field in args.fields:
                    try:
                        t, Q, e1, e2, n = cvtest.windowed_convergence(
                            str(dirs[trip[0]]), str(dirs[trip[1]]), str(dirs[trip[2]]),
                            field, "L2", args.r_out, args.k, "coarse")
                    except Exception as exc:  # keep going on a bad run
                        lines.append(f"{cfg:8s} L{trip} {field:6s} error: {exc}")
                        continue
                    if not Q:
                        lines.append(f"{cfg:8s} L{trip} {field:6s} no valid times")
                        continue
                    tag = "".join(map(str, trip))
                    with open(outdir / f"conv_{cfg}_L{tag}_{field}.csv", "w") as fh:
                        w = csv.writer(fh)
                        w.writerow(["time", "err_4h_2h", "err_2h_h", "Q"])
                        w.writerows(zip(t, e1, e2, Q))
                    lines.append(
                        f"{cfg:8s} L{tag} {field:6s} t_last={t[-1]:5.1f} "
                        f"medQ={np.median(Q):5.2f} lastQ={Q[-1]:5.2f} "
                        f"e(2h-h)_last={e2[-1]:.3e}")

    text = "\n".join(lines)
    (outdir / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
