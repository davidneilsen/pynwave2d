#!/usr/bin/env python3
"""
Write (and optionally run) RFBSSN puncture par files.  The par text is
bssn/gen_puncture_runs.py's (same grid, operators, KO, gauge, outputs),
with the RFBSSN-only keys (conformal_var, gamma_driver) added at the top.

Outputs: RFBSSN/runs/<campaign>/<config>_<level>/ ; pars in runs/<campaign>/pars/.

Usage (from RFBSSN/):
    python gen_runs.py --campaign e4 --configs E4 --levels 1 --sigma 0.1
    python gen_runs.py --campaign e4 --configs E4 --levels 1 --sigma 0.1 \
        --conformal-var dchi --gamma-driver brown --run -j 2
    python gen_runs.py ... --t-final 20         # shorter runs
    python gen_runs.py ... --ko-shift 1.0       # shift-weighted KO (centred advection)
    # h = 0.03: refine 8/3 from h0 = 0.08; cfl 1/12 keeps output every 1 M on a step
    python gen_runs.py ... --refine 2.6666666666666665 --label h0.03 --cfl 0.08333333333333333
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "bssn"))
import gen_puncture_runs as gpr  # noqa: E402  (bssn/, read-only use)


def par_text(cfg, campaign, level, sigma, width, root, cfl, conformal_var, gamma_driver, t_final,
             core=None, transition=None, profile=None, ko_shift=0.0, refine=None, label=None):
    gpr.T_FINAL = t_final
    txt = gpr.par_text(cfg, campaign, level, sigma, width, root, cfl, core, transition, profile)
    head, rest = txt.split("\n", 1)
    extra = (f'# RFBSSN keys\nconformal_var = "{conformal_var}"\n'
             f'gamma_driver = "{gamma_driver}"\n')
    if ko_shift:
        extra += f"ko_shift = {ko_shift}\n"
    if refine is not None:
        extra += f'refine = {refine}\nlevel_label = "{label}"\n'
    return head.replace("gen_puncture_runs.py", "RFBSSN/gen_runs.py") + "\n" + extra + rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="e4")
    ap.add_argument("--configs", nargs="+", default=["E4"])
    ap.add_argument("--levels", type=int, nargs="+", default=[1])
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--width", type=float, default=0.15)
    ap.add_argument("--core", type=float, default=None, help="BHMaskCore (M)")
    ap.add_argument("--transition", type=float, default=None, help="BHMaskTransition (M)")
    ap.add_argument("--profile", default=None, help="BHMaskProfile")
    ap.add_argument("--cfl", type=float, default=gpr.CFL)
    ap.add_argument("--t-final", type=float, default=50.0)
    ap.add_argument("--conformal-var", default="chi", choices=["chi", "dchi"])
    ap.add_argument("--gamma-driver", default="covariant", choices=["covariant", "brown"])
    ap.add_argument("--ko-shift", type=float, default=0.0,
                    help="shift-weighted KO: sigma0 + ko_shift*c_p*|beta| (c_p = 8/3 KO6, 32/15 KO8)")
    ap.add_argument("--refine", type=float, default=None,
                    help="refinement factor over level 0 (overrides 2**level; use with --levels 0)")
    ap.add_argument("--label", default=None, help="output-dir suffix for --refine runs")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=1)
    args = ap.parse_args()

    root = Path("runs") / args.campaign
    pardir = root / "pars"
    pardir.mkdir(parents=True, exist_ok=True)
    if args.refine is not None and (args.label is None or args.levels != [0]):
        ap.error("--refine needs --label and --levels 0")
    jobs = []
    for level in sorted(args.levels, reverse=True):
        for cfg in args.configs:
            tag = args.label if args.refine is not None else f"L{level}"
            p = pardir / f"{cfg}_{tag}.par"
            p.write_text(par_text(cfg, args.campaign, level, args.sigma, args.width, root,
                                  args.cfl, args.conformal_var, args.gamma_driver, args.t_final,
                                  args.core, args.transition, args.profile,
                                  args.ko_shift, args.refine, args.label))
            jobs.append(p)
    print(f"{len(jobs)} par files in {pardir}")
    if not args.run:
        return

    def run(p):
        with open(p.with_suffix(".log"), "w") as f:
            return subprocess.run([sys.executable, str(HERE / "solver.py"), str(p)],
                                  stdout=f, stderr=subprocess.STDOUT, cwd=HERE).returncode

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futs = {ex.submit(run, p): p for p in jobs}
        for fut in as_completed(futs):
            print(f"done {futs[fut].name} rc={fut.result()}", flush=True)


if __name__ == "__main__":
    os.chdir(HERE)
    main()
