#!/usr/bin/env python3
"""
gen_phase1_runs.py

Phase-1 test campaign for the CFD-operator puncture study: a first, trusted
set of self-convergence runs with the E4, E6, JP6 operators (D1 = D2), over the
resolution ladder level = 0..3.

Grid / timestep choices (see the Roadmap Phase-1 notes):
  * Xmin/Xmax = +/-120, base Nx = 3000  -> dx = 0.08 at level 0.
  * level L refines: Nx -> 2^L*Nx, dt -> dt/2^L, Nt -> 2^L*Nt, so t_final is
    the SAME across the ladder and output times align (required by cvtest.py).
  * cfl = 0.10, t_final = 50  -> Nt(level-0) = t_final/(cfl*dx) = 6250.
    (If cfl changes, recompute Nt = round(t_final/(cfl*dx)).)
  * Outer window r_out = bhmask_outer_radius = 50; with gauge speed sqrt(2) the
    outer boundary at 120 stays causally clear of r_out until t ~ 49.5, so the
    window is clean over the whole run.
  * bhmask_inner_scale_factor k = 1.0 for these first runs.

solver.py copies the par file + git commit + a timing.dat into each output dir,
so runs are self-describing.

Usage:
    python gen_phase1_runs.py            # write par files only
    python gen_phase1_runs.py --run      # write and run sequentially
    python gen_phase1_runs.py --run -j 4 # run 4 at a time
    python gen_phase1_runs.py --levels 0 1 2   # subset of the ladder
"""
import os
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ---- grid / time (level-0 base values) ----
XMIN, XMAX = -120.0, 120.0
NX_BASE = 3000            # dx = 240/3000 = 0.08 at level 0
CFL = 0.10
T_FINAL = 50.0
DX0 = (XMAX - XMIN) / NX_BASE
NT_BASE = round(T_FINAL / (CFL * DX0))   # = 6250 at cfl=0.10, dx=0.08

# ---- operators: (D1, D2) pairs, D1 = D2 ----
OPERATORS = ["E4", "E6", "JP6"]

# ---- ladder ----
LEVELS = [0, 1, 2, 3]

PAR_DIR = Path("phase1_pars")
OUTPUT_ROOT = "phase1"     # per-op dir is OUTPUT_ROOT_<op>, solver appends _<level>

BASE_PAR = """Nt = {nt}
Nx = {nx}
Xmin = {xmin}
Xmax = {xmax}
level = {level}

NGhost = 3
cfl = {cfl}
eta = 2.0
D1 = "{op}"
D2 = "{op}"

BHMask = false
BHMaskPos = 0.0
BHMaskWidth = 0.15

bssn_outer_bc = "Sommerfeld"

Mass = 1.0
collapsed_lapse = true
initial_data = "Puncture"

output_dir = "{outdir}"
output_interval = 50
print_interval = 5
bhmask_outer_radius = 50.0
bhmask_inner_scale_factor = 1.0

[[filters]]
type = "KO8"
apply = "Rhs"
sigma = 0.4
filter_boundary = false
"""


def write_par_files(levels):
    PAR_DIR.mkdir(parents=True, exist_ok=True)
    parfiles = []
    for op in OPERATORS:
        for level in levels:
            outdir = f"{OUTPUT_ROOT}_{op}"
            text = BASE_PAR.format(
                nt=NT_BASE, nx=NX_BASE, xmin=XMIN, xmax=XMAX, cfl=CFL,
                level=level, op=op, outdir=outdir,
            )
            par_path = PAR_DIR / f"phase1_{op}_L{level}.par"
            par_path.write_text(text)
            parfiles.append(par_path)
            print(f"wrote {par_path}  (Nt={NT_BASE * (1 << level)}, "
                  f"Nx={(1 << level) * NX_BASE + 1}, out={outdir}_{level})")
    return parfiles


def run_solver(parfile):
    print(f"running solver.py {parfile}")
    proc = subprocess.run(["python", "solver.py", str(parfile)], check=False)
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="run solver on each par file")
    ap.add_argument("-j", "--jobs", type=int, default=1, help="parallel runs")
    ap.add_argument("--levels", type=int, nargs="+", default=LEVELS,
                    help="subset of the level ladder")
    args = ap.parse_args()

    parfiles = write_par_files(args.levels)
    print(f"\n{len(parfiles)} par files in {PAR_DIR}/  "
          f"(operators={OPERATORS}, levels={args.levels})")
    if not args.run:
        print("dry run (no --run); par files written only.")
        return

    results = {}
    if args.jobs <= 1:
        for p in parfiles:
            results[str(p)] = run_solver(p)
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(run_solver, p): p for p in parfiles}
            for fut in as_completed(futs):
                results[str(futs[fut])] = fut.result()

    print("\nSummary (parfile -> exit code):")
    for p, rc in results.items():
        print(f"  {p} -> {rc}")


if __name__ == "__main__":
    main()
