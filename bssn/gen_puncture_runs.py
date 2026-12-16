#!/usr/bin/env python3
"""
gen_puncture_runs.py

Run matrix for the CFD-paper puncture section (see
papers/puncture_notes/bssn_puncture_plan.md).  Each configuration is an
operator pair (D1, D2), optionally a hybrid (explicit near the puncture via
BHMask), a KO type and sigma, run over the resolution ladder.

Grid/time as gen_phase1_runs.py: [-120, 120], dx0 = 0.08, cfl = 0.1,
t_final = 50, so the outer boundary stays causally clear of r < 50.
Level L: Nx, Nt and output_interval all scale by 2^L (the solver does this),
so output times align across the ladder.

Outputs: puncture/<campaign>/<config>_<level>/ ; par files in
puncture/<campaign>/pars/.

Usage:
    python gen_puncture_runs.py --campaign c1 --sigma 0.4            # write pars
    python gen_puncture_runs.py --campaign c1 --sigma 0.4 --run -j 8
    python gen_puncture_runs.py ... --configs E4 C4 C4h --levels 0 1
    python gen_puncture_runs.py --list
"""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

XMIN, XMAX = -120.0, 120.0
NX_BASE = 3000                      # dx = 0.08 at level 0
CFL = 0.10
T_FINAL = 50.0
DX0 = (XMAX - XMIN) / NX_BASE
NT_BASE = round(T_FINAL / (CFL * DX0))   # 6250
OUT_EVERY = 1.0                     # output .curve every 1 M
OUTPUT_INTERVAL = round(OUT_EVERY / (CFL * DX0))   # 125 steps at level 0
PRINT_INTERVAL = 5

# name: (D1, D2, KO type, near-BH explicit operator or None)
# 4th-order operators use KO6, 6th-order KO8.
CONFIGS = {
    "E4":   ("E4", "E4", "KO6", None),
    "A4":   ("A4_3", "2A_1", "KO6", None),
    "C4":   ("C4_1", "2C4_1", "KO6", None),
    "A4h":  ("A4_3", "2A_1", "KO6", "ME4"),
    "C4h":  ("C4_1", "2C4_1", "KO6", "ME4"),
    # 4th-order CFDs with a 6th-order explicit core (ME6), so masked
    # upwinding can use the E6 lopsided stencil there.
    "A4h6": ("A4_3", "2A_1", "KO6", "ME6"),
    "C4h6": ("C4_1", "2C4_1", "KO6", "ME6"),
    "E6":   ("E6", "E6", "KO8", None),
    "C6":   ("C6_4", "2C6_1", "KO8", None),
    "C6h":  ("C6_4", "2C6_1", "KO8", "ME6"),
    # 6th-order CFDs with an 8th-order explicit core (ME8), as C4h6 for C4.
    "C6h8": ("C6_4", "2C6_1", "KO8", "ME8"),
    # Nate's recommended pair (Aug 2026); add when the A6 D2 is confirmed
    "A6C6": ("BYU_A6_1ST_R065_OP15", "BYU_C6_2nd_r_085_Op2", "KO8", None),
    "A6C6h": ("BYU_A6_1ST_R065_OP15", "BYU_C6_2nd_r_085_Op2", "KO8", "ME6"),
}
# Masked-upwind hybrids (bssneqs upwind_region = "mask"): upwind advection
# (stencil of the explicit core's order) only where the BH mask selects the
# explicit operator; compact advection outside.  Compact runs never upwind
# everywhere: CFD runs use CFDs for the advection terms too.
for _base in ["A4h", "C4h", "A4h6", "C4h6", "C6h", "C6h8", "A6C6h"]:
    CONFIGS[_base + "m"] = CONFIGS[_base]
# upwind stencil = order of the explicit core (ME4 -> E4, ME6 -> E6, ME8 -> E8)
_CORE_UPWIND = {"ME4": "E4", "ME6": "E6", "ME8": "E8"}
UPWIND = {k: _CORE_UPWIND[CONFIGS[k][3]] for k in CONFIGS if k.endswith("m")}
# Explicit control for C4h6m: E4 everywhere (lopsided advection, as the E4
# run) except an ME6 core with E6 upwinding.  RFBSSN only (upwind_background).
CONFIGS["E4h6m"] = ("ME4", "ME4", "KO6", "ME6")
UPWIND["E4h6m"] = "E6"
# Same control for C6h8m: E6 everywhere except an ME8 core with E8 upwinding.
CONFIGS["E6h8m"] = ("ME6", "ME6", "KO8", "ME8")
UPWIND["E6h8m"] = "E8"
# 6th-order D1/D2 isolation (diagnostic only, not paper methods), ME6 core,
# E6 masked upwinding:
#   C6D1m: C6 D1 hybrid, explicit D2 everywhere
#   C6D2m: explicit D1 everywhere (E6 lopsided advection outside the core),
#          2C6_1 D2 hybrid
#   C6J6m / C6Q6m / C6B6m: C6_4 D1 with other 6th-order D2 CFDs
CONFIGS["C6D1m"] = ("C6_4", "ME6", "KO8", "ME6")
CONFIGS["C6D2m"] = ("ME6", "2C6_1", "KO8", "ME6")
CONFIGS["C6J6m"] = ("C6_4", "JP6", "KO8", "ME6")
CONFIGS["C6Q6m"] = ("C6_4", "DSQ6B", "KO8", "ME6")
CONFIGS["C6B6m"] = ("C6_4", "BYU_C6_2nd_r_085_Op2", "KO8", "ME6")
#   J6C6m / Q6C6m: other 6th-order D1 CFDs (JP6, DSQ6B) with 2C6_1 D2
CONFIGS["J6C6m"] = ("JP6", "2C6_1", "KO8", "ME6")
CONFIGS["Q6C6m"] = ("DSQ6B", "2C6_1", "KO8", "ME6")
#   E6cm / C6D2cm: as E6 / C6D2m but with centred advection outside the ME6
#          core (no upwind_background): separates centred vs lopsided advection
CONFIGS["E6cm"] = ("ME6", "ME6", "KO8", "ME6")
CONFIGS["C6D2cm"] = ("ME6", "2C6_1", "KO8", "ME6")
CONFIGS["E4cm"] = ("ME4", "ME4", "KO6", "ME4")
for _k in ["C6D1m", "C6D2m", "C6J6m", "C6Q6m", "C6B6m", "J6C6m", "Q6C6m", "E6cm", "C6D2cm"]:
    UPWIND[_k] = "E6"
UPWIND["E4cm"] = "E4"
# centred-advection control for C4h6m: ME4 everywhere, ME6 core, E6 masked
CONFIGS["E4h6cm"] = ("ME4", "ME4", "KO6", "ME6")
UPWIND["E4h6cm"] = "E6"
# Centred explicit everywhere (matrix form, no advective derivative, no
# core): the control for C4h / C6h with ko_shift (RFBSSN), i.e. the same
# centred advection + shift-weighted KO with the explicit operator.
CONFIGS["E4c"] = ("ME4", "ME4", "KO6", None)
CONFIGS["E6c"] = ("ME6", "ME6", "KO8", None)
UPWIND_BG = {"E4h6m": "E4", "E6h8m": "E6", "C6D2m": "E6"}
UPWIND_MASK = set(UPWIND)

DEFAULT_CONFIGS = ["E4", "A4", "C4", "A4h", "C4h", "E6", "C6", "C6h"]
LEVELS = [0, 1, 2, 3]

BASE_PAR = """# generated by gen_puncture_runs.py  config={cfg} campaign={campaign}
Nt = {nt}
Nx = {nx}
Xmin = {xmin}
Xmax = {xmax}
level = {level}

NGhost = 3
cfl = {cfl}
D1 = {d1}
D2 = {d2}

BHMask = {bhmask}
BHMaskPos = 0.0
BHMaskWidth = {width}
{maskextra}
bssn_outer_bc = "Sommerfeld"
sommerfeld_tail = true
enforce_det = true
log_ko = false
ko_gate = []
lapse_positivity = false
{upwind}

Mass = 1.0
collapsed_lapse = true
initial_data = "Puncture"

output_dir = "{outdir}"
output_interval = {oint}
print_interval = {pint}
bhmask_outer_radius = 50.0
bhmask_inner_scale_factor = 1.0

[lapse]
type = "1+log"
k = 2.0

[shift_damping]
type = "constant"
eta = 2.0

[[filters]]
type = "{ko}"
apply = "Rhs"
sigma = {sigma}
filter_boundary = false
"""


def q(s):
    return f'"{s}"'


def par_text(cfg, campaign, level, sigma, width, root, cfl=CFL, core=None,
             transition=None, profile=None):
    d1, d2, ko, bh = CONFIGS[cfg]
    nt = round(T_FINAL / (cfl * DX0))
    oint = round(OUT_EVERY / (cfl * DX0))
    if bh is None:
        d1s, d2s, bhmask = q(d1), q(d2), "false"
    else:
        d1s, d2s, bhmask = f"[{q(d1)}, {q(bh)}]", f"[{q(d2)}, {q(bh)}]", "true"
    return BASE_PAR.format(
        cfg=cfg, campaign=campaign, nt=nt, nx=NX_BASE, xmin=XMIN,
        xmax=XMAX, level=level, cfl=cfl, d1=d1s, d2=d2s, bhmask=bhmask,
        width=width, outdir=str(root / cfg), oint=oint,
        maskextra="".join(f"{k} = {v}\n" for k, v in [
            ("BHMaskCore", core), ("BHMaskTransition", transition),
            ("BHMaskProfile", None if profile is None else f'"{profile}'+'"')]
            if v is not None),
        pint=PRINT_INTERVAL, ko=ko, sigma=sigma,
        upwind=((f'upwind_advection = "{UPWIND[cfg]}"' if cfg in UPWIND else "")
                + ('\nupwind_region = "mask"' if cfg in UPWIND_MASK else "")
                + (f'\nupwind_background = "{UPWIND_BG[cfg]}"' if cfg in UPWIND_BG else "")),
    )


def run_solver(parfile, log):
    with open(log, "w") as f:
        proc = subprocess.run(["python", "solver.py", str(parfile)],
                              stdout=f, stderr=subprocess.STDOUT, check=False)
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="c1")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    ap.add_argument("--sigma", type=float, default=0.4)
    ap.add_argument("--width", type=float, default=0.15, help="BHMaskWidth (M)")
    ap.add_argument("--core", type=float, default=None, help="BHMaskCore (M)")
    ap.add_argument("--transition", type=float, default=None, help="BHMaskTransition (M)")
    ap.add_argument("--profile", default=None, help="BHMaskProfile")
    ap.add_argument("--cfl", type=float, default=CFL,
                    help="dt/dx; Nt and output_interval follow (t_final, output every 1 M fixed)")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for k, v in CONFIGS.items():
            print(f"{k:7s} D1={v[0]:22s} D2={v[1]:22s} {v[2]} near-BH={v[3]}")
        return

    root = Path("puncture") / args.campaign
    pardir = root / "pars"
    pardir.mkdir(parents=True, exist_ok=True)
    jobs = []
    # finest levels first so the long runs start early
    for level in sorted(args.levels, reverse=True):
        for cfg in args.configs:
            p = pardir / f"{cfg}_L{level}.par"
            p.write_text(par_text(cfg, args.campaign, level, args.sigma,
                                  args.width, root, args.cfl,
                                  args.core, args.transition, args.profile))
            jobs.append(p)
    print(f"{len(jobs)} par files in {pardir}")
    if not args.run:
        return

    results = {}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futs = {ex.submit(run_solver, p, p.with_suffix(".log")): p for p in jobs}
        for fut in as_completed(futs):
            p = futs[fut]
            results[p.name] = fut.result()
            print(f"done {p.name} rc={results[p.name]}", flush=True)
    print("summary:", results)


if __name__ == "__main__":
    main()
