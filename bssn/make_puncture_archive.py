#!/usr/bin/env python3
"""
make_puncture_archive.py

Build the reproducibility archive for the CFD paper's puncture section:
everything needed to regenerate Figs. puncture_* and every quoted number
without the 29 GB of raw runs.

    <name>/
      README.md            how to reproduce, what is (and is not) included
      code/                git archive of RFBSSN/, nwave/, bssn/**/*.py at the commit
      runs/<campaign>/     pars/ (generated par files + launch logs) and, per run:
          <run>/           *.par, provenance.txt, timing.dat, bssn_constraints.dat,
                           window_norms.csv, and only the .curve snapshots / final
                           state the figures read
      figures/             the published puncture_*.pdf (for comparison)
      puncture_numbers.txt output of puncture_numbers.py
      environment.txt      python and package versions of the machine that built it
      MANIFEST.sha256

Refuses to run if the code is dirty (tracked changes in RFBSSN, nwave, bssn/*.py).
Usage: python make_puncture_archive.py [--dest DIR] [--allow-dirty]
"""
import argparse
import hashlib
import io
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from plot_puncture_section import LEV, OUT, RF, SETS, run_dir  # noqa: E402

CODE_PATHS = ["RFBSSN", "nwave"]
CAMPAIGNS_EXTRA = ["rf16_cfl05", "rf16_cfl05base"]       # dt check (puncture_numbers.py)
FINAL_STATES = ["rf11/E6_2"]                                # Fig. puncture_upwind_ko(b)
# .curve snapshots the figures read: run -> times (M)
SNAPSHOTS = {
    ("C4h", "bko"): (0, 5, 10, 20, 50),                     # profiles (and ham_r)
    ("C6h", "bko"): (0, 10, 50),                            # ham_r
    ("E4", "std"): (0, 10, 50),
    ("E6", "std"): (0, 10, 50),
}
PER_RUN = ["provenance.txt", "timing.dat", "bssn_constraints.dat", "window_norms.csv"]


def git(*a):
    return subprocess.check_output(["git", *a], cwd=ROOT).decode()


def runs():
    """Run directories (absolute) the figures and puncture_numbers.py read."""
    out = set()
    for order in (4, 6):
        for _, cfg, kind, *_ in SETS[order]:
            for lev in LEV:
                p = run_dir(cfg, lev, kind)
                if p.exists():
                    out.add(p)
    for camp in CAMPAIGNS_EXTRA:
        out |= {p for p in (RF / camp).iterdir() if p.is_dir() and p.name != "pars"}
    out |= {RF / r for r in FINAL_STATES}
    return sorted(out)


def copy_run(src, dst):
    dst.mkdir(parents=True)
    for f in list(src.glob("*.par")) + [src / n for n in PER_RUN]:
        if f.exists():
            shutil.copy2(f, dst / f.name)
    rel = str(src.relative_to(RF))
    if rel in FINAL_STATES:
        shutil.copy2(src / "final_state.npz", dst)
    for (cfg, kind), times in SNAPSHOTS.items():
        if src == run_dir(cfg, "2", kind):
            for f in src.glob("bssn_*.curve"):
                with open(f) as fh:
                    t = float(fh.readline().split()[2])     # "# TIME <t>"
                if any(abs(t - x) < 1e-6 for x in times):
                    shutil.copy2(f, dst / f.name)


def environment():
    lines = [f"python = {platform.python_version()}", f"platform = {platform.platform()}"]
    for pkg in ("numpy", "scipy", "numba", "matplotlib"):
        try:
            lines.append(f"{pkg} = {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            pass
    return "\n".join(lines) + "\n"


README = """# Reproducibility archive: puncture section of the CFD paper

Code commit: {commit} (pynwave2d){tag}
Built: {date}

## Contents
- `code/`: RFBSSN/ (the 1D spherical BSSN solver), nwave/ (operators), bssn/*.py
  (figure, norm, kink and spectrum scripts) at the commit above.
- `runs/`: for every run the paper uses, the par file, provenance.txt, timing.dat,
  bssn_constraints.dat (horizon finder, global norms per step), window_norms.csv
  (horizon-window constraint norms every 1M), and only the .curve snapshots or
  final state that a figure reads.  `runs/<campaign>/pars/` holds the par files
  written by RFBSSN/gen_runs.py and the launch logs.  Raw runs (29 GB) are not
  included; each can be regenerated from its par file (see below).
- `figures/`: the published puncture_*.pdf.
- `puncture_numbers.txt`: every quoted number, raw, from `code/bssn/puncture_numbers.py`.

## Rebuild figures and numbers from this archive (seconds)
    cd code/bssn
    PUNCTURE_RUNS=../../runs PUNCTURE_FIGS=/tmp/figs python plot_puncture_section.py
    PUNCTURE_RUNS=../../runs python puncture_numbers.py

## Rerun a simulation (minutes to hours)
    cd code/RFBSSN
    python solver.py ../../runs/rf1/E4_1/E4_L1.par    # edit output_dir first
The rerun's bssn_constraints.dat and .curve files should match bit-for-bit
(checked for rf1 E4, E6, C4h at h=0.04 on 2026-12-15).

## Provenance notes
- Runs made before 2026-12-15 have `code = RFBSSN (uncommitted)` in provenance.txt:
  a hard-coded string, not a check.  Their git_commit is HEAD at run time, which
  predates RFBSSN being committed (first commit 37bfb4d).  Reruns of rf1 with the
  committed code reproduce them bit-for-bit.  Later runs record a real code state.
- The appendix eigenvalue numbers come from `code/bssn/spectrum_tests.py` (slow).
- Figures 1-12 of the paper are not covered here.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(HERE / "papers/puncture_archive"))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    bssn_py = [p for p in git("ls-files", "bssn/*.py").split() if "checkpoint" not in p]
    paths = CODE_PATHS + bssn_py
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", *paths).strip()
    if dirty and not args.allow_dirty:
        sys.exit(f"code is dirty; commit first:\n{dirty}")
    commit = git("rev-parse", "--short", "HEAD").strip()
    tag = git("tag", "--points-at", "HEAD").split()
    name = tag[0] if tag else f"cfd-puncture-{commit}"
    dest = Path(args.dest)
    stage = dest / name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    # code
    tar = subprocess.check_output(["git", "archive", "HEAD", *paths], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        tf.extractall(stage / "code", filter="data")

    # runs
    rs = runs()
    for r in rs:
        copy_run(r, stage / "runs" / r.relative_to(RF))
    for camp in sorted({r.relative_to(RF).parts[0] for r in rs}):
        if (RF / camp / "pars").is_dir():
            shutil.copytree(RF / camp / "pars", stage / "runs" / camp / "pars")

    # figures, numbers, environment
    (stage / "figures").mkdir()
    for f in sorted(OUT.glob("puncture_*.pdf")):
        shutil.copy2(f, stage / "figures")
    nums = subprocess.check_output([sys.executable, "puncture_numbers.py"], cwd=HERE).decode()
    (stage / "puncture_numbers.txt").write_text(nums)
    (stage / "environment.txt").write_text(environment())
    from datetime import date
    (stage / "README.md").write_text(README.format(
        commit=git("rev-parse", "HEAD").strip(), tag=f", tag {tag[0]}" if tag else "",
        date=date.today().isoformat()))

    # manifest
    lines = []
    for f in sorted(p for p in stage.rglob("*") if p.is_file()):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(stage)}")
    (stage / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")

    out = dest / f"{name}.tar.gz"
    with tarfile.open(out, "w:gz") as tf:
        tf.add(stage, arcname=name)
    print(f"{len(rs)} runs, {len(lines)} files -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if dirty:
        print("WARNING: built from dirty code (--allow-dirty)")


if __name__ == "__main__":
    main()
