# Proposal: reorganize the pynwave2d tree

Status: **proposal only**. Nothing has been moved. Written 2026-12-15, after the
puncture section's reproducibility archive (tag `cfd-paper-puncture-v1`).
Do this after the CFD paper is submitted. The tagged archive is self-contained,
so the reorganization cannot break it.

## 1. Why

- About 150 tracked files sit among about 125 GB of untracked output. `bssn/` alone has 98
  entries (42 tracked) and 93 GB, including run data, papers, logs, notebooks and
  one-off files (`file0`, `clam`, `xplot`, ...).
- Code finds code through `sys.path` edits (59 tracked .py files do this). This breaks
  whenever a script moves, and it hides which modules a study really depends on.
- There is no single place where run output lives, so archives, backups and cleanup
  all need a manual inventory (see bssn/papers/puncture_notes/reproducibility_inventory.md).
- Papers and notes live inside the code repository (`bssn/papers/`, 271 MB), where they
  can be committed by mistake.

## 2. Principles

1. **Three trees, one kind of thing each.** *Code* (this git repository), *data* (run
   output, never in git, backed up), *papers* (Overleaf clones, notes, archives).
2. **The library is installable.** `nwave` gets a `pyproject.toml`, and
   `pip install -e .` replaces every `sys.path` edit.
3. **A study is a folder of scripts plus a data folder of the same name.** Generators,
   plot scripts, numbers and archive scripts live together, and they read data only
   through one setting (`PYNWAVE_DATA`, generalizing today's `PUNCTURE_RUNS`).
4. **A campaign is the unit of data.** Each has `pars/` and a one-line `CAMPAIGN.md`
   (purpose; cited by which paper or "exploratory"). Every run writes `provenance.txt`
   (already done for RFBSSN).
5. **Move code with `git mv` and data with `mv` plus a symlink**, so history and old
   paths keep working during the transition.

## 3. Target layout

```
~/projects/pynwave2d/                 code (git)
  pyproject.toml                      package "nwave" (+ solvers as subpackages)
  README.md  REORG.md
  nwave/                              library: grids, operators, RK, banded/LU solvers
    data/operator_coeffs.json
  solvers/
    bssn/                             1D Cartesian-style BSSN: solver, bssneqs, bssnutils,
      gauges/  params.toml            gauges/
    rfbssn/                           spherical reference-metric BSSN: solver, rfbssneqs,
      derivation/ tests/              rfbssn_kernel, gen_runs, EQUATIONS.md
    maxwell/  advection2d/  sowave2d/
  analysis/                           shared readers and norms: window_norms, readcurve,
                                      plotcsv, plotdir, plotlyfiles
  studies/
    cfd-paper-puncture/               plot_puncture_section, puncture_numbers,
                                      make_puncture_archive, static_deriv_tests,
                                      spectrum_tests, static_trumpet_tests,
                                      sommerfeld_tail, run_rf13/14/15.sh, README
    bssn-puncture-cartesian/          gen_puncture_runs, analyze_puncture, gen_phase1_runs
    bssn-boundaries-filters/          generate_and_run_pars{,_2}, testfilter, notebooks
  operators/                          coefficient generators (Mathematica .wl, gen_operators.py)
  notebooks/                          notebooks worth keeping, outputs stripped (nbstripout)
  tests/                              pytest suite (nwave + solvers)
  scripts/                            small CLI helpers (cvtest, plotfunc)

~/data/pynwave2d/                     run output (not git; Time Machine or external backup)
  rfbssn/        rf1 rf2 ... rf16_cfl05base c4h conv e4*     (now RFBSSN/runs, 29 GB)
  bssn-puncture/ c1 ... c9cfl05                              (now bssn/puncture, 39 GB)
  bssn-DATA/     srun_L*_...                                 (now bssn/DATA, 48 GB)
  bssn-aug18/                                                (now bssn/AUG18, 5.3 GB)

~/papers/cfd-paper/                   (or ~/projects/papers/cfd-paper)
  overleaf/        the Overleaf git clone (now bssn/papers/overleaf)
  notes/           puncture_notes, BrownSpherical, CFD_operators, operators (PDFs)
  archive/         cfd-paper-puncture-v1.tar.gz (until deposited on Zenodo)
```

Why `solvers/` and `studies/` are split: a solver changes rarely and is shared by many
studies. A study is tied to one paper, is frozen when the paper is tagged, and
owns its data folder.

## 4. Mapping of every current top-level item

Legend: **move** = `git mv` (tracked) or `mv` (untracked); **decide** = needs your keep,
archive or delete decision; nothing is deleted without your approval.

### Tracked code

| now | to | notes |
|---|---|---|
| `nwave/` | `nwave/` | add `pyproject.toml`; no move |
| `bssn/{solver,bssneqs,bssnutils}.py`, `bssn/gauges/`, `bssn/params.toml` | `solvers/bssn/` | |
| `RFBSSN/*` (solver, rfbssneqs, kernel, gen_runs, derivation, tests, md) | `solvers/rfbssn/` | `runs/` symlinked (Sec. 6) |
| `RFBSSN/run_rf1{3,4,5}.sh` | `studies/cfd-paper-puncture/` | |
| `maxwell/`, `advection2D/`, `sowave2D/` | `solvers/maxwell/`, `solvers/advection2d/`, `solvers/sowave2d/` | lower-case names |
| `bssn/window_norms.py`, `plotcsv.py`, `plotdir.py`, `plotlyfiles.py`; `scripts/readcurve.py`, `scripts/plotcsv.py` | `analysis/` | two `plotcsv.py` copies (plus `tests/plotcsv.py`): keep one |
| `bssn/{plot_puncture_section, puncture_numbers, make_puncture_archive, static_deriv_tests, spectrum_tests, static_trumpet_tests, sommerfeld_tail}.py` | `studies/cfd-paper-puncture/` | |
| `bssn/{plot_puncture_paper, plot_slides_20261211, plot_slides_bko, puncture_tables}.py` | `studies/cfd-paper-puncture/old/` or delete | **decide**: superseded by plot_puncture_section / puncture_numbers |
| `bssn/{gen_puncture_runs, analyze_puncture, gen_phase1_runs}.py` | `studies/bssn-puncture-cartesian/` | |
| `bssn/{generate_and_run_pars, generate_and_run_pars_2, testbssn, testfilter}.py` | `studies/bssn-boundaries-filters/` | |
| `bssn/*.ipynb` (TestBSSN, convergence, Test_BSSN_derivs_filters 33 MB), `tests/Test_BH_derivs.ipynb`, `tests/test_plotly_hover_works.ipynb` | `notebooks/` | strip outputs (the 33 MB is almost all output) |
| `bssn/.ipynb_checkpoints/`, `tests/.ipynb_checkpoints/` | `git rm --cached` | already in `.gitignore` but still tracked |
| `scripts/gen_operators.py` | `operators/` | |
| `scripts/{cvtest, plotfunc}.py` | `scripts/` | |
| `tests/test_*.py` | `tests/` | stays; `sys.path` edits replaced by the package |
| `tests/{convtest1D, d2, time_derivs, verify_operators}.py`, `tests/com*`, `tests/*.csv`, `tests/params*` | `tests/tools/` | not pytest tests |
| `bssn/README.md` | `solvers/bssn/README.md` | split the study parts into the study READMEs |

### Untracked: code-like (decide)

| now | size | proposal |
|---|---|---|
| `operators/` (Mathematica `CCFDHeaderGen.wl`, `CCFDs`, `Filters`, dated coefficient folders) | 2.7 MB | **track it** in `operators/`. This is probably the generator for the paper's coefficient tables, one of the open reproducibility gaps. Please confirm. |
| `E6_1250/ E6_2500/ E6_5000/ JP6_*/ K4_J6_*/` (8 dirs) | 72 KB each | old copies of the BSSN solver per run, from before the par-file workflow. **decide**: diff against `solvers/bssn`, then archive or delete |
| `bssnA/`, `timing/`, `Xsowave/` | <200 KB | same: old variants. **decide** |
| `Dendro-5.01-experimental/` | 105 MB | not a git checkout. Make it its own repository (or a submodule) and record the Dendro commit the paper used |
| `bssn/Archive/`, `bssn/XArchive/`, `bssn/Xgenerate_and_run_pars.py`, `bssn/NEW/` | 21 MB | **decide**: probably cold archive |
| `bssn/{plotxx,plotyy,xplot,yplot,clam,commands,file0-3,FILES,FILES3,rfile1,SRUN_EXIT}` | small | one-off helpers and command lists. **decide** (likely delete) |
| `bssn/id*.toml`, `bssn/idfilter.par` | small | par files for some old study. Move with that study or delete |
| `bssn/Test_derivs_BSSN.ipynb`, `Test_transition_functions.ipynb`, `Xtest_plotly_hover_fail.ipynb` | 7.5 MB | **decide**: keep in `notebooks/` (stripped) or delete |

### Untracked: data (move to `~/data/pynwave2d/`)

| now | size | to |
|---|---|---|
| `RFBSSN/runs/` | 29 GB | `rfbssn/`. rf1, rf11, rf13, rf13base and rf16* feed the paper (do not delete) |
| `bssn/puncture/` | 39 GB | `bssn-puncture/` |
| `bssn/DATA/` | 48 GB | `bssn-DATA/` |
| `bssn/AUG18/` | 5.3 GB | `bssn-aug18/` |
| `bssn/run_L*_collapsed_*`, `output_bssn_0`, `outputxx_0`, `test`, `test-generated_pars`, `generated_pars`, `static_tests` | ~3 MB | with their study, or delete |
| `RFBSSN/*.log` (40 files), `bssn/puncture_c*.log` | small | the campaign's `logs/` |
| `bssn/*.pdf`, `bssn/bssn_constraints_plot.html` | small | delete or move to papers notes |

### Untracked: papers (move to `~/papers/cfd-paper/`)

| now | size | notes |
|---|---|---|
| `bssn/papers/overleaf/` | 18 MB | git clone: `mv` is safe (its remote is Overleaf, not GitHub) |
| `bssn/papers/puncture_notes/` | 138 MB | includes paper backups and slides |
| `bssn/papers/puncture_archive/` | 93 MB | the tarball plus its staging folder; the staging folder can go |
| `bssn/papers/{BrownSpherical, CFD_operators, operators}` | 22 MB | notes. You already marked CFD_operators as deletable (2026-12-12) |

`plot_puncture_section.py` writes figures straight into the Overleaf clone. After the
move it should take the figure folder from a setting (`PUNCTURE_FIGS` already
exists; give it the new default).

## 5. Pull-request sequence

Each step is one PR. Each must pass `pytest` and the **puncture check** (Sec. 7)
before the next starts.

1. **Housekeeping** (no moves): `git rm --cached` the `.ipynb_checkpoints`; strip
   notebook outputs; extend `.gitignore` (`*.log`, `runs/`, `output*/`, `*.curve`).
2. **Package**: add `pyproject.toml` (`nwave`, Python >= 3.11; numpy, scipy, numba,
   matplotlib), `pip install -e .`, and remove `sys.path` edits from `nwave` users.
   Add a pinned `environment.lock` (`pip freeze`) for paper runs.
3. **Solvers**: `git mv` bssn core, RFBSSN, maxwell, advection2D, sowave2D into
   `solvers/`. Fix imports and leave thin shims at the old paths for one release:
   `bssn/solver.py` becomes `from solvers.bssn.solver import main`.
4. **Analysis + studies**: `git mv` the scripts into `analysis/` and `studies/`. Each study
   gets a README naming its campaigns and how to rebuild its figures.
5. **Operators**: track `operators/` (after your OK), with a README naming the
   generator of each coefficient table.
6. **Data**: move the run folders and leave symlinks (Sec. 6). Introduce `PYNWAVE_DATA`.
7. **Cleanup**: after a few weeks with nothing using the old paths, remove the
   symlinks and shims, and act on the "decide" items.

The papers move (Sec. 4) can happen any time. It touches no tracked file except
default paths in the puncture scripts.

## 6. Moving data safely

- `mv RFBSSN/runs ~/data/pynwave2d/rfbssn && ln -s ~/data/pynwave2d/rfbssn RFBSSN/runs`
  (same pattern for each data folder). Par files use **relative** `output_dir`
  (`runs/rf1/...`), so reruns from the solver folder keep working through the link.
- Same disk: `mv` is a rename, which is instant and uses no extra space. Different disk:
  copy, check with `rsync -c --dry-run`, then remove the original.
- Keep `provenance.txt` untouched. Its paths are informational only.
- Back up `~/data/pynwave2d/` itself (it is outside every git repository).

## 7. Verification after every step

```
pytest tests/
PUNCTURE_FIGS=/tmp/f SOURCE_DATE_EPOCH=0 python studies/cfd-paper-puncture/plot_puncture_section.py
python studies/cfd-paper-puncture/puncture_numbers.py | diff - <archive>/puncture_numbers.txt
cmp each /tmp/f/puncture_*.pdf against the same build made before the step
```

The 2026-12-15 archive gives a byte-exact reference: figures and numbers must not
change from any move.

## 8. Risks and how they are covered

- **Broken imports**: the package replaces path tricks, the shims cover old entry points, and
  pytest plus the puncture check run on every PR.
- **Lost history**: `git mv` keeps it; `git log --follow` works.
- **Lost data**: no deletion in steps 1–6; data moves are renames with symlinks; the
  paper's runs are listed in the inventory and are also in the 19 MB archive.
- **Open branches** (`local-aug2026`, `port-aug2026-work`): merge or retire them before
  step 3, or rebasing across the moves will conflict.
- **Coauthors**: if anyone else runs from this repository, tell them about the new entry
  points (the shims give one release of overlap).

## 9. Decisions needed from you

1. Whether to use `~/data/pynwave2d` and `~/papers/cfd-paper` as locations, or something
   else (external disk, BYU research storage?).
2. Whether to track `operators/` (the Mathematica coefficient generators).
3. What happens to each "decide" row in Sec. 4: keep, cold archive, or delete.
4. Whether to retire the superseded puncture scripts (plot_puncture_paper, plot_slides_*,
   puncture_tables) or move them to `old/`.
5. What to do with the open branches `local-aug2026` and `port-aug2026-work`.
