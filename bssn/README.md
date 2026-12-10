# BSSN Solver

1D spherically-symmetric BSSN evolution of a Schwarzschild black hole puncture,
based on Brown (2008).  The solver uses RK4 time integration, explicit or compact
finite differences, and Kreiss-Oliger or compact filters.

---

## Prerequisites

The solver lives inside the `pynwave2d` repo and imports the `nwave` library from
the parent directory via `sys.path`; no installation step is needed.

Required Python packages:

```
numpy  scipy  numba  matplotlib     # plus tomllib (stdlib, Python >= 3.11)
```

`pentapy` is **optional**: it is needed only when `DerivSolveMethod = "PENTAPY"`
(or a filter's `solve_method = "PENTAPY"`).  The default `LUSOLVE` does not use it.

---

## Quick start

```bash
cd bssn/
python solver.py params.toml
```

Output is written to `output_bssn_0/` (ignored by git).  Progress is printed every
`print_interval` steps; a NaN in the metric triggers an early exit.

---

## Parameter file reference

Parameter files are [TOML](https://toml.io), passed as the sole argument to
`solver.py`.

### Grid and time stepping

| Key | Default | Description |
|-----|---------|-------------|
| `Nx` | — | Number of grid points (odd values are decremented) |
| `Xmin` | — | Left boundary; negative gives a two-sided (extended) domain |
| `Xmax` | — | Right boundary |
| `NGhost` | — | Ghost-zone width (2–4) |
| `cfl` | — | `dt = cfl * dx`; must satisfy 0 < cfl < 1 |
| `Nt` | — | Number of time steps |
| `level` | 0 | Refinement level: multiplies `Nx`, `Nt` and output intervals by 2^level |

### Derivatives

| Key | Default | Description |
|-----|---------|-------------|
| `D1` | — | First-derivative stencil, or `[background, near-BH]` pair when `BHMask = true` |
| `D2` | — | Second-derivative stencil, same form as `D1` |
| `DerivSolveMethod` | `"LUSOLVE"` | Linear solver for compact stencils: `LUSOLVE`, `SCIPY`, `PENTAPY`, `D_LU`, `D_INV` |

Stencil names: explicit `E4`, `E42`, `E44`, `E6`/`E642`, `E666`; compact `JT4`, `JT6`,
`JP6`, `JP6_JT4`, `JP6_CS`, `KP4` (D1 only), `DSQ6A`, `DSQ6B`; mixed `ME4`/`ME44`, `ME6`/`ME642`.

`JT6` is available for both derivatives (sixth order everywhere; Tyler 2007,
BYU MS thesis, Tables 2, 25 and 27), and is the most accurate choice.
`JP6` is not convergent: its second boundary row drops a term, so even a
linear function is differentiated wrongly there.  `JP6_JT4` keeps the JP6
interior (sixth order) and uses the two JT4 boundary rows (fourth order).
Unlike `JT6`, it is also stable with Dirichlet boundaries.  Both work with
`BHMask`; `JP6` itself is left unchanged.

`JP6_CS` keeps the JP6 interior and first boundary row and replaces the second
row with the purpose-built closures from cubesphere (`src/derivs.cpp`), so it is
sixth order at the edge.  For sin(11x) on [-1, 1] with N = 641 its edge error is
5e-10 for D1 and 6e-8 for D2 (`JP6_JT4`: 5e-7 and 1e-4).  It works with
`BHMask` and is stable for the radial wave with the Sommerfeld outer boundary,
but like `JT6` its D2 is unstable for the wave equation with Dirichlet
boundaries.  Its D2 round-off is also 10-50x larger than `JP6_JT4`'s: the
second-row left-hand side is not diagonally dominant, and the D2 left-hand
matrix has condition number ~2e6 (`JT6`: ~2e4), independent of N.

### BH stencil mask *(optional)*

| Key | Default | Description |
|-----|---------|-------------|
| `BHMask` | false | Switch to the second `D1`/`D2` stencil near the puncture |
| `BHMaskPos` | 0.0 | Puncture location |
| `BHMaskWidth` | 0.1 | Transition half-width |

### Filters

Filters are given as an array of tables; omit the block for no filtering.  The old
scalar `Filter = ...` keys are rejected.

```toml
[[filters]]
type = "KO6"            # KO6, KO8, JTT4, JTT6, JTP6, JTT8, JTP8, KP4, F2
apply = "Rhs"           # Rhs, Vars, Derivs
sigma = 0.5             # KO dissipation strength (KO6/KO8)
filter_boundary = false
# compact filters: alpha, beta, solve_method, frequency
```

### Black hole and initial data

| Key | Default | Description |
|-----|---------|-------------|
| `Mass` | — | ADM mass M |
| `initial_data` | — | `"Puncture"` or `"EddingtonFinkelstein"` |
| `collapsed_lapse` | — | Start with the pre-collapsed lapse (recommended for `Puncture`) |
| `ef_stuff_radius` | 1.8 | `EddingtonFinkelstein` only: radius (in M, inside the horizon at 2M) within which the data are blended into the puncture |

`EddingtonFinkelstein` data (Lagrangian system only) contain the physical
singularity at r = 0, so inside the horizon they are "stuffed" with puncture
data (turducken; Brown et al. 2009, arXiv:0707.3101): Kerr-Schild for
r > R, the collapsed puncture for r < R/2, and a smooth blend between.  The
constraint violation of the blend stays inside the horizon.  R = 1.7-1.9
all run to 40 M with the horizon mass within 1e-3 of M; R = 1.5 and below
fail within about 12 M.

### Gauge choices

The lapse and the Gamma-driver shift damping are chosen with two tables; either
may be omitted to get the default (1+log with k = 2, constant η = 2).

```toml
[lapse]
type = "1+log"
k = 2.0

[shift_damping]
type = "constant"
eta = 2.0
```

Lapse (`[lapse]`), Bona-Massó slicing ∂_t α = β ∂_r α − α² f(α) K:

| `type` | f(α) | Keys (default) |
|--------|------|----------------|
| `"1+log"` | k / α | `k` (2.0) |
| `"N1"` | (2/α)(1 − α/2 + α²/3) | — |
| `"N2"` | (2/α)(1 − α + α² − α³/4) | — |
| `"N3"` | (2/α)(1 − 3α/2 + 2α² − α³ + α⁴/5) | — |
| `"ShockFull"` | 1 + κ/α² | `kappa` (1.0) |

The outer Sommerfeld speed for α is the gauge's asymptotic speed √f(1).

Every Bona-Massó gauge also accepts `eta_lapse` (default 0.0), which adds
Laplacian damping `+ eta_lapse D²α`.  The term vanishes for any constant
lapse and damps short wavelengths fastest (rate `eta_lapse k²/2`), but it is
parabolic, so large values need a smaller time step.  Around `0.01–0.03` is
practical at `dr = 0.02`.

```toml
[lapse]
type = "1+log"
eta_lapse = 0.02
```

The experimental `"telegrapher"` lapse is second order in time.  It evolves
a 10th field, `lapseA` = ∂_t α:

    ∂_t α = A + β ∂_r α
    ∂_t A = c² D²α − 2μ (A + 2αK) + s μ² g (α − α_ref) + β ∂_r A

| Key | Default | Meaning |
|-----|---------|---------|
| `c` | 1.5 | gauge speed; also the Sommerfeld speed of α and A |
| `mu` | 1.0 | damping rate |
| `mu2_sign` | −1.0 | s in [−1, 1]; −1 is distortionless (every k moves at c), 0 drops the mass term |
| `mu2_ref` | `"initial"` | α_ref: `"none"`, `"unity"`, `"chi"` (√χ), `"chi_clamped"` (√min(χ,1)), `"initial"` (α at t = 0) |
| `mu2_gate` | `"alpha2"` | g: `"none"`, `"alpha"`, `"alpha2"`, `"chi1"` (off once χ > 1 + 8 `gate_width`) |
| `gate_width` | 0.05 | width of the `"chi1"` gate |

A starts at the 1+log equilibrium −2αK (zero for puncture data).  See
`gauges/telegrapher.py` for why the mass term needs a reference lapse and a gate.
`lapseA` is written to the `.curve` snapshots after `gB`.

Shift damping (`[shift_damping]`), the η in ∂_t B = … − η B:

| `type` | η | Keys (default) |
|--------|---|----------------|
| `"constant"` | η | `eta` (2.0, must be ≥ 0) |
| `"Schnetter"` | η / (1 + (r/R)²) | `eta` (2.0, must be ≥ 0), `R` (50.0) |
| `"eta_MB"` | R₀ \|∂_r W\| / (√g̃_rr (1 − W)²), W = √χ (Müller & Brügmann 2010) | `R0` (1.31241) |
| `"peaked_lorentz"` | bg + peak / (1 + (r/R)²) | `bg` (2.0), `peak` (2.0), `R` (1.31241) |

`eta_MB` is stiff at an under-resolved puncture; see its docstring.  Unknown
`type`s or keys are rejected at startup.  Older parameter files still run: a
top-level `eta = ...` is read as `[shift_damping] type = "constant"`, and an
absent `[lapse]` table means 1+log with k = 2 (giving both forms of `eta` is
an error).

To add a gauge, write a class in `gauges/lapse.py`, `gauges/shift.py` or a new
module imported in `gauges/__init__.py`, with the `@register_lapse("name")` or
`@register_shift("name")` decorator; its constructor arguments are its
parameter-file keys.  A lapse gauge that needs an extra evolved field sets
`n_aux`, `aux_names`, `initial_aux()` and `rhs_aux()`, as the telegrapher does.

### Boundaries and diagnostics

| Key | Default | Description |
|-----|---------|-------------|
| `bssn_outer_bc` | `"Sommerfeld"` | Outer BC: `"Sommerfeld"` or `"Sponge"` |
| `bhmask_outer_radius` | 75.0 | Outer radius of the region used for constraint norms |

### Constraint enforcement

| Key | Default | Description |
|-----|---------|-------------|
| `enforce_det` | `true` | Keep det(gtilde) = `grr (gtt/r^2)^2` = 1: re-split the initial data onto it and rescale `grr`, `gtt` by det^(-1/3) after every RK stage (see below). `false` gives the unprojected evolution |
| `log_ko` | `false` | Apply RHS filters (KO) to `ln grr` and `ln(gtt/r^2)` instead of `grr`, `gtt`, so KO no longer drives det(gtilde) off 1 (see below). Not standard BSSN; opt-in |
| `ko_gate` | `[]` | Fields whose KO6 RHS filter is gated by sign alternation of third differences, e.g. `["chi", "alpha"]`: no dissipation on monotone or kinked puncture profiles (see below). Not standard BSSN; opt-in |
| `lapse_positivity` | `false` | Limit lapse advection + KO so that no RK stage can carry alpha below zero (first-order upwind fallback per cell, state never clipped). For gauges where alpha = 0 is invariant (1+log, harmonic). Not standard BSSN; opt-in |

### Output

| Key | Default | Description |
|-----|---------|-------------|
| `output_dir` | — | Base name of the output directory (solver appends `_<level>`) |
| `output_interval` | — | Write `.curve` snapshots every this many steps |
| `print_interval` | — | Print diagnostics and log constraint norms every this many steps |

---

## Output files

`<output_dir>_<level>/` contains:

- **`bssn_NNNN.curve`** — snapshot at step NNNN: a `# TIME t` header, then one
  `# name` block per field with two columns `x  value`.  Fields in order:
  `chi, grr, gtt, Arr, K, Gt, alpha, beta, gB`, then constraints `ham, mom, gamcom`.
- **`bssn_constraints.dat`** — CSV with columns
  `time, Ham, Mom, radius_bh, mass_bh, horizon_found, mask_inner_radius,
  Gamcon`,
  written every `print_interval` steps.  Norms exclude the region inside
  `mask_inner_radius` and outside `bhmask_outer_radius`.  When the horizon
  finder fails, `horizon_found` is `False`, `radius_bh` and `mass_bh` are 0,
  and the mask keeps the last valid horizon radius.  `Gamcon` is the norm
  of the Gamma-tilde definition constraint.  Seven det(gtilde) columns
  follow (output only; see "det(gtilde) diagnostics" below):
  `det_rate, det_rate_r, det_rate_ko, det_corr, det_min, det_dev, det_l2`.

---

## To Do

+ Test explicit 642 derivs
+ Test advection derivs
+ remove ghost points for output
+ convergence test RK4
+ What's the accuracy gain?
+ Speed test of matrix solver methods
+ Add option to filter derivs.
+ Add option for multiple filters
+ Build compact advective deriv.
+ Convergence testing all around
+ Check derivs of all BSSN functions in test scripts
+ Comment and label test scripts

## Done

+ Validate the RHS using ingoing-EF data
+ Put in extended domain
+ output log grid
+ Make advective derivs more efficient using NUMBA
+ Sommerfeld outer boundary conditions
+ Add KO dissipation
+ Add option to mask constraints near punctures
+ Enforce det(gtilde) = 1 after every RK stage (`enforce_det`)
+ Optional log KO on the conformal metric (`log_ko`)

## Sommerfeld residual tail

The outer Sommerfeld condition assumes every field is an outgoing wave with
a known falloff.  The remaining nonradiative part of the solution makes the
boundary RHS disagree with the bulk equations.  Following the Einstein
Toolkit's NewRad, the boundary RHS is corrected using the last physical point
`a` on each outer side:

```
E_a      = bulk_RHS(a) - Sommerfeld_RHS(a)
RHS(R)   = Sommerfeld_RHS(R) + (R_a / R)^3 E_a,      R = |r|
```

The correction is recomputed at every Runge-Kutta stage and changes only the
boundary points.  `gtt` is corrected in the radiated variable
`q = gtt/r^2 - 1`.  It is on by default; set `sommerfeld_tail = false` at the
top level of the parameter file (before any table) to recover the plain
Sommerfeld condition.

The gain depends on the constraint, the domain and the time.  Over the
outermost 5 M at t = 2 M it lowers the constraint norms by factors of
10^2-10^4 with E642 and 10^3-10^5 with JT4 and JT6 on a +-100 M domain.
On a +-20 M domain the factors are smaller (Gamcon only 60-300x).  JP6 is
currently broken (not convergent), and with it the correction makes the
outer norms worse.

The correction also reduces what the boundary reflects into the interior: on
a +-20 M domain, compared with a +-100 M run, the error inside |r| < 10 M is
10-250x smaller up to t = 25 M and still about 2x smaller at t = 40 M (JT4
and E642).  It is not better at every time, though: in E642 runs on +-20 M
to t = 50 M, the time-averaged outer norms are lower (Ham 10x, Mom 2.5x,
Gamcon 1.7x), but outer Mom and Gamcon are up to 1.9x larger for
t = 25-34 M.  It does not make the boundary convergent: the error that
remains comes from the R^-3 model, so it does not shrink with resolution, and
once it reaches the interior it sets a floor on the constraints there.

Background: [NewRad documentation](https://einsteintoolkit.org/thornguide/EinsteinEvolve/NewRad/documentation.html).

## det(gtilde) = 1 enforcement

Lagrangian BSSN keeps det(gtilde) = `grr (gtt/r^2)^2` = 1 in the continuum,
but the discrete scheme does not.  The main source is KO dissipation, which
filters `grr` and `gtt` separately; it outweighs the RHS by 5-1000x at every
radius.  Away from the puncture this drift converges away (about h^8 for
r > 2).  In the first cells it does not, and on a +-20 M domain at h = 0.05
(E642, KO6 sigma 0.5) det collapses there and `chi` goes non-finite at
about 78 M.

With `enforce_det = true`, `apply_bcs` rescales `grr` and `gtt` by
det^(-1/3) at the end of every RK stage, as SENR/NRPy do (Ruchlin, Etienne
and Baumgarte 2018).  The isotropic rescale is the closest point on det = 1
in log-metric space and keeps the ratio `grr r^2 / gtt`.  On the half
domain the mirror ghosts of `grr` and `gtt` are refilled afterwards.  A
non-positive or non-finite det raises `FloatingPointError`.  The cost is
about 2-4% of an RK stage.  The projection runs in `apply_bcs`, so a driver
that builds `BSSN` itself must pass `apply_bc = BCType.FUNCTION`, as
`solver.py` does.

`initialize()` also re-splits initial data that are off det = 1, at every
point with |det - 1| > 1e-12.  It keeps the physical metric and extrinsic
curvature: `gtilde`, `chi` and `Arr` are multiplied by f = det^(-1/3), and
`Gt` gets the exact matching change.  The puncture and Eddington-Finkelstein
data already satisfy det = 1, and they are bitwise unchanged.

`enforce_det = false` reproduces runs made before this option existed,
bitwise.  Set it explicitly in parameter files whose recorded results you
need to reproduce.

### det(gtilde) diagnostics

`bssn_constraints.dat` reports how far each RK stage moves D = det(gtilde) =
`grr (gtt/r^2)^2` off 1, measured in `apply_bcs` before the rescale (with
`enforce_det = false` they track the unprojected drift).  Each value is the
maximum (for `det_min`, the minimum) over all stages since the previous row,
over interior points without the BH mask; the t = 0 row is NaN.

| column | meaning |
|---|---|
| `det_rate` | max \|d ln D/dt\| of the full RHS (equations + filters). Per unit time, so it compares across resolutions. For the Lagrangian system it vanishes identically in the continuum; without KO what remains is the upwind-vs-centred advection mismatch, zero when `beta = 0` |
| `det_rate_r` | \|r\| where `det_rate` peaks |
| `det_rate_ko` | the same rate from the RHS filter (KO) term alone, `K_rr/grr + 2 K_tt/gtt`; zero for `log_ko` on det = 1 data |
| `det_corr` | max \|ln D\|, the size of the correction the rescale applies (each component by D^(-1/3)) |
| `det_min` | min D, as Dendro-GR's `MIN_DET_GT` (pre-enforcement, interval-reset) |
| `det_dev` | max \|D - 1\|, the literature's `D` (or `S`) constraint residual |
| `det_l2` | sqrt(dr sum (ln D)^2) |

`det_corr`, `det_dev` and `det_l2` scale with the stage step (dt), so compare
them only at equal `cfl` and spacing; use `det_rate` across resolutions.
The diagnostics do not change the evolution (bitwise; tested).  They run in
numba kernels; at Nx = 801 they add 2-6% to the 1D step time.

### Alternation-gated KO (`ko_gate`, opt-in)

KO6 is `-(sigma/64h) d3^T d3 u` with `d3` the third difference.  For the
fields listed in `ko_gate` the term becomes `-(sigma/64h) d3^T W d3 u`,
with `w_m = s_{m-1} s_m` and `s_k = max(-t_k t_{k+1}, 0) / ((t_k^2 +
t_{k+1}^2)/2 + delta^2)` in [0, 1], where `t = d3 u`.  So w = 1 on the
odd-even mode, and w = 0 wherever `d3 u` does not change sign twice in a
row.  Puncture power laws |r - r0|^p (p = 1 to 6, any sub-cell offset,
asymmetric amplitudes) change sign at most once, so KO6's first-cell kick
on them (which drives chi and alpha negative) is removed exactly.  The
frozen operator is negative semidefinite and bounded by KO6.  Its dead
zone: noise smaller than about |h^3 u'''|/8, the background's own third
difference, is not damped.

Evidence (half domain, E642, KO6 sigma .5, det rescale, `ko_gate =
["chi", "alpha"]` vs standard KO; R = 80, h = .05/.025/.0125, 60 M): all
runs complete.  Standard KO first drives chi negative within .01-.04 M at
every h (min -2.9e-4/-1.3e-4/-4.7e-5); with the gate chi stays positive at
every RK stage at h = .05 and .025, and at h = .0125 first dips at 22.5 M
to -3.8e-7.  Min alpha improves from -3.2e-4/-5.4e-3/-7.5e-3 to
-2.9e-6/-4.9e-4/-2.2e-4.  The remainder comes from two terms at the
alpha minimum (per-stage attribution, R = 20): at h = .05 the upwind
lapse advection alone; at h = .025 also the gated KO, which stays on
next to an under-resolved one-cell alpha bump (its third differences
alternate like noise) and pushes about twice as hard as advection.
H in [.5, 2) converges at the same rate: it is 35x lower than standard
KO at 10 M (h = .0125) and 1.4-2x higher at 20-60 M.  H in [2, 6) and the
horizon mass agree.  Gating every field is not recommended: it lowers
early H but raises H 100x at 20 M on the finest grid.

### Lapse positivity limiter (`lapse_positivity`, opt-in)

For 1+log and harmonic slicing the gauge source `-alpha^2 f(alpha) K`
vanishes at alpha = 0, so in the continuum only transport can reach zero,
and transport preserves sign.  Discretely two terms cross it: the upwind
advection stencil and KO dissipation.  With `lapse_positivity = true` the
alpha rate is split as `S + A_L + X`: `S` is the rest of the RHS, `A_L`
is first-order upwind advection (a convex combination for
`beta dt / h <= 1`), and `X = (A_H - A_L) + KO` is the anti-diffusive
remainder (`A_H` is the advection stencil actually used).  In each cell
`X` is scaled by the largest theta in [0, 1] that keeps `alpha + dt (S +
A_L + theta X) >= 0`.  theta = 1, the unlimited rate to round-off,
wherever no crossing would occur; the state is never clipped.  The
solver sets the step bound (`positivity_tau = dt`).  Under shock-avoiding
slicing the source itself crosses zero; the limiter does not stop that and
only drops `X` in cells already crossing, so leave it off there.

Evidence (half domain, E642, KO6 sigma .5, det rescale): per-stage
attribution at the alpha minimum puts the remaining negative alpha on
advection (h = .05) and on gated KO beside an under-resolved one-cell
alpha bump (h = .025).  With `ko_gate = ["chi", "alpha"]` and the limiter
(R = 80, h = .05/.025/.0125, 60 M), min alpha over every RK stage is
>= -1e-22 (gate alone: -2.9e-6/-4.9e-4/-2.2e-4); H in [.5, 2) and the
horizon mass equal the gate-only runs to the printed digits.  With
standard KO and the limiter (R = 20, 40 M) alpha is likewise >= -1.4e-21
and H is unchanged (halved at h = .0125, 10 M).  The same limiter on chi
fails: it lets the first-cell chi drain to ~1e-26 and the run crashes at
h = .0125, because chi = 0 is singular in BSSN while alpha = 0 is not.

### Log KO on the conformal metric (`log_ko`, opt-in)

`log_ko = true` removes the det drift at its source instead of projecting it
away.  RHS filters act on `ln grr` and `ln(gtt/r^2)`, and the RHS terms
become `grr KO(ln grr)` and `gtt KO(ln(gtt/r^2))`; all other fields are
filtered as before.  KO is linear, so the filter's contribution to
d ln det / dt is KO(ln det): zero on det = 1, and dissipative for det
error.  It is not standard BSSN (production 3D codes filter the metric
components), so it is off by default.  It works with or without
`enforce_det`; with it on, the per-stage rescale has almost nothing left to
do.

Measured on a +-80 M domain (E642, KO6 sigma 0.5, 1+log, eta = 2, to 100 M;
RMS over 0.5 <= r < 2 at h = 0.05 / 0.025 / 0.0125):

| | standard KO + `enforce_det` | `log_ko` (+/- `enforce_det`) |
|---|---|---|
| Hamiltonian, t = 100 | 1.8e-3 / 3.7e-5 / 2.3e-8 | 1.6e-3 / 6.6e-5 / 1.1e-7 |
| Hamiltonian, t = 10 | 1.8e-2 / 2.4e-4 / 3.8e-6 | 2.0e-2 / 2.6e-4 / 1.2e-7 |
| Momentum, t = 100 | 2.9e-2 / 6.9e-4 / 3.9e-7 | 1.7e-3 / 3.0e-4 / 5.1e-7 |
| Gamma constraint, t = 100 | 9.4e-4 / 1.8e-5 / 2.5e-8 | 7.3e-4 / 3.1e-5 / 4.4e-8 |
| min chi over the run | -2.9e-4 / -1.3e-4 / -4.7e-5 | -3.5e-4 / -1.7e-4 / -7.9e-5 |

Standard KO without either option crashes at h = 0.05 near 80 M; `log_ko`
alone does not.  The trade: no early Hamiltonian spike at fine resolution
and lower momentum error at coarse resolution, against 2-5x higher late
Hamiltonian error at fine resolution.  Long runs (half domain, R = 160 M)
with `log_ko` and `enforce_det` reach 400 M at h = 0.05 and 0.025, where
standard KO + `enforce_det` stops
at 263 and 343 M, but both are already degraded by the outer gauge drift
after about 280 M.
