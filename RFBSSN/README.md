# RFBSSN: reference-metric BSSN in spherical symmetry

RFBSSN is a 1D spherically symmetric BSSN evolution code. It uses the
covariant (reference-metric) BSSN formulation with a flat spherical reference
metric, after Brown (2009), Montero & Cordero-Carrión (2012) and Baumgarte et
al. (2013). It is a sibling of `../bssn` (Brown 2008), and every evolved
variable is O(1) or small. The equations are in [EQUATIONS.md](EQUATIONS.md).

## Running

From `RFBSSN/`:

```
python solver.py params.toml                     # example: E4, dx = 0.04, t = 50
python gen_runs.py --campaign e4 --configs E4 --levels 1 2 --sigma 0.1          # write pars
python gen_runs.py --campaign e4 --configs E4 C4h --levels 1 --width 0.5 --run -j 2
```

`gen_runs.py` uses the par template, configs (`E4`, `C4`, `C4h`, `C6h`, ...)
and grid ladder from `bssn/gen_puncture_runs.py`, and adds the RFBSSN keys.
It writes the par files to `runs/<campaign>/pars/` and the outputs to
`runs/<campaign>/<config>_<level>/`. It runs at most 2 jobs at once.

## Parameters

The par file uses the same TOML keys as bssn/. RFBSSN supports these:

* the grid keys: `Nx`, `Xmin<0`, `Xmax`, `level`, `NGhost`, `cfl`, `Nt`;
* the operator keys: `D1`, `D2`, `BHMask*`, `DerivSolveMethod`;
* the `[[filters]]` block;
* the gauge tables: `[lapse]` and `[shift_damping]`, from bssn/gauges (first-order lapse gauges only);
* the boundary keys: `bssn_outer_bc = "Sommerfeld"` and `sommerfeld_tail`;
* `enforce_det`, `upwind_advection` and `upwind_region` (`"mask"`: upwind only inside the BHMask hybrid's explicit region, blended with its mask, as in bssn; with a compact `D1`, upwinding everywhere is refused: compact runs advect with the compact derivative);
* the data keys: `Mass`, `collapsed_lapse`, `initial_data = "Puncture"`;
* the output keys: `output_dir`, `output_interval`, `print_interval`,
  `bhmask_outer_radius`, `bhmask_inner_scale_factor`.

These bssn options are rejected: `log_ko`, `ko_gate`, `lapse_positivity`,
the telegrapher lapse, the sponge BC, and
Eddington-Finkelstein data.

There are two RFBSSN-only keys:

| key | values | meaning |
|---|---|---|
| `conformal_var` | `"chi"` (default), `"dchi"` | evolve χ or δχ = 1 − χ |
| `gamma_driver` | `"covariant"` (default), `"brown"` | drive B with Λ̄^r, or with Brown's Γ̃^r = Λ̄^r − 2/(br) (bssn's continuum gauge) |

## Outputs

The outputs are the same as bssn/, so `bssn/window_norms.py` and the other
bssn analysis scripts read them unchanged.

* `bssn_constraints.dat`: CSV with `time, Ham, Mom, radius_bh, mass_bh,
  horizon_found, mask_inner_radius, Gamcon, det_dev`. The norms are computed
  as in bssn: `l2norm_mask` over r_AH < |r| < `bhmask_outer_radius`.
  `det_dev` is max |ab² − 1| before the projection.
* `bssn_NNNN.curve`: the fields `chi|dchi, ha, hb, Aa, K, Lam, alpha, beta, B`
  and the constraints `ham, mom, gamcom`.
* `timing.dat`, `provenance.txt`, and a copy of the par file.

## Evolved variables

`chi` (or `dchi`), `ha = gbar_rr − 1`, `hb = gbar_thth/r² − 1`,
`Aa = Abar^r_r`, `K`, `Lam = Lambdabar^r`, `alpha`, `beta = beta^r` and
`B = B^r`. Only `Aa` is evolved; `Abar^th_th = −Aa/2` is imposed, so the
trace is exactly zero. The parities are listed in EQUATIONS.md §1.

## Differences from bssn/

* **No r² background.** bssn evolves g_tt ≈ r² (up to ~1.4e4), Brown's
  Γ̃^r ≈ −2/r, and A_rr. RFBSSN evolves h_b = g_tt/r² − 1, the vector
  Λ̄^r (zero in flat space), and the mixed A_a. The flat-space parts of the
  Hamiltonian constraint cancel analytically.
* **Covariant Ricci term.** The A_a equation contains Λ̄' − Λ̄/r. Brown's
  equation contains Γ̃' alone. The difference is the connection-constraint
  term (2/3) αχ (Λ̄ − Δ)/r (EQUATIONS.md §8).
* **Default Γ-driver.** The default drives B with the vector Λ̄^r.
  `gamma_driver = "brown"` reproduces bssn's driver.
* **Derivatives of χ and α.** These are taken of χ − 1 and α − 1, because
  the compact operators do not annihilate constants exactly.
* **Outer boundary.** The Sommerfeld conditions are applied to deviations
  with constant asymptotes. No special g_tt treatment is needed.

## Reused code (not modified)

RFBSSN reuses this code from nwave/ and bssn/ without changing it:

* from nwave/: the grid, operators, filters and RK4;
* from bssn/: `bssnutils.init_derivative_operators`, `init_filter`, `set_bhmask`;
* from bssn/: the `gauges` package, `sommerfeld_tail`, `bssneqs.find_ah_zero`,
  `window_norms.read_curve`, and the `gen_puncture_runs` par template.

## Files

* `rfbssn_kernel.py`: the pointwise RHS, constraints and expansion. It uses
  plain arithmetic, so it runs on numpy arrays and on sympy expressions.
* `rfbssneqs.py`: the `RFBSSN` equations class. It handles derivatives,
  advection, boundary conditions, the det projection, the constraints and the AH.
* `solver.py`: the driver; `gen_runs.py`: the run generator; `params.toml`: an example.
* `derivation/derive.py`: the symbolic checks against the 3D covariant
  equations and against bssn's coded equations.
* `tests/test_flat.py`: test 1, flat space.
* `tests/ham_floor_t0.py` and `tests/ham_floor_terms.py`: the Hamiltonian
  round-off floor at t = 0, by term, against mpmath.
* `tests/convergence.py`: three-level self-convergence (cell-centred levels,
  6th-order midpoint interpolation).
* `tests/compare_bssn.py` and `tests/compare_constraints.py`: comparisons with bssn runs.
