#!/usr/bin/env python3
"""
Solver for the spherically symmetric reference-metric BSSN equations.

Same parameter-file format and outputs as bssn/solver.py:
    <output_dir>_<level>/bssn_constraints.dat   (CSV)
    <output_dir>_<level>/bssn_NNNN.curve        (fields + ham, mom, gamcom)
    <output_dir>_<level>/timing.dat, provenance.txt (+ code.diff if dirty), copy of the par file

Extra (optional) parameter keys:
    conformal_var = "chi" | "dchi"            (evolve chi or 1 - chi)
    gamma_driver  = "covariant" | "brown"     (B driven by Lam or by Brown's Gt)

Usage:  python solver.py <parfile>
"""
import csv
import os
import shutil
import subprocess
import sys
import time as _time
import tomllib

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.append(os.path.abspath(os.path.join(_here, "..")))
sys.path.append(os.path.abspath(os.path.join(_here, "..", "bssn")))

from nwave import *  # noqa: E402,F403
import bssnutils as butil  # noqa: E402  (bssn/, reused unchanged)
import gauges  # noqa: E402
from rfbssneqs import RFBSSN  # noqa: E402


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=_here,
                                   stderr=subprocess.DEVNULL).decode()


def code_state():
    """Git state of every source file this run imported from the repository.

    Returns (commit, status, dirty_files, diff).  status is "clean" when every loaded
    module is tracked and unmodified at HEAD, "dirty" otherwise, "unknown" without git.
    """
    try:
        root = _git("rev-parse", "--show-toplevel").strip()
        commit = _git("rev-parse", "HEAD").strip()
    except Exception:
        return "unknown", "unknown", [], ""
    files = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and f.endswith(".py"):
            f = os.path.realpath(f)
            if f.startswith(root + os.sep):
                files.add(os.path.relpath(f, root))
    files = sorted(files)
    status = _git("-C", root, "status", "--porcelain", "--untracked-files=all", "--", *files)
    dirty = [ln[3:] for ln in status.splitlines() if ln.strip()]
    diff = _git("-C", root, "diff", "HEAD", "--", *files) if dirty else ""
    return commit, ("dirty" if dirty else "clean"), dirty, diff


def write_provenance(output_dir, parfile, level, refine):
    import platform
    commit, state, dirty, diff = code_state()
    vers = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("scipy", "numba"):
        if mod in sys.modules:
            vers[mod] = getattr(sys.modules[mod], "__version__", "?")
    with open(os.path.join(output_dir, "provenance.txt"), "w") as pf:
        pf.write(f"code = RFBSSN\ngit_commit = {commit}\ncode_state = {state}\n")
        for f in dirty:
            pf.write(f"modified_or_untracked = {f}\n")
        pf.write(f"parfile = {os.path.basename(parfile)}\nlevel = {level}\nrefine = {refine}\n")
        pf.write(f"command = {' '.join(sys.argv)}\n")
        pf.write(f"start_time = {_time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        pf.write(f"host = {platform.node()}\nplatform = {platform.platform()}\n")
        for k, v in vers.items():
            pf.write(f"{k} = {v}\n")
    if diff:
        with open(os.path.join(output_dir, "code.diff"), "w") as df:
            df.write(diff)


def require_finite_state(u, step, names):
    for k, v in enumerate(u):
        if not np.isfinite(v).all():
            raise FloatingPointError(f"Non-finite evolved field {names[k]} at step {step}")


def update_horizon_tracking(radius, mass, previous_guess, previous_mask_radius):
    if radius is not None and np.isfinite(radius) and radius > 0.0:
        return radius, mass, radius, radius
    return 0.0, 0.0, previous_guess, previous_mask_radius


def refine_factor(params):
    """Grid refinement factor relative to the level-0 grid: 2**level, or the
    optional float `refine` (e.g. 8/3 for h = 0.03 from h0 = 0.08).  Nx, Nt,
    output and print intervals are multiplied by it; they must stay integers."""
    level = params.get("level", 0)
    f = params.get("refine", None)
    return float(1 << level) if f is None else float(f)


def scaled_int(n, fac, name):
    v = n * fac
    if abs(v - round(v)) > 1e-6:
        raise ValueError(f"{name} * refine = {v} is not an integer")
    return int(round(v))


def setup(params):
    """Build grid, operators, filters and equations from a parameter dict."""
    nx0 = params["Nx"]
    if nx0 % 2 != 0:
        nx0 -= 1
    if not ("Xmin" in params and params["Xmin"] < 0.0):
        raise ValueError("RFBSSN needs the two-sided domain (Xmin < 0)")
    params["Nx"] = scaled_int(nx0, refine_factor(params), "Nx") + 1
    g = Grid1D(params, cell_centered=True)
    r = g.xi[0]
    if params.get("upwind_background", None) not in (None, "", "none"):
        # Explicit runs only: the hybrid's background D1 must be explicit.
        d1 = params.get("D1")
        if not (isinstance(d1, list) and d1[0] in ("ME4", "ME6", "ME8")):
            raise ValueError("upwind_background needs an explicit hybrid "
                             "(D1 = ['ME4' or 'ME6', core]); CFD runs advect "
                             "with the CFD outside the core")
    D1, D2 = butil.init_derivative_operators(r, params)
    g.set_D1(D1)
    g.set_D2(D2)
    g.set_filter(butil.init_filter(r, params))
    lapse_gauge, shift_damping = gauges.build_gauges(params)
    if params.get("bssn_outer_bc", "Sommerfeld") != "Sommerfeld":
        raise ValueError("RFBSSN supports bssn_outer_bc = 'Sommerfeld' only")
    eqs = RFBSSN(
        g, params["Mass"], shift_damping,
        lapse_gauge=lapse_gauge,
        sommerfeld_tail=params.get("sommerfeld_tail", True),
        enforce_det=params.get("enforce_det", True),
        upwind_advection=params.get("upwind_advection", None),
        upwind_region=params.get("upwind_region", "all"),
        upwind_background=params.get("upwind_background", None),
        ko_shift=params.get("ko_shift", 0.0),
        conformal_var=params.get("conformal_var", "chi"),
        gamma_driver=params.get("gamma_driver", "covariant"),
    )
    for key in ("log_ko", "lapse_positivity"):
        if params.get(key, False):
            raise ValueError(f"{key} is not implemented in RFBSSN")
    if params.get("ko_gate", []):
        raise ValueError("ko_gate is not implemented in RFBSSN")
    eqs.initialize(g, params)
    return g, eqs


def write_curve(filename, time, x, eqs):
    with open(filename, "w") as f:
        f.write(f"# TIME {time}\n")
        for names, arrs in ((eqs.u_names, eqs.u), (eqs.c_names, eqs.C)):
            for name, arr in zip(names, arrs):
                f.write(f"# {name}\n")
                for xi, di in zip(x, arr):
                    f.write(f"{xi:.8e} {di:.8e}\n")


def main(parfile):
    with open(parfile, "rb") as f:
        params = tomllib.load(f)
    for k, test in (("NGhost", lambda v: 2 <= v <= 4), ("cfl", lambda v: 0 < v < 1),
                    ("Nt", lambda v: v > 0), ("Mass", lambda v: v >= 0)):
        if not test(params[k]):
            raise ValueError(f"bad parameter {k} = {params[k]}")

    level = params.get("level", 0)
    g, eqs = setup(params)
    r = g.xi[0]
    dr = g.dx[0]
    Nr = len(r)
    print(f"RFBSSN: N = {Nr}, dr = {dr}, D1 = {g.D1.get_type()}, D2 = {g.D2.get_type()}, "
          f"conformal_var = {eqs.conformal_var}, gamma_driver = {eqs.gamma_driver}")
    require_finite_state(eqs.u, 0, eqs.u_names)

    fac = refine_factor(params)
    output_dir = params["output_dir"] + "_" + str(params.get("level_label", level))
    output_interval = scaled_int(params["output_interval"], fac, "output_interval")
    print_interval = max(1, round(params["print_interval"] * fac))
    os.makedirs(output_dir, exist_ok=True)
    try:
        shutil.copy(parfile, os.path.join(output_dir, os.path.basename(parfile)))
    except shutil.SameFileError:
        pass
    write_provenance(output_dir, parfile, level, refine_factor(params))

    Nt = scaled_int(params["Nt"], fac, "Nt")
    time = 0.0
    dt = params["cfl"] * dr
    rk4 = RK4(eqs, g)

    rmask = params.get("bhmask_outer_radius", 75.0)
    kmask = params.get("bhmask_inner_scale_factor", 1.0)
    bhmask = np.ones(Nr, dtype=int)
    rbh_guess = 0.7
    mask_radius = 0.0

    def diagnostics():
        nonlocal rbh_guess, mask_radius
        eqs.cal_constraints(eqs.u, g)
        rbh, mbh, _ = eqs.find_horizon(g, rbh_guess)
        found = rbh is not None and np.isfinite(rbh) and rbh > 0.0
        rbh, mbh, rbh_guess, mask_radius = update_horizon_tracking(rbh, mbh, rbh_guess, mask_radius)
        eqs.set_ah(rbh, mbh)
        butil.set_bhmask(bhmask, r, mask_radius, rmask, kmask)
        return rbh, mbh, found

    rbh, mbh, found = diagnostics()
    print(f"Horizon at {rbh:.4f}, mass {mbh:.6f}")
    write_curve(f"{output_dir}/bssn_0000.curve", 0.0, r, eqs)

    confile = open(f"{output_dir}/bssn_constraints.dat", "w", newline="")
    writer = csv.writer(confile)
    writer.writerow(["time", "Ham", "Mom", "radius_bh", "mass_bh", "horizon_found",
                     "mask_inner_radius", "Gamcon", "det_dev"])

    def write_row():
        writer.writerow([time, l2norm_mask(eqs.C[0], dr, bhmask), l2norm_mask(eqs.C[1], dr, bhmask),
                         rbh, mbh, found, mask_radius, l2norm_mask(eqs.C[2], dr, bhmask),
                         eqs.pop_det_dev()])
        confile.flush()

    write_row()

    t_wall0 = _time.perf_counter()

    def write_timing(steps_done, aborted):
        t_wall = _time.perf_counter() - t_wall0
        per = t_wall / steps_done if steps_done else float("nan")
        with open(os.path.join(output_dir, "timing.dat"), "w") as tf:
            tf.write(f"N = {Nr}\nlevel = {level}\nNt_target = {Nt}\nsteps_done = {steps_done}\n")
            tf.write(f"aborted = {aborted}\nfinal_time = {time}\nwall_seconds = {t_wall:.6f}\n")
            tf.write(f"wall_seconds_per_step = {per:.6e}\n")
        print(f"Timing: {steps_done} steps in {t_wall:.2f}s, aborted={aborted}")

    steps_done = 0
    for i in range(1, Nt + 1):
        try:
            rk4.step(eqs, g, dt)
            require_finite_state(eqs.u, i, eqs.u_names)
        except FloatingPointError:
            write_timing(steps_done, aborted=True)
            confile.close()
            raise
        time += dt
        if i % print_interval == 0 or i % output_interval == 0:
            rbh, mbh, found = diagnostics()
        if i % print_interval == 0:
            write_row()
            if i % (20 * print_interval) == 0:
                print(f"step {i}, t={time:.3f}, rAH={rbh:.4f}, M_AH={mbh:.6f}, "
                      f"|Ham|={l2norm_mask(eqs.C[0], dr, bhmask):.3e}, "
                      f"|Mom|={l2norm_mask(eqs.C[1], dr, bhmask):.3e}, "
                      f"|Gam|={l2norm_mask(eqs.C[2], dr, bhmask):.3e}, "
                      f"alpha_min={eqs.u[eqs.U_ALPHA].min():.4f}", flush=True)
        if i % output_interval == 0:
            write_curve(f"{output_dir}/bssn_{i:04d}.curve", time, r, eqs)
        steps_done = i

    write_timing(steps_done, aborted=False)
    confile.close()
    if params.get("save_final_state", False):
        # full-precision final state (the .curve files keep 8 digits)
        np.savez(f"{output_dir}/final_state.npz", r=r, time=time,
                 **{n: a for n, a in zip(eqs.u_names, eqs.u)},
                 **{n: a for n, a in zip(eqs.c_names, eqs.C)})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage:  python solver.py <parfile>")
        sys.exit(1)
    main(sys.argv[1])
