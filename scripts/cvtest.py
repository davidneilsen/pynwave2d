import os
import argparse
import numpy as np
import csv
from scipy.interpolate import interp1d

"""
cvtest.py

Windowed three-level self-convergence for the BSSN puncture study.

Given three run directories at resolutions O(4h), O(2h), O(h), computes the
self-convergence factor

    Q(t) = log2( ||u_4h - u_2h|| / ||u_2h - u_h|| )

for one or more fields (the evolved fields chi, grr, ... and the constraints
ham, mom, gamcom are all in the .curve files), restricted to a radial window

    r_in < |r| < r_out ,   r_in = k * r_AH(t) ,   r_out = fixed.

r_AH(t) is the apparent-horizon radius, read from a run's bssn_constraints.dat
(radius_bh column) and matched to each output time. By default r_AH comes from
the coarse (4h) run; --ah-source lets you use the fine run instead (see the
"use finest-run r_AH" refinement noted in the Roadmap). With k=1 and a fixed
r_out this only affects a few points near the inner edge.

Design notes:
  * The window is applied on the COARSE grid points (the finer runs are cubic-
    interpolated onto them), so all three levels are compared on the same set
    of points over the same region.
  * Windowing to |r| < r_out < domain edge automatically excludes the ghost
    zones (which sit at the outer boundary), so no separate ghost stripping is
    needed for the windowed metric.
  * Coarse runs are EXPECTED to go unstable and NaN-abort early. This script
    therefore compares only over the times common to all three directories and
    skips any time whose windowed error is non-finite, rather than requiring
    equal file counts.

Usage:
    python cvtest.py <dir4h> <dir2h> <dirh> -f ham chi alpha \
        --r-out 50 --k 1.0 --csv --outdir conv_out

Validation (synthetic, no runs needed):
    python cvtest.py --selftest
"""

TIME_TOL = 1e-6  # tolerance for matching output times across resolutions


# ----------------------------------------------------------------------------
# curve-file IO
# ----------------------------------------------------------------------------
def parse_curve_file(filename, field_name):
    """Return (time, Nx2 array of (x, field)) for one field in a .curve file."""
    time = None
    data = {}
    current_field = None
    field_data = []
    with open(filename, "r") as f:
        for line in f:
            if line.startswith("# TIME"):
                time = float(line.split()[2])
            elif line.startswith("#"):
                if current_field is not None:
                    data[current_field] = np.array(field_data)
                current_field = line[1:].strip()
                field_data = []
            elif line.strip():
                x, y = map(float, line.strip().split())
                field_data.append((x, y))
    if current_field is not None:
        data[current_field] = np.array(field_data)
    if field_name not in data:
        raise ValueError(
            f"Field '{field_name}' not found in {filename}. "
            f"Available: {sorted(data.keys())}"
        )
    return time, data[field_name]


def load_all_curve_data(directory, field_name):
    """Load a field from every .curve file in a directory, sorted by time.

    (Sorting by filename is wrong once step numbers gain a digit:
    bssn_10000 sorts before bssn_1250.)

    Returns (times ndarray, list of Nx2 ndarrays)."""
    files = [f for f in os.listdir(directory) if f.endswith(".curve")]
    pairs = []
    for f in files:
        time, field_data = parse_curve_file(os.path.join(directory, f), field_name)
        pairs.append((time, field_data))
    pairs.sort(key=lambda p: p[0])
    times = [p[0] for p in pairs]
    data = [p[1] for p in pairs]
    return np.array(times), data


def load_ah_radius(directory):
    """Read (times, r_AH) from a run's bssn_constraints.dat.

    Uses the mask_inner_radius column when present: the solver writes
    radius_bh = 0 when the horizon finder fails, but mask_inner_radius keeps
    the last valid horizon radius. Older files have only radius_bh.

    Returns (times ndarray, r_AH ndarray), or (None, None) if unavailable."""
    path = os.path.join(directory, "bssn_constraints.dat")
    if not os.path.exists(path):
        return None, None
    times, rah = [], []
    with open(path, "r") as f:
        reader = csv.reader(f)
        header = next(reader, None) or []
        if "mask_inner_radius" in header:
            col = header.index("mask_inner_radius")
        elif "radius_bh" in header:
            col = header.index("radius_bh")
        else:
            col = 3
        for row in reader:
            if not row:
                continue
            times.append(float(row[0]))
            rah.append(float(row[col]))
    return np.array(times), np.array(rah)


def ah_at_time(ah_times, ah_vals, t):
    """Nearest-in-time apparent-horizon radius; 0.0 if unavailable."""
    if ah_times is None or len(ah_times) == 0:
        return 0.0
    j = int(np.argmin(np.abs(ah_times - t)))
    return float(ah_vals[j])


# ----------------------------------------------------------------------------
# norms / convergence
# ----------------------------------------------------------------------------
def compute_norm(u, norm_type):
    if u.size == 0:
        return np.nan
    if norm_type == "L2":
        return np.sqrt(np.mean(u ** 2))
    elif norm_type == "Linf":
        return np.max(np.abs(u))
    elif norm_type == "L1":
        return np.mean(np.abs(u))
    raise ValueError(f"Unknown norm type: {norm_type}")


def interpolate_to(ref_points, source_data):
    interp_func = interp1d(
        source_data[:, 0], source_data[:, 1],
        kind="cubic", fill_value=np.nan, bounds_error=False,
    )
    return interp_func(ref_points)


def match_times(times_list):
    """Times common to all resolution directories (within TIME_TOL).

    Returns a list of (i0, i1, i2) index tuples into each dir's time array,
    over the intersection — tolerant of a coarse run that aborted early."""
    common = []
    t0 = times_list[0]
    for i0, t in enumerate(t0):
        idx = [i0]
        ok = True
        for tk in times_list[1:]:
            hits = np.where(np.abs(tk - t) < TIME_TOL)[0]
            if len(hits) == 0:
                ok = False
                break
            idx.append(int(hits[0]))
        if ok:
            common.append(tuple(idx))
    return common


def windowed_convergence(dir4h, dir2h, dirh, field, norm_type,
                         r_out, k, ah_source):
    """Compute Q(t) for one field over the common windowed times.

    Returns (times, Q, err1, err2, npts) as lists."""
    dirs = [dir4h, dir2h, dirh]
    times_list, data_list = [], []
    for d in dirs:
        t, data = load_all_curve_data(d, field)
        times_list.append(t)
        data_list.append(data)

    ah_dir = dir4h if ah_source == "coarse" else dirh
    ah_times, ah_vals = load_ah_radius(ah_dir)
    if ah_times is None:
        print(f"  [warn] no bssn_constraints.dat in {ah_dir}; r_in defaults to 0")

    common = match_times(times_list)
    if len(common) < len(times_list[0]):
        print(f"  [info] {field}: comparing over {len(common)} times common to "
              f"all levels (coarse dir has {len(times_list[0])}).")

    out_t, out_Q, out_e1, out_e2, out_n = [], [], [], [], []
    for (i0, i1, i2) in common:
        t = times_list[0][i0]
        u0 = data_list[0][i0]        # coarse, reference grid
        x0 = u0[:, 0]
        y0 = u0[:, 1]
        y1 = interpolate_to(x0, data_list[1][i1])
        y2 = interpolate_to(x0, data_list[2][i2])

        r_in = k * ah_at_time(ah_times, ah_vals, t)
        win = (np.abs(x0) > r_in) & (np.abs(x0) < r_out)
        # drop any points where interpolation produced NaN (outside fine domain)
        good = win & np.isfinite(y1) & np.isfinite(y2) & np.isfinite(y0)

        e1 = compute_norm((y0 - y1)[good], norm_type)
        e2 = compute_norm((y1 - y2)[good], norm_type)
        if not (np.isfinite(e1) and np.isfinite(e2)) or e1 == 0 or e2 == 0:
            continue
        out_t.append(t)
        out_Q.append(np.log2(e1 / e2))
        out_e1.append(e1)
        out_e2.append(e2)
        out_n.append(int(np.count_nonzero(good)))
    return out_t, out_Q, out_e1, out_e2, out_n


# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------
def save_to_csv(times, err1, err2, Q, npts, field, outdir):
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, f"{field}_convergence.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "err_4h_2h", "err_2h_h", "Q", "npts_in_window"])
        for row in zip(times, err1, err2, Q, npts):
            writer.writerow(row)
    print(f"  saved {csv_path}")


def plot_convergence(times, Q, field):
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=times, y=Q, mode="lines+markers", name=f"Q(t) {field}"))
    fig.update_layout(
        title=f"Windowed self-convergence Q(t): {field}",
        xaxis_title="time", yaxis_title="Q", template="plotly_white",
    )
    fig.show()


# ----------------------------------------------------------------------------
# self-test: synthetic curve files with a known convergence rate
# ----------------------------------------------------------------------------
def _selftest():
    """Build synthetic 3-level data with a known order p and check Q ≈ p.

    A p-th order scheme has error ~ h^p, so u_4h-u_2h and u_2h-u_h differ by
    2^p and Q -> p. We fake this directly to exercise the windowing/matching."""
    import tempfile

    def write_curve(path, t, x, y):
        with open(path, "w") as f:
            f.write(f"# TIME {t}\n# testfield\n")
            for xi, yi in zip(x, y):
                f.write(f"{xi:.8e} {yi:.8e}\n")

    def write_constraints(path, times, rah):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "Ham", "Mom", "radius_bh", "mass_bh"])
            for t, r in zip(times, rah):
                w.writerow([t, 0.0, 0.0, r, 1.0])

    p = 6.0
    x = np.linspace(-120.0, 120.0, 2001)
    exact = np.exp(-0.01 * x * x)
    times = [0.0, 0.4, 0.8]
    rah = [0.5, 0.45, 0.4]
    ok = True
    with tempfile.TemporaryDirectory() as base:
        dirs = []
        for lvl, hfac in enumerate([4.0, 2.0, 1.0]):
            d = os.path.join(base, f"lvl{lvl}")
            os.makedirs(d)
            for it, t in enumerate(times):
                # error ~ (hfac)^p * shape  -> ratios give Q = p
                err = (hfac ** p) * 1e-6 * np.cos(0.2 * x)
                write_curve(os.path.join(d, f"c_{it:03d}.curve"), t, x, exact + err)
            write_constraints(os.path.join(d, "bssn_constraints.dat"), times, rah)
            dirs.append(d)
        # coarse dir aborts one step early -> drop its last file to test tolerance
        os.remove(os.path.join(dirs[0], f"c_{len(times)-1:03d}.curve"))

        t, Q, e1, e2, n = windowed_convergence(
            dirs[0], dirs[1], dirs[2], "testfield", "L2",
            r_out=50.0, k=1.0, ah_source="coarse")
        print(f"selftest: matched {len(t)} times (expected {len(times)-1} after abort)")
        print(f"selftest: Q = {Q}  (expect ~{p})")
        print(f"selftest: window pts = {n}  (r_out=50 of domain 120)")
        if len(t) != len(times) - 1:
            print("  FAIL: time matching did not tolerate the aborted coarse run")
            ok = False
        if not all(abs(q - p) < 1e-3 for q in Q):
            print("  FAIL: recovered order off")
            ok = False
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Windowed three-level self-convergence for BSSN curve files.")
    parser.add_argument("dir4h", nargs="?", help="coarse O(4h) run directory")
    parser.add_argument("dir2h", nargs="?", help="medium O(2h) run directory")
    parser.add_argument("dirh", nargs="?", help="fine O(h) run directory")
    parser.add_argument("-f", "--fields", nargs="+", help="fields to analyze")
    parser.add_argument("--norm", default="L2", choices=["L2", "Linf", "L1"])
    parser.add_argument("--r-out", type=float, default=50.0,
                        help="fixed outer window radius (default 50)")
    parser.add_argument("--k", type=float, default=1.0,
                        help="inner window scale: r_in = k*r_AH (default 1)")
    parser.add_argument("--ah-source", default="coarse", choices=["coarse", "fine"],
                        help="which run supplies r_AH(t) (default coarse)")
    parser.add_argument("--csv", action="store_true", help="write per-field CSV")
    parser.add_argument("--outdir", default="conv_out", help="CSV output dir")
    parser.add_argument("--plot", action="store_true", help="show plotly plots")
    parser.add_argument("--selftest", action="store_true",
                        help="run synthetic validation and exit")
    args = parser.parse_args()

    if args.selftest:
        raise SystemExit(_selftest())

    if not (args.dir4h and args.dir2h and args.dirh and args.fields):
        parser.error("dir4h dir2h dirh and -f/--fields are required "
                     "(or use --selftest)")

    for field in args.fields:
        print(f"\n=== field: {field}  (norm={args.norm}, r_out={args.r_out}, "
              f"k={args.k}) ===")
        t, Q, e1, e2, n = windowed_convergence(
            args.dir4h, args.dir2h, args.dirh, field, args.norm,
            args.r_out, args.k, args.ah_source)
        if not Q:
            print("  no valid convergence points (all windows empty or non-finite)")
            continue
        Qa = np.array(Q)
        print(f"  times: {len(t)};  mean Q = {np.mean(Qa):.3f};  "
              f"median Q = {np.median(Qa):.3f};  last Q = {Qa[-1]:.3f}")
        if args.csv:
            save_to_csv(t, e1, e2, Q, n, field, args.outdir)
        if args.plot:
            plot_convergence(t, Q, field)


if __name__ == "__main__":
    main()
