"""Optional corrections to the Sommerfeld boundary RHS.

Default (sommerfeld_tail_model = "single"): the NewRad-style one-anchor
R^-3 residual correction.  For X (or q = gtt/r**2 - 1), continue the
nonradiative residual E = bulk_RHS - Sommerfeld_RHS from the nearest
physical interior point:

    RHS(R) = Sommerfeld_RHS(R) + (R_anchor/R)**3 * E_anchor.

Optional research control (sommerfeld_tail_model = "ls2"): fit two residual
powers, R^-3 and R^-4, by overdetermined least squares over a contiguous
physical-width window of interior anchors, then evaluate that model at the
boundary cells.  Geometry is cached per grid; only boundary cells are written.
The default remains the one-anchor correction.
"""
import numpy as np
from numba import njit


def geometry(r, ng, extended_domain):
    """Return boundary indices, one physical anchor per side, and R^-3 weights."""
    if ng < 1 or len(r) < 2 * ng + 1:
        raise ValueError("Insufficient physical points for Sommerfeld tail")
    boundaries = [np.arange(len(r) - ng, len(r))]
    anchors = [len(r) - ng - 1]
    if extended_domain:
        boundaries.append(np.arange(ng))
        anchors.append(ng)
    boundaries = np.asarray(boundaries, dtype=np.int64)
    anchors = np.asarray(anchors, dtype=np.int64)
    rb, ra = np.abs(r[boundaries]), np.abs(r[anchors])
    if np.any(rb == 0) or np.any(ra == 0):
        raise ValueError("Tail boundary and anchors must have nonzero radius")
    return boundaries, anchors, (ra[:, None] / rb)**3


def ls2_geometry(r, ng, extended_domain, width):
    """Boundary indices and contiguous physical anchors of given coordinate width.

    Anchors start at the last physical point on each outer side and run inward
    while | |r| - R_end | <= width.  The ng boundary/ghost cells are excluded.
    """
    if ng < 1 or len(r) < 2 * ng + 3:
        raise ValueError("Insufficient physical points for LS2 Sommerfeld tail")
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("sommerfeld_tail_width must be a positive finite number")

    def side(first_physical, inward):
        R_end = abs(r[first_physical])
        if R_end == 0:
            raise ValueError("Tail boundary and anchors must have nonzero radius")
        # Subtracting grid coordinates loses precision on the scale of R_end.
        tol = 4 * np.spacing(float(R_end))
        idxs = []
        i = first_physical
        n = len(r)
        phys_lo, phys_hi = ng, n - ng - 1
        while phys_lo <= i <= phys_hi:
            Ri = abs(r[i])
            if Ri == 0 or abs(Ri - R_end) > width + tol:
                break
            if r[first_physical] * r[i] < 0:
                break
            idxs.append(i)
            i += inward
        if len(idxs) < 2:
            raise ValueError(
                "LS2 tail needs at least two physical anchors; "
                f"got {len(idxs)} at R={R_end} with width={width}"
            )
        return np.asarray(idxs, dtype=np.int64)

    boundaries = [np.arange(len(r) - ng, len(r), dtype=np.int64)]
    anchors = [side(len(r) - ng - 1, -1)]
    if extended_domain:
        boundaries.append(np.arange(ng, dtype=np.int64))
        anchors.append(side(ng, 1))
    if any(np.any(np.abs(r[b]) == 0) for b in boundaries):
        raise ValueError("Tail boundary and anchors must have nonzero radius")
    # The least-squares fit is linear and the grid is fixed: cache the map
    # from anchor residuals to boundary corrections once per grid.
    na = max(len(a) for a in anchors)
    packed = np.full((len(anchors), na), -1, dtype=np.int64)
    weights = np.zeros((len(anchors), ng, na), dtype=np.float64)
    for i, (boundary, anchor) in enumerate(zip(boundaries, anchors)):
        R0 = abs(r[anchor[0]])
        A = np.column_stack(((R0 / np.abs(r[anchor]))**3,
                             (R0 / np.abs(r[anchor]))**4))
        B = np.column_stack(((R0 / np.abs(r[boundary]))**3,
                             (R0 / np.abs(r[boundary]))**4))
        packed[i, :len(anchor)] = anchor
        weights[i, :, :len(anchor)] = B @ np.linalg.pinv(A)
    return np.asarray(boundaries, dtype=np.int64), packed, weights


@njit(cache=True)
def apply_ls2(dtu, x, dx, r, power, asymptote, speed,
              boundaries, anchors, weights, spherical_gtt=False):
    """Apply a cached two-power LS2 residual tail; write only boundary cells.

    For spherical_gtt, x and dx are q and Dq; RHS units are converted here.
    Physical anchors are never overwritten.
    """
    for side in range(anchors.shape[0]):
        for j in range(boundaries.shape[1]):
            correction = 0.0
            for k in range(anchors.shape[1]):
                a = anchors[side, k]
                if a < 0:
                    break
                R = abs(r[a])
                S = -speed * (np.sign(r[a]) * dx[a] + power * (x[a] - asymptote) / R)
                bulk = dtu[a] / (R * R) if spherical_gtt else dtu[a]
                correction += weights[side, j, k] * (bulk - S)
            b = boundaries[side, j]
            R = abs(r[b])
            value = -speed * (np.sign(r[b]) * dx[b] + power * (x[b] - asymptote) / R)
            value += correction
            dtu[b] = R * R * value if spherical_gtt else value


@njit(cache=True)
def apply(dtu, x, dx, r, power, asymptote, speed,
          boundaries, anchors, weights, spherical_gtt=False):
    """Apply a tail using current-stage ordinary derivatives and bulk RHS.

    For spherical_gtt, x and dx are q and Dq; RHS units are converted here.
    Physical anchors are never overwritten by this routine.
    """
    for side in range(anchors.shape[0]):
        a = anchors[side]
        R = abs(r[a])
        S = -speed * (np.sign(r[a]) * dx[a] + power * (x[a] - asymptote) / R)
        bulk = dtu[a] / (R * R) if spherical_gtt else dtu[a]
        residual = bulk - S
        for j in range(boundaries.shape[1]):
            b = boundaries[side, j]
            R = abs(r[b])
            value = -speed * (np.sign(r[b]) * dx[b] + power * (x[b] - asymptote) / R)
            value += weights[side, j] * residual
            dtu[b] = R * R * value if spherical_gtt else value
