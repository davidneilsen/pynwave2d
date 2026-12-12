"""
Reference-metric (covariant) BSSN in spherical symmetry, flat spherical
reference metric, on the two-sided domain [-Xmax, Xmax] used by bssn/.

Equations: EQUATIONS.md.  Pointwise algebra: rfbssn_kernel.py (verified
symbolically by derivation/derive.py).  This file does the grid work:
derivatives, advection, outer boundary conditions, det(gbar) projection,
constraints and the apparent-horizon finder.

Evolved fields (u_names):
    0  chi  or dchi = 1 - chi   (conformal_var = "chi" | "dchi")
    1  ha   = gbar_rr - 1
    2  hb   = gbar_thth / r^2 - 1
    3  Aa   = Abar^r_r          (Abar^th_th = -Aa/2, not evolved)
    4  K
    5  Lam  = Lambdabar^r
    6  alpha
    7  beta = beta^r
    8  B    = B^r
"""
import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(_here, "..")))
sys.path.append(os.path.abspath(os.path.join(_here, "..", "bssn")))

from nwave import *  # noqa: E402,F401,F403
import gauges  # noqa: E402  (bssn/gauges, reused unchanged)
import sommerfeld_tail as tail_bc  # noqa: E402  (bssn/sommerfeld_tail.py)
from bssneqs import find_ah_zero  # noqa: E402

import rfbssn_kernel as kern  # noqa: E402


class RFBSSN(Equations):
    U_CHI, U_HA, U_HB, U_AA, U_K, U_LAM, U_ALPHA, U_BETA, U_B = range(9)
    C_HAM, C_MOM, C_GAM = range(3)

    def __init__(
        self,
        g,
        M,
        eta,
        apply_bc=BCType.FUNCTION,
        lapse_gauge=None,
        sommerfeld_tail=True,
        enforce_det=True,
        upwind_advection=None,
        upwind_region="all",
        upwind_background=None,
        conformal_var="chi",
        gamma_driver="covariant",
        lambda_lapse=1.0,
        lambda_shift=1.0,
        ko_shift=0.0,
    ):
        r = g.xi[0]
        if r[0] >= 0.0:
            raise ValueError("RFBSSN runs on the two-sided domain only (Xmin < 0)")
        if np.any(r == 0.0):
            raise ValueError("grid has a point at r = 0; use the cell-centred grid")
        super().__init__(9, g, apply_bc)

        self.M = M
        self.lapse_gauge = gauges.OnePlusLog() if lapse_gauge is None else lapse_gauge
        if self.lapse_gauge.n_aux:
            raise NotImplementedError("second-order lapse gauges are not ported to RFBSSN")
        self.shift_damping = eta if isinstance(eta, gauges.ShiftDamping) else gauges.ConstantEta(eta)
        if conformal_var not in ("chi", "dchi"):
            raise ValueError("conformal_var must be 'chi' or 'dchi'")
        self.conformal_var = conformal_var
        # chi = c0 + csign * u[0]
        self._c0, self._cs = (0.0, 1.0) if conformal_var == "chi" else (1.0, -1.0)
        if gamma_driver not in ("covariant", "brown"):
            raise ValueError("gamma_driver must be 'covariant' or 'brown'")
        self.gamma_driver = gamma_driver
        self.lambda_lapse = lambda_lapse
        self.lambda_shift = lambda_shift
        self.enforce_det = bool(enforce_det)
        self.sommerfeld_tail = bool(sommerfeld_tail)
        if upwind_advection in (None, "", "none"):
            self._advec_fn = None
        elif upwind_advection == "E4":
            self._advec_fn = ExplicitFirst44_1D.advec_grad
        elif upwind_advection == "E6":
            self._advec_fn = ExplicitFirst642_1D.advec_grad
        elif upwind_advection == "E8":
            self._advec_fn = advec_grad_E8
        else:
            raise ValueError("upwind_advection must be None, 'E4', 'E6' or 'E8'")
        # upwind_region = "mask": upwind only where the BHMask hybrid uses its
        # explicit operator, blended with the same mask m (1 background, 0
        # near the puncture): ad = m * centred + (1 - m) * upwind.  As bssn.
        if upwind_region not in ("all", "mask"):
            raise ValueError("upwind_region must be 'all' or 'mask'")
        if (upwind_region == "all" and self._advec_fn is not None
                and not getattr(g.D1, "HAVE_ADVECTIVE_DERIV", False)):
            # Project rule: a compact run uses compact derivatives for the
            # advection terms too.  Upwinding is allowed only where the
            # hybrid uses its explicit operator (upwind_region = "mask").
            raise ValueError("upwind_advection everywhere is not allowed with a "
                             "compact D1; use upwind_region = 'mask' with a BHMask hybrid")
        self._upwind_mask = None
        if upwind_region == "mask":
            if self._advec_fn is None:
                raise ValueError("upwind_region = 'mask' requires upwind_advection")
            m = getattr(g.D1, "mask", None)
            if m is None:
                raise ValueError("upwind_region = 'mask' requires a BHMask hybrid D1")
            self._upwind_mask = np.asarray(m, dtype=float).copy()
        # upwind_background ("E4"/"E6"): with upwind_region = "mask", use this
        # lopsided stencil instead of the centred D1 outside the core.  For
        # explicit hybrids only (e.g. ME4 background, ME6 core); solver.py
        # checks that the background D1 is explicit.
        self._advec_bg = None
        if upwind_background not in (None, "", "none"):
            if self._upwind_mask is None:
                raise ValueError("upwind_background requires upwind_region = 'mask'")
            self._advec_bg = {"E4": ExplicitFirst44_1D.advec_grad,
                              "E6": ExplicitFirst642_1D.advec_grad}[upwind_background]
        # Shift-weighted KO (opt-in): sigma(r) = sigma0 + ko_shift * c_p * |beta|.
        # c_p = 8/3 (KO6), 32/15 (KO8) is exactly the dissipative part of the
        # E4 / E6 lopsided advection stencils (beta D_lop = beta D_centred +
        # KO with sigma = c_p |beta|), so ko_shift = 1 gives a centred
        # (compact or explicit) advection the same dissipation as upwinding.
        # With masked upwinding it is weighted by the mask (0 in the upwinded
        # core), so the core is not damped twice.
        self.ko_shift = float(ko_shift)
        if self.ko_shift < 0.0:
            raise ValueError("ko_shift must be >= 0")
        if self.ko_shift > 0.0 and self._advec_fn is not None and (
                self._upwind_mask is None or self._advec_bg is not None):
            raise ValueError("ko_shift is for centred advection; this run upwinds everywhere")
        self._ko_absbeta = None

        self.u_names = [conformal_var, "ha", "hb", "Aa", "K", "Lam", "alpha", "beta", "B"]
        self.c_names = ["ham", "mom", "gamcom"]
        self.Nc = 3
        self.C = [np.zeros(g.shp[0]) for _ in range(3)]
        # Sommerfeld data per evolved field: falloff power, asymptote, speed
        self.u_falloff = [1, 1, 1, 2, 2, 2, 1, 1, 1]
        self.u_inf = [1.0 if conformal_var == "chi" else 0.0, 0, 0, 0, 0, 0, 1.0, 0, 0]
        self.u_wavespeed = np.ones(9)
        self.u_wavespeed[self.U_ALPHA] = self.lapse_gauge.speed_inf()
        self.u_parity = np.array([1, 1, 1, 1, 1, -1, 1, -1, -1], dtype=float)
        self._tail_geometry = tail_bc.geometry(r, g.nghost, True)
        self.r_horizon = 0.5 * M
        self.M_horizon = M
        self._det_dev = 0.0

    # ------------------------------------------------------------------
    def chi_of(self, u0):
        return self._c0 + self._cs * u0

    def get_ah(self):
        return self.r_horizon, self.M_horizon

    def set_ah(self, rbh, mbh):
        self.r_horizon = rbh
        self.M_horizon = mbh

    def initialize(self, g, params):
        if params.get("initial_data", "Puncture") != "Puncture":
            raise ValueError("RFBSSN supports initial_data = 'Puncture' only")
        r = g.xi[0]
        M = self.M
        psi = 1.0 + M / (2.0 * np.abs(r))
        chi = psi ** -4
        if self.conformal_var == "chi":
            self.u[self.U_CHI][:] = chi
        else:
            # 1 - psi^-4 without cancellation for large r
            m = M / (2.0 * np.abs(r))
            self.u[self.U_CHI][:] = (4 * m + 6 * m**2 + 4 * m**3 + m**4) * chi
        if params.get("collapsed_lapse", True):
            self.u[self.U_ALPHA][:] = psi ** -2
        else:
            self.u[self.U_ALPHA][:] = 1.0
        for k in (self.U_HA, self.U_HB, self.U_AA, self.U_K, self.U_LAM, self.U_BETA, self.U_B):
            self.u[k][:] = 0.0

    # ------------------------------------------------------------------
    def _derivs(self, u, g):
        # Fields with asymptote 1 (chi, alpha) are differentiated as u - 1:
        # identical analytically, but the compact operators do not annihilate
        # constants exactly (D2(1) ~ 1e-8 at the boundary closure).
        D1, D2 = g.D1, g.D2
        cs = self._cs
        uc = u[self.U_CHI] - 1.0 if self.conformal_var == "chi" else u[self.U_CHI]
        ual = u[self.U_ALPHA] - 1.0
        d = {}
        d["d_chi"] = cs * D1.grad(uc)
        d["d2_chi"] = cs * D2.grad(uc)
        d["d_a"] = D1.grad(u[self.U_HA])
        d["d2_a"] = D2.grad(u[self.U_HA])
        d["d_b"] = D1.grad(u[self.U_HB])
        d["d2_b"] = D2.grad(u[self.U_HB])
        d["d_K"] = D1.grad(u[self.U_K])
        d["d_Lam"] = D1.grad(u[self.U_LAM])
        d["d_alpha"] = D1.grad(ual)
        d["d2_alpha"] = D2.grad(ual)
        d["d_beta"] = D1.grad(u[self.U_BETA])
        d["d2_beta"] = D2.grad(u[self.U_BETA])
        return d

    _KO_SHIFT_C = {"KreissOligerFilterO6_1D": 8.0 / 3.0,
                   "KreissOligerFilterO8_1D": 32.0 / 15.0}

    def filter_rhs(self, i, ui, fx):
        """RK4 hook for RHS filters.  With ko_shift > 0 the KO term is scaled
        pointwise to sigma0 + ko_shift * c_p * |beta| (|beta| from the rhs()
        call of the same stage)."""
        du = fx.filter(ui)
        if self.ko_shift > 0.0:
            c = self._KO_SHIFT_C.get(type(fx).__name__)
            if c is None:
                raise ValueError(f"ko_shift needs a KO6/KO8 RHS filter, got {type(fx).__name__}")
            sigma0 = fx.get_sigma()
            if sigma0 <= 0.0:
                raise ValueError("ko_shift needs KO sigma > 0")
            du *= 1.0 + (c / sigma0) * self._ko_absbeta
        return du

    def rhs(self, dtu, u, g):
        r = g.xi[0]
        dr = g.dx[0]
        beta = u[self.U_BETA]
        chi = self.chi_of(u[self.U_CHI])
        d = self._derivs(u, g)
        if self.ko_shift > 0.0:
            if self._advec_fn is None and getattr(g.D1, "HAVE_ADVECTIVE_DERIV", False):
                raise ValueError("ko_shift is for centred advection; this D1 upwinds everywhere")
            # |beta| of this RK stage, used by filter_rhs() right after rhs()
            w = np.abs(beta)
            if self._upwind_mask is not None:
                w = w * self._upwind_mask
            self._ko_absbeta = self.ko_shift * w
        d_Aa = g.D1.grad(u[self.U_AA])
        d_B = g.D1.grad(u[self.U_B])

        advec_fn = self._advec_fn
        if advec_fn is None and getattr(g.D1, "HAVE_ADVECTIVE_DERIV", False):
            advec_fn = g.D1.advec_grad
        if advec_fn is not None:
            ad = []
            for k in range(9):
                out = np.empty_like(u[k])
                advec_fn(out, u[k], beta, dr)
                ad.append(out)
            ad[self.U_CHI] *= self._cs
            m = self._upwind_mask
            if m is not None:
                if self._advec_bg is not None:
                    cen = []
                    for k in range(9):
                        out = np.empty_like(u[k])
                        self._advec_bg(out, u[k], beta, dr)
                        cen.append(out)
                    cen[self.U_CHI] *= self._cs
                else:
                    cen = [d["d_chi"], d["d_a"], d["d_b"], d_Aa, d["d_K"], d["d_Lam"],
                           d["d_alpha"], d["d_beta"], d_B]
                w = 1.0 - m
                ad = [m * c + w * a for c, a in zip(cen, ad)]
        else:
            ad = [d["d_chi"], d["d_a"], d["d_b"], d_Aa, d["d_K"], d["d_Lam"],
                  d["d_alpha"], d["d_beta"], d_B]

        alpha = u[self.U_ALPHA]
        out = kern.rhs_kernel(
            r, chi, u[self.U_HA], u[self.U_HB], u[self.U_AA], u[self.U_K], u[self.U_LAM],
            alpha, beta, u[self.U_B],
            d["d_chi"], d["d2_chi"], d["d_a"], d["d2_a"], d["d_b"], d["d2_b"],
            d["d_K"], d["d_Lam"], d["d_alpha"], d["d2_alpha"], d["d_beta"], d["d2_beta"],
            ad[self.U_CHI], ad[self.U_HA], ad[self.U_HB], ad[self.U_AA], ad[self.U_K],
            ad[self.U_LAM], ad[self.U_ALPHA], ad[self.U_BETA], ad[self.U_B],
            self.lapse_gauge.alpha2_f(alpha),
            self.shift_damping(r, chi, 1.0 + u[self.U_HA], d["d_chi"], self.M),
            self.lambda_lapse, self.lambda_shift, self.gamma_driver,
        )
        for k in range(9):
            dtu[k][:] = out[k]
        dtu[self.U_CHI] *= self._cs  # d_t dchi = -d_t chi
        if self.lapse_gauge.eta_lapse != 0.0:
            dtu[self.U_ALPHA] += self.lapse_gauge.eta_lapse * kern.laplacian_alpha(
                r, chi, u[self.U_HA], u[self.U_HB], d["d_chi"], d["d_a"], d["d_b"],
                d["d_alpha"], d["d2_alpha"])

        # Sommerfeld outer boundary on both ends (centred derivatives of the
        # evolved field itself, so parity is kept).
        dxu = [self._cs * d["d_chi"], d["d_a"], d["d_b"], d_Aa, d["d_K"], d["d_Lam"],
               d["d_alpha"], d["d_beta"], d_B]
        ng = g.nghost
        for k in range(9):
            if self.sommerfeld_tail:
                tail_bc.apply(dtu[k], u[k], dxu[k], r, self.u_falloff[k], self.u_inf[k],
                              self.u_wavespeed[k], *self._tail_geometry)
            else:
                v, n, ui = self.u_wavespeed[k], self.u_falloff[k], self.u_inf[k]
                for sl in (slice(-ng, None), slice(0, ng)):
                    R = np.abs(r[sl])
                    dtu[k][sl] = -v * (np.sign(r[sl]) * dxu[k][sl] + n * (u[k][sl] - ui) / R)

    # ------------------------------------------------------------------
    def apply_bcs(self, u, g):
        """Project onto det(gbar)/det(ghat) = (1+ha)(1+hb)^2 = 1 after each stage."""
        ha, hb = u[self.U_HA], u[self.U_HB]
        ng = g.nghost
        lndet = np.log1p(ha) + 2.0 * np.log1p(hb)
        if not np.all(np.isfinite(lndet)):
            raise FloatingPointError("enforce_det: non-positive or non-finite det(gbar)")
        self._det_dev = max(self._det_dev, float(np.max(np.abs(np.expm1(lndet[ng:-ng])))))
        if self.enforce_det:
            fm1 = np.expm1(-lndet / 3.0)  # f - 1, f = det^(-1/3)
            ha += fm1 * (1.0 + ha)
            hb += fm1 * (1.0 + hb)

    def pop_det_dev(self):
        v = self._det_dev
        self._det_dev = 0.0
        return v

    # ------------------------------------------------------------------
    def cal_constraints(self, u, g, r_excise=0.5):
        r = g.xi[0]
        chi = self.chi_of(u[self.U_CHI])
        d = self._derivs(u, g)
        ham, mom, gam = kern.constraints_kernel(
            r, chi, u[self.U_HA], u[self.U_HB], u[self.U_AA], u[self.U_K], u[self.U_LAM],
            d["d_chi"], d["d2_chi"], d["d_a"], d["d2_a"], d["d_b"], d["d2_b"],
            g.D1.grad(u[self.U_AA]), d["d_K"])
        ng = g.nghost
        for c, v in zip(self.C, (ham, mom, gam)):
            c[:] = v
            c[np.abs(r) < r_excise] = 0.0
            c[:ng] = 0.0
            c[-ng:] = 0.0

    def ham_terms(self, u, g):
        """Individual terms of the Hamiltonian constraint (diagnostics)."""
        r = g.xi[0]
        chi = self.chi_of(u[self.U_CHI])
        d = self._derivs(u, g)
        a = 1 + u[self.U_HA]
        b = 1 + u[self.U_HB]
        amb = u[self.U_HA] - u[self.U_HB]
        Aa, K = u[self.U_AA], u[self.U_K]
        dc, d2c, da, d2a, db, d2b = (d[k] for k in ("d_chi", "d2_chi", "d_a", "d2_a", "d_b", "d2_b"))
        return {
            "chi*(-2 b''/(ab))": chi * (-2 * d2b / (a * b)),
            "chi*(b'^2/(2ab^2))": chi * db * db / (2 * a * b * b),
            "chi*(a'b'/(a^2 b))": chi * da * db / (a * a * b),
            "chi*(-6 b'/(rab))": chi * (-6 * db / (r * a * b)),
            "chi*(2a'/(ra^2))": chi * 2 * da / (r * a * a),
            "chi*(2(a-b)/(abr^2))": chi * 2 * amb / (a * b * r * r),
            "2 chi''/a": 2 * d2c / a,
            "-chi' a'/a^2": -dc * da / (a * a),
            "2 chi' b'/(ab)": 2 * dc * db / (a * b),
            "4 chi'/(ra)": 4 * dc / (r * a),
            "-5/2 chi'^2/(a chi)": -2.5 * dc * dc / (a * chi),
            "-3/2 Aa^2 + 2/3 K^2": -1.5 * Aa * Aa + 2 * K * K / 3,
        }

    # ------------------------------------------------------------------
    def find_horizon(self, g, r0):
        if r0 is None or not np.isfinite(r0) or r0 <= 0.0:
            r0 = 1.0
        r = g.xi[0]
        u = self.u
        chi = self.chi_of(u[self.U_CHI])
        uc = u[self.U_CHI] - 1.0 if self.conformal_var == "chi" else u[self.U_CHI]
        d_chi = self._cs * g.D1.grad(uc)
        d_b = g.D1.grad(u[self.U_HB])
        rTheta = kern.expansion_r(r, np.abs(r), chi, u[self.U_HA], u[self.U_HB],
                                  u[self.U_AA], u[self.U_K], d_chi, d_b)
        rh = find_ah_zero(rTheta, r, 0.25 * r0, 4.0 * r0)
        if rh is not None:
            b_h = 1.0 + linear_interpolation(u[self.U_HB], r, rh)
            chi_h = linear_interpolation(chi, r, rh)
            mass_h = 0.5 * abs(rh) * np.sqrt(b_h / chi_h)  # sqrt(area / 16 pi)
        else:
            mass_h = None
        return rh, mass_h, rTheta
