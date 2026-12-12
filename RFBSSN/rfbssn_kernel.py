"""
Pointwise right-hand sides and constraints of the reference-metric BSSN
equations in spherical symmetry (see EQUATIONS.md).

Every function here uses only + - * / and integer powers, so the same code
runs on numpy arrays (the solver) and on sympy expressions (the symbolic
checks in derivation/derive.py).  Do not add numpy calls.

Variables (all O(1), the flat values in brackets):
    chi   = e^{-4 phi}                                   [1]
    ha    = gbar_rr - 1                                  [0]
    hb    = gbar_thth / r^2 - 1                          [0]
    (a = 1 + ha, b = 1 + hb are used for readability below)
    Aa    = Abar^r_r   (Abar^th_th = Abar^ph_ph = -Aa/2)  [0]
    K     = trace of the extrinsic curvature             [0]
    Lam   = Lambdabar^r, evolved; constraint Lam = Delta^r(a, b)  [0]
    alpha, beta = beta^r, B = B^r                        [1, 0, 0]

r is the signed coordinate x of the two-sided grid; with the parities
listed in EQUATIONS.md every term below has the parity of its field.

Derivatives are passed in: d_* centred first derivatives, d2_* second
derivatives, ad_* the derivatives used for beta-advection (upwinded or
centred, as the solver decides).
"""


def connection_Delta(r, ha, hb, d_a, d_b):
    """Delta^r = gbar^{jk} (Gammabar^r_jk - Gammahat^r_jk) from the metric."""
    a = 1 + ha
    b = 1 + hb
    return d_a / (2 * a * a) - d_b / (a * b) + 2 * (ha - hb) / (a * b * r)


def rhs_kernel(
    r, chi, ha, hb, Aa, K, Lam, alpha, beta, B,
    d_chi, d2_chi, d_a, d2_a, d_b, d2_b, d_K, d_Lam,
    d_alpha, d2_alpha, d_beta, d2_beta,
    ad_chi, ad_a, ad_b, ad_Aa, ad_K, ad_Lam, ad_alpha, ad_beta, ad_B,
    alpha2_f, eta, lam_lapse=1, lam_shift=1, driver="covariant",
):
    """Return (chi, a, b, Aa, K, Lam, alpha, beta, B) right-hand sides.

    alpha2_f = alpha^2 f(alpha) (Bona-Masso; 2 alpha for 1+log), eta the
    Gamma-driver damping.  driver = "covariant" uses
        d_t B = d_t Lam - lam beta d_r Lam + lam beta d_r B - eta B;
    driver = "brown" uses the same form for Brown's
    Gt = Lam - 2/(b r) (the bssn/ code's Gamma-driver, transcribed).

    The metric enters as the deviations ha = a - 1, hb = b - 1, so the
    difference a - b = ha - hb is formed without cancellation, and the
    caller differentiates ha, hb (d_a = ha', etc.).
    """
    a = 1 + ha
    b = 1 + hb
    amb = ha - hb
    ia = 1 / a
    ib = 1 / b
    ichi = 1 / chi
    ir = 1 / r

    # d_r ln sqrt(det gbar / det ghat): zero when a b^2 = 1
    L = d_a * ia / 2 + d_b * ib
    dL = d2_a * ia / 2 - d_a * d_a * ia * ia / 2 + d2_b * ib - d_b * d_b * ib * ib
    # Delta^r from the metric
    Dm = d_a * ia * ia / 2 - d_b * ia * ib + 2 * amb * ia * ib * ir
    # regular combinations for odd beta, Lam:  f' - f/r = O(r^2)
    dbr = d_beta - beta * ir
    dLr = d_Lam - Lam * ir
    # Dbar_k beta^k = d_r beta + 2 beta / r + beta L
    divb = d_beta + 2 * beta * ir + beta * L
    d_divb = d2_beta + 2 * dbr * ir + d_beta * L + beta * dL

    # --- conformal metric ---
    a_rhs = beta * ad_a + (4 * a / 3) * dbr - (2 * a / 3) * beta * L - 2 * alpha * a * Aa
    b_rhs = beta * ad_b - (2 * b / 3) * dbr - (2 * b / 3) * beta * L + alpha * b * Aa

    # --- conformal factor ---
    chi_rhs = beta * ad_chi + (2 * chi / 3) * (alpha * K - divb)

    # --- K ---
    # D^2 alpha (physical Laplacian)
    lap_alpha = (chi * ia) * (
        d2_alpha - d_alpha * d_a * ia / 2 + d_alpha * d_b * ib + 2 * d_alpha * ir
    ) - d_chi * d_alpha * ia / 2
    K_rhs = beta * ad_K - lap_alpha + alpha * (1.5 * Aa * Aa + K * K / 3)

    # --- Aa = Abar^r_r ---
    # trace-free Hessian (rr minus thth, mixed, times a) of a scalar f:
    #   P(f) = f'' - f'/r - f' (a'/2a + b'/2b)
    hb = d_a * ia / 2 + d_b * ib / 2
    P_chi = d2_chi - d_chi * ir - d_chi * hb
    P_alpha = d2_alpha - d_alpha * ir - d_alpha * hb
    # Rbar^r_r - Rbar^th_th = (Lam' - Lam/r) + Rrest
    Rrest = (
        d2_b * ia * ib / 2
        - d_b * d_b * ia * ib * ib / 2
        - d2_a * ia * ia / 2
        - 3 * d_a * d_b * ia * ia * ib / 4
        + d_a * d_a * ia * ia * ia
        + ir * (2 * d_b * ib * ib - d_b * ia * ib - d_a * ia * ia)
        + 3 * amb * ia * ib * ir * ir
    )
    S = (
        alpha * ia * P_chi / 2
        - alpha * d_chi * d_chi * ia * ichi / 4
        - d_alpha * d_chi * ia
        - chi * ia * P_alpha
        + alpha * chi * (dLr + Rrest)
    )
    Aa_rhs = beta * ad_Aa + alpha * K * Aa + (2 * S) / 3

    # --- Lam = Lambdabar^r ---
    Lam_rhs = (
        beta * ad_Lam
        - Dm * d_beta
        + d2_beta * ia
        + 2 * ib * dbr * ir
        + (2 * Dm / 3) * divb
        + d_divb * ia / 3
        - 2 * Aa * ia * (d_alpha + 1.5 * alpha * d_chi * ichi)
        + alpha * Aa * (d_a * ia * ia + d_b * ia * ib - 2 * amb * ia * ib * ir)
        - (4 * alpha / 3) * d_K * ia
    )

    # --- gauge ---
    alpha_rhs = lam_lapse * beta * ad_alpha - alpha2_f * K
    beta_rhs = (3 * B) / 4 + lam_shift * beta * ad_beta
    B_rhs = Lam_rhs - lam_shift * beta * d_Lam + lam_shift * beta * ad_B - eta * B
    if driver == "brown":
        # Gt = Lam - 2/(b r):  d_t Gt - lam beta Gt' differs from
        # d_t Lam - lam beta Lam' by 2 (d_t b - lam beta b')/(b^2 r) - 2 lam beta/(b r^2)
        # (b' here is the centred derivative, as Gt' is in bssn/).
        B_rhs = B_rhs + 2 * (b_rhs - lam_shift * beta * d_b) * ib * ib * ir \
            - 2 * lam_shift * beta * ib * ir * ir
    elif driver != "covariant":
        raise ValueError(f"unknown Gamma-driver variant {driver!r}")

    return chi_rhs, a_rhs, b_rhs, Aa_rhs, K_rhs, Lam_rhs, alpha_rhs, beta_rhs, B_rhs


def laplacian_alpha(r, chi, ha, hb, d_chi, d_a, d_b, d_alpha, d2_alpha):
    """Physical Laplacian D^2 alpha (needed for optional lapse damping)."""
    ia = 1 / (1 + ha)
    return (chi * ia) * (
        d2_alpha - d_alpha * d_a * ia / 2 + d_alpha * d_b / (1 + hb) + 2 * d_alpha / r
    ) - d_chi * d_alpha * ia / 2


def constraints_kernel(r, chi, ha, hb, Aa, K, Lam,
                       d_chi, d2_chi, d_a, d2_a, d_b, d2_b, d_Aa, d_K):
    """Hamiltonian, momentum (covariant r component) and connection constraints.

    These are the same continuum quantities as bssn/'s ham, mom, gamcom:
      ham    = R + 2/3 K^2 - Abar_ij Abar^ij
      mom    = Dbar_j Abar^j_r - 2/3 K' - 3/2 Abar^j_r chi'/chi
      gamcon = Lam - Delta^r(a, b)
    (bssn's Gt - Gammabar^r equals Lam - Delta^r, since both differ from
    their counterparts by the same flat connection -2/(b r).)

    The flat-space pieces cancel analytically: no 2/r^2 term appears
    except multiplied by a - b = ha - hb.
    """
    a = 1 + ha
    b = 1 + hb
    ia = 1 / a
    ib = 1 / b
    ir = 1 / r
    # Ricci scalar of the conformal metric (exact; no Lam substitution)
    Rbar = (
        -2 * d2_b * ia * ib
        + d_b * d_b * ia * ib * ib / 2
        + d_a * d_b * ia * ia * ib
        - 6 * d_b * ia * ib * ir
        + 2 * d_a * ia * ia * ir
        + 2 * (ha - hb) * ia * ib * ir * ir
    )
    lap_chi = ia * (d2_chi - d_a * d_chi * ia / 2 + d_chi * d_b * ib + 2 * d_chi * ir)
    ham = chi * Rbar + 2 * lap_chi - 2.5 * d_chi * d_chi * ia / chi \
        - 1.5 * Aa * Aa + (2 * K * K) / 3
    mom = d_Aa - (2 * d_K) / 3 - 1.5 * Aa * d_chi / chi + 1.5 * Aa * d_b * ib + 3 * Aa * ir
    gamcon = Lam - connection_Delta(r, ha, hb, d_a, d_b)
    return ham, mom, gamcon


def expansion_r(r, absr, chi, ha, hb, Aa, K, d_chi, d_b):
    """|r| times the outgoing null expansion of the r = const sphere:
    |r| [ (b'/b + 2/r - chi'/chi) sqrt(chi/a) - 2 K^th_th ],
    K^th_th = Abar^th_th + K/3 = -Aa/2 + K/3.
    sqrt is applied by the caller via (chi/a)**0.5, valid for numpy and sympy."""
    a = 1 + ha
    b = 1 + hb
    return absr * ((d_b / b + 2 / r - d_chi / chi) * (chi / a) ** 0.5 + Aa - (2 * K) / 3)
