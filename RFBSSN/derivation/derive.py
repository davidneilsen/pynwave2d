#!/usr/bin/env python3
"""
Symbolic checks of the spherically symmetric reference-metric BSSN kernel
(RFBSSN/rfbssn_kernel.py).

Check 1 (covariant): build the full 3D reference-metric BSSN right-hand
sides in spherical coordinates (r, theta, phi) from the general tensor
formulas (Brown 2009, PRD 79, 104029; Montero & Cordero-Carrion 2012,
PRD 85, 124037; Baumgarte et al. 2013, PRD 87, 044026), with every
component computed by index sums -- no 1D hand reduction -- and compare
with the kernel.  Also check that the trace of Abar^i_j stays zero
(d_t Abar^th_th = -1/2 d_t Abar^r_r) and that the off-diagonal and theta
pieces vanish.

Check 2 (Brown): transcribe Brown's 1D equations as coded in
bssn/bssneqs.py (rhs_chi, rhs_g_rr, rhs_g_tt, rhs_A_rr, rhs_K,
rhs_Gamma_r, get_constraints), substitute g_rr = a, g_tt = b r^2,
A_rr = a Aa, Gt = Lam - 2/(b r), and compare with the kernel after the
change of variables.

Run:  python derivation/derive.py      (takes ~1 minute)
"""
import os
import sys

import sympy as sp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import rfbssn_kernel as kern  # noqa: E402

r, th, ph = sp.symbols("r theta phi", positive=True)
X = [r, th, ph]
N = 3
fn = {n: sp.Function(n)(r) for n in
      ["chi", "a", "b", "Aa", "K", "Lam", "alpha", "beta", "B"]}
chi, a, b, Aa, K, Lam, alpha, beta, B = (fn[n] for n in
      ["chi", "a", "b", "Aa", "K", "Lam", "alpha", "beta", "B"])
eta, k_lapse = sp.symbols("eta k_lapse", positive=True)
D = lambda f, n=1: sp.diff(f, r, n)  # noqa: E731


def christoffel(g):
    gi = g.inv()
    return [[[sp.simplify(sum(gi[k, l] * (sp.diff(g[l, i], X[j]) + sp.diff(g[l, j], X[i])
                                          - sp.diff(g[i, j], X[l])) for l in range(N)) / 2)
              for j in range(N)] for i in range(N)] for k in range(N)]


def ricci(G):
    R = sp.zeros(N)
    for i in range(N):
        for j in range(N):
            R[i, j] = sp.simplify(
                sum(sp.diff(G[k][i][j], X[k]) for k in range(N))
                - sum(sp.diff(G[k][i][k], X[j]) for k in range(N))
                + sum(G[k][k][l] * G[l][i][j] for k in range(N) for l in range(N))
                - sum(G[k][j][l] * G[l][i][k] for k in range(N) for l in range(N)))
    return R


s = sp.sin(th)
gb = sp.diag(a, b * r**2, b * r**2 * s**2)      # conformal metric
gh = sp.diag(1, r**2, r**2 * s**2)              # flat reference metric
gbi = gb.inv()
Gb = christoffel(gb)
Gh = christoffel(gh)
Dl = [[[Gb[k][i][j] - Gh[k][i][j] for j in range(N)] for i in range(N)] for k in range(N)]
Dvec = [sp.simplify(sum(gbi[i, j] * Dl[k][i][j] for i in range(N) for j in range(N))) for k in range(N)]
Dlow = [[[sp.simplify(sum(gb[i, l] * Dl[l][j][k] for l in range(N))) for k in range(N)]
         for j in range(N)] for i in range(N)]          # Delta_ijk = gbar_il Delta^l_jk

# evolved vectors and trace-free curvature
Lvec = [Lam, 0, 0]
bvec = [beta, 0, 0]
Amix = sp.diag(Aa, -Aa / 2, -Aa / 2)             # Abar^i_j
Alow = gb * Amix                                 # Abar_ij (diagonal, so order is fine)
Aup = Amix * gbi                                 # Abar^ij


def hatD_vec(v):
    """T^i_j = Dhat_j v^i, stored T[i][j]."""
    return [[sp.diff(v[i], X[j]) + sum(Gh[i][j][k] * v[k] for k in range(N))
             for j in range(N)] for i in range(N)]


def ricci_bssn(Lv):
    """Rbar_ij in the reference-metric form with the evolved Lambda (Brown 2009;
    Baumgarte et al. 2013)."""
    # T_kij = Dhat_k gbar_ij
    T = [[[sp.diff(gb[i, j], X[k]) - sum(Gh[l][k][i] * gb[l, j] + Gh[l][k][j] * gb[i, l]
                                          for l in range(N))
           for j in range(N)] for i in range(N)] for k in range(N)]
    # DD_lkij = Dhat_l T_kij
    def DD(l, k, i, j):
        return (sp.diff(T[k][i][j], X[l])
                - sum(Gh[m][l][k] * T[m][i][j] + Gh[m][l][i] * T[k][m][j]
                      + Gh[m][l][j] * T[k][i][m] for m in range(N)))
    DL = hatD_vec(Lv)
    R = sp.zeros(N)
    for i in range(N):
        for j in range(N):
            t = -sp.Rational(1, 2) * sum(gbi[k, l] * DD(k, l, i, j) for k in range(N) for l in range(N))
            t += sp.Rational(1, 2) * sum(gb[k, i] * DL[k][j] + gb[k, j] * DL[k][i] for k in range(N))
            t += sp.Rational(1, 2) * sum(Dvec[k] * (Dlow[i][j][k] + Dlow[j][i][k]) for k in range(N))
            t += sum(gbi[k, l] * (Dl[m][k][i] * Dlow[j][m][l] + Dl[m][k][j] * Dlow[i][m][l]
                                  + Dl[m][i][k] * Dlow[m][j][l])
                     for k in range(N) for l in range(N) for m in range(N))
            R[i, j] = sp.simplify(t)
    return R


def check(name, expr):
    e = sp.simplify(sp.expand(expr))
    ok = e == 0
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + ("" if ok else f": residual = {e}"))
    return ok


all_ok = True
print("Check 0: reference-metric Ricci with Lambda = Delta equals the exact Ricci")
Rexact = ricci(Gb)
Rref = ricci_bssn([Dvec[0], 0, 0])
for i in range(N):
    for j in range(i, N):
        all_ok &= check(f"Rbar_{i}{j}", Rref[i, j] - Rexact[i, j])

# ---------------------------------------------------------------- Check 1
print("Check 1: general covariant BSSN (3D tensor form) vs kernel")
Rb = ricci_bssn(Lvec)
# physical metric and its Ricci; R^chi_ij = R_ij(gamma) - R_ij(gammabar)
gphys = gb / chi
Gp = christoffel(gphys)
Rchi = ricci(Gp) - Rexact
Rphys = Rb + Rchi
DDalpha = sp.Matrix(N, N, lambda i, j: sp.diff(alpha, X[i], X[j])
                    - sum(Gp[k][i][j] * sp.diff(alpha, X[k]) for k in range(N)))
lap_alpha = sp.simplify(sum(chi * gbi[i, j] * DDalpha[i, j] for i in range(N) for j in range(N)))
detratio = sp.simplify(gb.det() / gh.det())          # = a b^2
divb = sp.simplify(sp.diff(beta, r) + sum(Gh[k][k][0] for k in range(N)) * beta
                   + beta * sp.diff(sp.log(detratio), r) / 2)   # Dbar_k beta^k


def lie_low(T):
    return sp.Matrix(N, N, lambda i, j: sum(bvec[k] * sp.diff(T[i, j], X[k])
                                            + T[i, k] * sp.diff(bvec[k], X[j])
                                            + T[k, j] * sp.diff(bvec[k], X[i]) for k in range(N)))


dt_gb = lie_low(gb) - sp.Rational(2, 3) * gb * divb - 2 * alpha * Alow
X_ij = -DDalpha + alpha * Rphys
trX = sum(gphys.inv()[i, j] * X_ij[i, j] for i in range(N) for j in range(N))
XTF = X_ij - gphys * trX / 3
AA = sp.Matrix(N, N, lambda i, j: sum(Alow[i, k] * Amix[k, j] for k in range(N)))
# chi [ -D_i D_j alpha + alpha R_ij ]^TF  with TF w.r.t. the physical metric
dt_Alow = (lie_low(Alow) - sp.Rational(2, 3) * Alow * divb - 2 * alpha * AA
           + alpha * Alow * K + chi * XTF)
dt_chi = beta * D(chi) + sp.Rational(2, 3) * chi * (alpha * K - divb)
AijAij = sum(Alow[i, j] * Aup[i, j] for i in range(N) for j in range(N))
dt_K = beta * D(K) - lap_alpha + alpha * (AijAij + K**2 / 3)
# Lambda equation (Brown 2009; Baumgarte et al. 2013)
DhB = hatD_vec(bvec)
gDDb = [sum(gbi[j, k] * (sp.diff(DhB[i][j], X[k])
                         + sum(Gh[i][k][l] * DhB[l][j] - Gh[l][k][j] * DhB[i][l] for l in range(N)))
            for j in range(N) for k in range(N)) for i in range(N)]
phi_ = -sp.log(chi) / 4
dt_L = []
for i in range(N):
    t = sum(bvec[k] * sp.diff(Lvec[i], X[k]) for k in range(N))
    t -= sum(Dvec[k] * sp.diff(bvec[i], X[k]) for k in range(N))   # Delta (metric) in -Delta^k d_k beta^i
    t += gDDb[i]
    t += sp.Rational(2, 3) * Dvec[i] * divb
    t += sp.Rational(1, 3) * sum(gbi[i, j] * sp.diff(divb, X[j]) for j in range(N))
    t -= 2 * sum(Aup[i, j] * (sp.diff(alpha, X[j]) - 6 * alpha * sp.diff(phi_, X[j])) for j in range(N))
    t += 2 * alpha * sum(Aup[j, k] * Dl[i][j][k] for j in range(N) for k in range(N))
    t -= sp.Rational(4, 3) * alpha * sum(gbi[i, j] * sp.diff(K, X[j]) for j in range(N))
    dt_L.append(sp.simplify(t))

# mixed Abar^i_j rates
dt_gbi = -gbi * dt_gb * gbi
dt_Amix = dt_gbi * Alow + gbi * dt_Alow

# kernel, with exact derivatives and centred = advective derivatives
args = dict(
    r=r, chi=chi, ha=a - 1, hb=b - 1, Aa=Aa, K=K, Lam=Lam, alpha=alpha, beta=beta, B=B,
    d_chi=D(chi), d2_chi=D(chi, 2), d_a=D(a), d2_a=D(a, 2), d_b=D(b), d2_b=D(b, 2),
    d_K=D(K), d_Lam=D(Lam), d_alpha=D(alpha), d2_alpha=D(alpha, 2),
    d_beta=D(beta), d2_beta=D(beta, 2),
    ad_chi=D(chi), ad_a=D(a), ad_b=D(b), ad_Aa=D(Aa), ad_K=D(K), ad_Lam=D(Lam),
    ad_alpha=D(alpha), ad_beta=D(beta), ad_B=D(B),
    alpha2_f=k_lapse * alpha, eta=eta,
)
kr = kern.rhs_kernel(**args)
kchi, ka, kb, kAa, kK, kLam, kal, kbe, kB = kr

all_ok &= check("Delta^r", Dvec[0] - kern.connection_Delta(r, a - 1, b - 1, D(a), D(b)))
all_ok &= check("d_t chi", dt_chi - kchi)
all_ok &= check("d_t a", dt_gb[0, 0] - ka)
all_ok &= check("d_t b", dt_gb[1, 1] / r**2 - kb)
all_ok &= check("d_t gbar_phph consistent", dt_gb[2, 2] - s**2 * dt_gb[1, 1])
all_ok &= check("d_t gbar off-diagonal", sum(abs(dt_gb[i, j]) for i in range(N) for j in range(N) if i != j))
all_ok &= check("d_t K", dt_K - kK)
all_ok &= check("d_t Abar^r_r", dt_Amix[0, 0] - kAa)
all_ok &= check("trace: d_t Abar^th_th = -1/2 d_t Abar^r_r", dt_Amix[1, 1] + dt_Amix[0, 0] / 2)
all_ok &= check("trace: d_t Abar^ph_ph = d_t Abar^th_th", dt_Amix[2, 2] - dt_Amix[1, 1])
all_ok &= check("d_t Lambda^r", dt_L[0] - kLam)
all_ok &= check("d_t Lambda^th, ^ph = 0", abs(dt_L[1]) + abs(dt_L[2]))
all_ok &= check("d_t ln(a b^2) = 0 (Lagrangian)", (ka / a + 2 * kb / b))

# constraints
Rscal_phys = sp.simplify(sum(gphys.inv()[i, j] * ricci(Gp)[i, j] for i in range(N) for j in range(N)))
ham_cov = Rscal_phys + sp.Rational(2, 3) * K**2 - AijAij
# M_i = Dbar_j Abar^j_i - 2/3 d_i K - 3/2 Abar^j_i d_j chi / chi
divA_r = (sum(sp.diff(Amix[j, 0], X[j]) for j in range(N))
          + sum(Gb[j][j][k] * Amix[k, 0] for j in range(N) for k in range(N))
          - sum(Gb[k][j][0] * Amix[j, k] for j in range(N) for k in range(N)))
mom_cov = divA_r - sp.Rational(2, 3) * D(K) - sp.Rational(3, 2) * Aa * D(chi) / chi
kham, kmom, kgam = kern.constraints_kernel(r, chi, a - 1, b - 1, Aa, K, Lam, D(chi), D(chi, 2), D(a), D(a, 2),
                                           D(b), D(b, 2), D(Aa), D(K))
all_ok &= check("Hamiltonian constraint", ham_cov - kham)
all_ok &= check("momentum constraint", mom_cov - kmom)

# ---------------------------------------------------------------- Check 2
print("Check 2: Brown's 1D equations (bssn/bssneqs.py, v = 1) after the change of variables")
grr, gtt, Arr = a, b * r**2, a * Aa
Gt = Lam - 2 / (b * r)
dgrr, dgtt, d2grr, d2gtt = D(grr), D(gtt), D(grr, 2), D(gtt, 2)
v = 1
chi_B = (2 * K * alpha * chi / 3 - v * beta * dgrr * chi / (3 * grr)
         - 2 * v * beta * dgtt * chi / (3 * gtt) - sp.Rational(2, 3) * v * D(beta) * chi + beta * D(chi))
grr_B = (-2 * Arr * alpha - sp.Rational(1, 3) * v * beta * dgrr + beta * dgrr
         - 2 * grr * v * beta * dgtt / (3 * gtt) + 2 * grr * D(beta) - sp.Rational(2, 3) * grr * v * D(beta))
gtt_B = (Arr * gtt * alpha / grr - gtt * v * beta * dgrr / (3 * grr)
         - sp.Rational(2, 3) * v * beta * dgtt + beta * dgtt - sp.Rational(2, 3) * gtt * v * D(beta))
Arr_B = (-2 * alpha * Arr**2 / grr + K * alpha * Arr - v * beta * dgrr * Arr / (3 * grr)
         - 2 * v * beta * dgtt * Arr / (3 * gtt) - sp.Rational(2, 3) * v * D(beta) * Arr
         + 2 * D(beta) * Arr + 2 * alpha * chi * dgrr**2 / (3 * grr**2)
         - alpha * chi * dgtt**2 / (3 * gtt**2) - alpha * D(chi)**2 / (6 * chi)
         - sp.Rational(2, 3) * grr * alpha * chi / gtt + beta * D(Arr)
         + sp.Rational(2, 3) * grr * alpha * chi * D(Gt)
         - alpha * chi * dgrr * dgtt / (2 * grr * gtt)
         + chi * dgrr * D(alpha) / (3 * grr) + chi * dgtt * D(alpha) / (3 * gtt)
         - alpha * dgrr * D(chi) / (6 * grr) - alpha * dgtt * D(chi) / (6 * gtt)
         - sp.Rational(2, 3) * D(chi) * D(alpha) - alpha * chi * d2grr / (3 * grr)
         + alpha * chi * d2gtt / (3 * gtt) - sp.Rational(2, 3) * chi * D(alpha, 2)
         + alpha * D(chi, 2) / 3)
lapB = (chi * D(alpha, 2) / grr - chi * dgrr * D(alpha) / (2 * grr**2)
        + chi * dgtt * D(alpha) / (grr * gtt) - D(alpha) * D(chi) / (2 * grr))
K_B = 3 * alpha * Arr**2 / (2 * grr**2) + K**2 * alpha / 3 + beta * D(K) - lapB
Gt_B = (-v * beta * dgtt**2 / (grr * gtt**2) + Arr * alpha * dgtt / (grr**2 * gtt)
        - v * D(beta) * dgtt / (3 * grr * gtt) + D(beta) * dgtt / (grr * gtt) + beta * D(Gt)
        + Arr * alpha * dgrr / grr**3 - sp.Rational(4, 3) * alpha * D(K) / grr
        - 2 * Arr * D(alpha) / grr**2 + v * dgrr * D(beta) / (2 * grr**2)
        - dgrr * D(beta) / (2 * grr**2) - 3 * Arr * alpha * D(chi) / (grr**2 * chi)
        + v * beta * d2grr / (6 * grr**2) + v * beta * d2gtt / (3 * grr * gtt)
        + v * D(beta, 2) / (3 * grr) + D(beta, 2) / grr)
B_B = Gt_B + beta * D(B) - beta * D(Gt) - eta * B
ham_B = (-sp.Rational(3, 2) * Arr**2 / grr**2 + sp.Rational(2, 3) * K**2
         - sp.Rational(5, 2) * D(chi)**2 / (grr * chi) + 2 * D(chi, 2) / grr + 2 * chi / gtt
         - 2 * chi * d2gtt / (grr * gtt) + 2 * D(chi) * dgtt / (grr * gtt)
         + chi * dgrr * dgtt / (grr**2 * gtt) - D(chi) * dgrr / grr**2
         + chi * dgtt**2 / (2 * grr * gtt**2))
mom_B = (D(Arr) / grr - sp.Rational(2, 3) * D(K) - sp.Rational(3, 2) * Arr * D(chi) / (grr * chi)
         + sp.Rational(3, 2) * Arr * dgtt / (grr * gtt) - Arr * dgrr / grr**2)
gam_B = -dgrr / (2 * grr**2) + Gt + dgtt / (grr * gtt)

all_ok &= check("chi", chi_B - kchi)
all_ok &= check("a = g_rr", grr_B - ka)
all_ok &= check("b = g_tt / r^2", gtt_B / r**2 - kb)
# Brown substitutes the evolved Gt only in Rbar_rr; the covariant form also
# has Dhat_th Lambda^th = Lambda/r in Rbar_thth.  The two differ by a
# connection-constraint term (2/3) alpha chi (Lam - Delta^r)/r:
Delta_m = kern.connection_Delta(r, a - 1, b - 1, D(a), D(b))
all_ok &= check("Aa = A_rr / g_rr  (- 2/3 alpha chi (Lam - Delta)/r)",
                (Arr_B - Aa * grr_B) / grr - sp.Rational(2, 3) * alpha * chi * (Lam - Delta_m) / r - kAa)
all_ok &= check("K", K_B - kK)
# Lam = Gt + 2/(b r):  d_t Lam = d_t Gt - 2 d_t b / (b^2 r)
all_ok &= check("Lam = Gt + 2/(b r)", Gt_B - 2 * kb / (b**2 * r) - kLam)
kbr = kern.rhs_kernel(**dict(args, driver="brown"))
all_ok &= check("B (driver = 'brown') = bssn's Gamma-driver", B_B - kbr[8])
all_ok &= check("Hamiltonian", ham_B - kham)
all_ok &= check("momentum", mom_B - kmom)
all_ok &= check("connection", gam_B - kgam)

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
sys.exit(0 if all_ok else 1)
