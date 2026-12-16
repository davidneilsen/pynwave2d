# Reference-metric BSSN in spherical symmetry (RFBSSN)

This file gives the equations that `rfbssn_kernel.py` implements. Every
equation below was checked symbolically by `derivation/derive.py`
(run `python derivation/derive.py`; it takes about 15 s). The script:

* **Check 0.** Builds the reference-metric conformal Ricci tensor from the
  general tensor formula with $\bar\Lambda^i=\Delta^i$, and confirms that it
  equals the exact Ricci tensor of $\bar\gamma_{ij}$ (all six components).
* **Check 1.** Evaluates the full 3D covariant BSSN right-hand sides in
  $(r,\theta,\phi)$ by explicit index sums (no 1D reduction by hand), and
  confirms that they equal the kernel. It also confirms the following: the
  $\theta\theta$ and $\phi\phi$ parts are consistent; the off-diagonal parts
  and $\partial_t\bar\Lambda^{\theta,\phi}$ vanish; the trace
  $\bar A^i{}_i=0$ is preserved; and $\partial_t\ln(ab^2)=0$.
* **Check 2.** Transcribes Brown's 1D equations as coded in
  `bssn/bssneqs.py` (Lagrangian, $v=1$), changes variables, and compares them
  with the kernel. All equations and constraints agree, except one documented
  constraint-addition term (see "Relation to bssn/").

Citation note: the formulation follows Brown (2009), Montero &
Cordero-Carrión (2012) and Baumgarte et al. (2013). I did not have the PDFs
of the last two papers, so I give no equation numbers for them. The
equations here were verified by the symbolic checks above, not by comparing
term by term with the printed papers.

## 1. Variables

The physical spatial metric is $\gamma_{ij}=\chi^{-1}\bar\gamma_{ij}$, with
$\chi=e^{-4\phi}$. The reference metric is flat and spherical:
$\hat\gamma_{ij}=\mathrm{diag}(1,r^2,r^2\sin^2\theta)$. In spherical symmetry
the conformal metric is

$$
\bar\gamma_{ij}=\mathrm{diag}\left(a,\; b\,r^2,\; b\,r^2\sin^2\theta\right),\qquad
a = 1+h_a,\quad b = 1+h_b .
$$

The evolved variables all vanish or tend to 1 in flat space. None of them
carries an $r^2$ background.

| field | definition | flat value | parity in $x$ |
|---|---|---|---|
| `chi` (or `dchi`) | $\chi=e^{-4\phi}$ (or $\delta\chi = 1-\chi$) | 1 (0) | even |
| `ha` | $h_a=\bar\gamma_{rr}-1$ | 0 | even |
| `hb` | $h_b=\bar\gamma_{\theta\theta}/r^2-1$ | 0 | even |
| `Aa` | $A_a=\bar A^r{}_r$ (mixed) | 0 | even |
| `K` | $K=\gamma^{ij}K_{ij}$ | 0 | even |
| `Lam` | $\bar\Lambda^r$ (evolved; constraint $\bar\Lambda^r=\Delta^r$) | 0 | odd |
| `alpha` | lapse | 1 | even |
| `beta` | $\beta^r$ | 0 | odd |
| `B` | $B^r$ | 0 | odd |

**Trace-free part.** $\bar A^i{}_j=\mathrm{diag}(A_a,A_b,A_b)$ with
$A_b=-A_a/2$ imposed algebraically. Only $A_a$ is evolved, so the trace
$\bar A^i{}_i$ is exactly zero. Check 1 confirms that the continuum equations
preserve the trace: $\partial_t \bar A^\theta{}_\theta = -\tfrac12\partial_t \bar A^r{}_r$.

**Determinant.** The Lagrangian choice $\partial_t\ln\bar\gamma=0$ keeps
$\det\bar\gamma/\det\hat\gamma=ab^2=1$. After every RK stage, $a$ and $b$ are
rescaled by $(ab^2)^{-1/3}$, computed in deviation form,
$h\leftarrow h+(f-1)(1+h)$ with $f-1=\mathrm{expm1}(-\tfrac13\ln(ab^2))$.
This is the same projection as bssn's `enforce_det`.

**Why deviations.** Brown's $g_{\theta\theta}=b\,r^2\sim 10^4$ produces
round-off $\epsilon|g_{\theta\theta}|/h^2$ in its second derivative. Plain
$b$ still stores the $O(M/r)$ physics inside an $O(1)$ number. Evolving
$h_a$ and $h_b$ makes three things hold:

* the difference $a-b=h_a-h_b$ is formed without cancellation;
* derivative round-off scales with $|h|$, not with 1;
* the flat-space parts of the Hamiltonian constraint cancel analytically.

The last point holds because the only $1/r^2$ terms are multiplied by
$h_a-h_b$.

The derivative operators are applied to $\chi-1$ and $\alpha-1$ instead of
$\chi$ and $\alpha$. This is identical analytically. The nwave compact
operators do not annihilate constants exactly: $D_2(1)\approx 10^{-8}$ at the
boundary closure, and $D_1(1)\approx 7\times10^{-11}$.

## 2. Auxiliary quantities

Primes are $\partial_r$, and $r$ is the signed coordinate $x$ (see §6).

$$
L \equiv \partial_r\ln\sqrt{\bar\gamma/\hat\gamma}=\frac{a'}{2a}+\frac{b'}{b},
\qquad
L'=\frac{a''}{2a}-\frac{a'^2}{2a^2}+\frac{b''}{b}-\frac{b'^2}{b^2},
$$

$$
\Delta^r\equiv\bar\gamma^{jk}\left(\bar\Gamma^r_{jk}-\hat\Gamma^r_{jk}\right)
=\frac{a'}{2a^2}-\frac{b'}{ab}+\frac{2(h_a-h_b)}{ab\,r},
$$

$$
\bar D_k\beta^k=\beta'+\frac{2\beta}{r}+\beta L,\qquad
\partial_r(\bar D_k\beta^k)=\beta''+\frac{2}{r}\left(\beta'-\frac{\beta}{r}\right)+\beta' L+\beta L' .
$$

The physical Laplacian of the lapse is

$$
D^2\alpha=\frac{\chi}{a}\left(\alpha''-\frac{a'\alpha'}{2a}+\frac{b'\alpha'}{b}+\frac{2\alpha'}{r}\right)-\frac{\chi'\alpha'}{2a}.
$$

The trace-free Hessian operator, $a\left[(\bar D\bar D f)^r{}_r-(\bar D\bar D f)^\theta{}_\theta\right]$, is

$$
P(f)= f''-\frac{f'}{r}-f'\left(\frac{a'}{2a}+\frac{b'}{2b}\right).
$$

The conformal Ricci difference uses the evolved $\bar\Lambda^r$ through the
term $\bar\gamma_{k(i}\hat D_{j)}\bar\Lambda^k$:

$$
\bar R^r{}_r-\bar R^\theta{}_\theta=\left(\bar\Lambda^{r\prime}-\frac{\bar\Lambda^r}{r}\right)+\mathcal R,
$$

$$
\mathcal R=\frac{b''}{2ab}-\frac{b'^2}{2ab^2}-\frac{a''}{2a^2}-\frac{3a'b'}{4a^2b}+\frac{a'^2}{a^3}
+\frac1r\left(\frac{2b'}{b^2}-\frac{b'}{ab}-\frac{a'}{a^2}\right)+\frac{3(h_a-h_b)}{ab\,r^2}.
$$

The conformal Ricci scalar (exact, from the metric) is

$$
\bar R=-\frac{2b''}{ab}+\frac{b'^2}{2ab^2}+\frac{a'b'}{a^2b}-\frac{6b'}{ab\,r}+\frac{2a'}{a^2r}+\frac{2(h_a-h_b)}{ab\,r^2}.
$$

## 3. Evolution equations

These are the general covariant BSSN equations (Brown 2009; Montero &
Cordero-Carrión 2012; Baumgarte et al. 2013) with the Lagrangian choice,
$\hat\gamma$ flat spherical, and the variables above:

$$
\partial_t\bar\gamma_{ij}=\mathcal L_\beta\bar\gamma_{ij}-\tfrac23\bar\gamma_{ij}\bar D_k\beta^k-2\alpha\bar A_{ij},
$$

$$
\partial_t\chi=\beta^k\partial_k\chi+\tfrac23\chi\left(\alpha K-\bar D_k\beta^k\right),
$$

$$
\partial_tK=\beta^k\partial_kK-D^2\alpha+\alpha\left(\bar A_{ij}\bar A^{ij}+\tfrac13K^2\right),
$$

$$
\partial_t\bar A_{ij}=\mathcal L_\beta\bar A_{ij}-\tfrac23\bar A_{ij}\bar D_k\beta^k-2\alpha\bar A_{ik}\bar A^k{}_j+\alpha\bar A_{ij}K
+\chi\left[-D_iD_j\alpha+\alpha R_{ij}\right]^{\rm TF},
$$

$$
\begin{aligned}
\partial_t\bar\Lambda^i={}&\beta^k\partial_k\bar\Lambda^i-\Delta^k\partial_k\beta^i+\bar\gamma^{jk}\hat D_j\hat D_k\beta^i
+\tfrac23\Delta^i\bar D_k\beta^k+\tfrac13\bar D^i\bar D_k\beta^k\\
&-2\bar A^{ij}\left(\partial_j\alpha-6\alpha\partial_j\phi\right)+2\alpha\bar A^{jk}\Delta^i{}_{jk}-\tfrac43\alpha\bar\gamma^{ij}\partial_jK .
\end{aligned}
$$

The physical Ricci tensor is $R_{ij}=\bar R_{ij}+R^\chi_{ij}$, where
$\bar R_{ij}$ is in reference-metric form with $\bar\Lambda^k$:

$$
\bar R_{ij}=-\tfrac12\bar\gamma^{kl}\hat D_k\hat D_l\bar\gamma_{ij}+\bar\gamma_{k(i}\hat D_{j)}\bar\Lambda^k+\Delta^k\Delta_{(ij)k}
+\bar\gamma^{kl}\left(2\Delta^m{}_{k(i}\Delta_{j)ml}+\Delta^m{}_{ik}\Delta_{mjl}\right).
$$

Evolved versus metric quantities follow Brown's 1D code:

* The evolved $\bar\Lambda^r$ appears only in the advection term and in the
  $\hat D\bar\Lambda$ term of $\bar R_{ij}$.
* $\Delta^r$ computed from $a$ and $b$ is used in $-\Delta^k\partial_k\beta^i$
  and in $\tfrac23\Delta^i\bar D_k\beta^k$.

In spherical symmetry these become the following.

$$
\partial_t h_a=\beta h_a'+\tfrac43a\left(\beta'-\frac{\beta}{r}\right)-\tfrac23a\beta L-2\alpha aA_a
$$

$$
\partial_t h_b=\beta h_b'-\tfrac23b\left(\beta'-\frac{\beta}{r}\right)-\tfrac23b\beta L+\alpha bA_a
$$

$$
\partial_t\chi=\beta\chi'+\tfrac23\chi\left(\alpha K-\bar D_k\beta^k\right)
$$

$$
\partial_tK=\beta K'-D^2\alpha+\alpha\left(\tfrac32A_a^2+\tfrac13K^2\right)
$$

$$
\partial_tA_a=\beta A_a'+\alpha KA_a+\tfrac23\left[\frac{\alpha}{2a}P(\chi)-\frac{\alpha\chi'^2}{4a\chi}-\frac{\alpha'\chi'}{a}-\frac{\chi}{a}P(\alpha)
+\alpha\chi\left(\bar\Lambda^{r\prime}-\frac{\bar\Lambda^r}{r}+\mathcal R\right)\right]
$$

$$
\begin{aligned}
\partial_t\bar\Lambda^r={}&\beta\bar\Lambda^{r\prime}-\Delta^r\beta'+\frac{\beta''}{a}+\frac{2}{b\,r}\left(\beta'-\frac{\beta}{r}\right)
+\tfrac23\Delta^r\bar D_k\beta^k+\frac{1}{3a}\partial_r(\bar D_k\beta^k)\\
&-\frac{2A_a}{a}\left(\alpha'+\frac{3\alpha\chi'}{2\chi}\right)
+\alpha A_a\left(\frac{a'}{a^2}+\frac{b'}{ab}-\frac{2(h_a-h_b)}{ab\,r}\right)-\frac{4\alpha K'}{3a}
\end{aligned}
$$

With `conformal_var = "dchi"`, $\delta\chi=1-\chi$ is evolved:
$\partial_t\delta\chi=-\partial_t\chi$, and $\chi=1-\delta\chi$ is used in
the equations.

### Gauge (as in bssn/: `rhs_gauge`, `gen_puncture_runs.py` settings)

The 1+log lapse with $k=2$ uses $\alpha^2f(\alpha)=2\alpha$; the lapse and
shift advection parameters are $\lambda=1$. The Γ-driver uses $\eta=2$
(constant).

$$
\partial_t\alpha=\beta\alpha'-2\alpha K,\qquad
\partial_t\beta^r=\tfrac34B^r+\beta\beta^{r\prime},
$$

$$
\text{covariant (default):}\qquad
\partial_tB^r=\partial_t\bar\Lambda^r-\beta\bar\Lambda^{r\prime}+\beta B^{r\prime}-\eta B^r .
$$

This is the bssn form $\partial_tB=\partial_t\tilde\Gamma-\beta\partial\tilde\Gamma+\beta\partial B-\eta B$
with Brown's $\tilde\Gamma^r$ replaced by the vector $\bar\Lambda^r$. It is
the spherical form of the standard Cartesian moving-puncture driver.

The option `gamma_driver = "brown"` drives $B$ with Brown's
$\tilde\Gamma^r=\bar\Lambda^r-2/(br)$ instead. It reproduces bssn's continuum
gauge exactly (verified in Check 2):

$$
\partial_tB^r\big|_{\rm brown}=\partial_tB^r\big|_{\rm cov}
+\frac{2\left(\partial_tb-\beta b'\right)}{b^2r}-\frac{2\beta}{b\,r^2}.
$$

The extra terms are not regular at $r=0$ for odd $\beta$: they behave like
$\beta/r^2\sim1/r$, and like $A_a/r$.

Advection terms $\beta\partial_r u$ use the operator's upwind (lopsided)
stencil when it has one (E4, E6), or `upwind_advection`, as in bssn/. In the
$B$ equation, $-\beta\bar\Lambda^{r\prime}$ uses the centred derivative,
exactly as bssn uses `d_Gamma_r`.

## 4. Constraints

These are the same continuum quantities that bssn/ reports.

$$
\mathcal H=\chi\bar R+\frac{2}{a}\left(\chi''-\frac{a'\chi'}{2a}+\frac{b'\chi'}{b}+\frac{2\chi'}{r}\right)-\frac{5\chi'^2}{2a\chi}-\tfrac32A_a^2+\tfrac23K^2
\;\;\left(=R+\tfrac23K^2-\bar A_{ij}\bar A^{ij}\right)
$$

$$
\mathcal M_r=\bar D_j\bar A^j{}_r-\tfrac23K'-\frac{3\bar A^j{}_r\chi'}{2\chi}
=A_a'+\frac{3A_a}{r}+\frac{3A_ab'}{2b}-\frac{3A_a\chi'}{2\chi}-\tfrac23K'
$$

$$
\mathcal G^r=\bar\Lambda^r-\Delta^r(a,b)
$$

bssn's `gamcom` is $\tilde\Gamma^r-\tilde\Gamma^r(g)$. Both of its terms
differ from the ones here by the same flat piece $-2/(br)$, so the two
quantities are equal. As in bssn, all constraints are set to zero for
$|r|<0.5$ and in the ghost zones. The norms use the same
$r_{AH}<|r|<$ `bhmask_outer_radius` mask.

## 5. Apparent horizon

The outgoing null expansion of an $r=$ const sphere, times $|r|$, is

$$
|r|\,\Theta=|r|\left[\left(\frac{b'}{b}+\frac2r-\frac{\chi'}{\chi}\right)\sqrt{\frac{\chi}{a}}-2K^\theta{}_\theta\right],
\qquad K^\theta{}_\theta=-\tfrac12A_a+\tfrac13K .
$$

The horizon is located with bssn's `find_ah_zero`. The mass is
$M_{AH}=\sqrt{\mathcal A/16\pi}=\tfrac12|r_{AH}|\sqrt{b/\chi}$. The code
interpolates $b$ and $\chi$, not $b\,r^2$.

## 6. Grid, parity and $r=0$

The grid is bssn's two-sided cell-centred grid. With $X_{\min}<0$, $N_x$ is
made odd and `Grid1D(cell_centered=True)` places points at
$x=\pm(i+\tfrac12)h$. No point lies at $r=0$, and the compact operators run
across the origin with no inner boundary. Every $1/r$ uses the signed
coordinate $r=x$.

With the parities in §1, every term has the parity of its field. For example:

* $\beta/r$, $\Lambda/r$ and $\alpha'/r$ are even.
* $(h_a-h_b)/r$ is odd.

For smooth data the $1/r$ factors appear only in regular combinations:

* $f'-f/r=O(r^2)$ for odd $f$ ($\beta$, $\bar\Lambda^r$).
* $f''-f'/r=O(r^2)$ and $f'/r=O(1)$ for even $f$.
* $(h_a-h_b)/r^2=O(1)$, because $a=b$ at the centre of a regular metric.

These combinations are written that way in the kernel. Two exceptions remain:

* $3A_a/r$ in $\mathcal M_r$ is regular only when $A_a(0)=0$, which holds for
  smooth data.
* The brown driver adds $\beta/r^2$ and $A_a/r$, which are not regular.

The puncture is not a smooth centre. For example, the trumpet has
$A_a(0)\approx-0.89$ and $\chi\propto r^2$. As in bssn, the region
$|r|<0.5$ is excluded from the constraint norms.

## 7. Outer boundary

The outer boundary uses the Sommerfeld condition with bssn's optional $R^{-3}$
tail correction (`bssn/sommerfeld_tail.py`, reused). It is applied to every
evolved field at both ends:
$\partial_tu=-v\left[\mathrm{sign}(r)u'+n(u-u_\infty)/|r|\right]$. The
asymptotes $u_\infty$ are 1 for $\chi$ and $\alpha$ (0 for $\delta\chi$), and
0 for all other fields. The falloffs are $n=1$ for $\chi$, $h_a$, $h_b$,
$\alpha$, $\beta$ and $B$, and $n=2$ for $A_a$, $K$ and $\bar\Lambda^r$. The
speed is $v=1$, except $\sqrt2$ for $\alpha$. With these variables, bssn's
special $g_{\theta\theta}$ treatment is not needed.

## 8. Relation to bssn/ (Brown 2008)

The variables map as $g_{rr}=a$, $g_{\theta\theta}=b\,r^2$,
$A_{rr}=a\,A_a$ and $\tilde\Gamma^r=\bar\Lambda^r-2/(br)$. Under this map the
$\chi$, $g$, $K$ and $\bar\Lambda$ equations and all three constraints are
identical to bssn's (Check 2). The $A_a$ equation differs by a
connection-constraint addition:

$$
\partial_tA_a\big|_{\rm RFBSSN}=\partial_tA_a\big|_{\rm Brown}-\tfrac23\alpha\chi\,\frac{\bar\Lambda^r-\Delta^r}{r}.
$$

The reason is that Brown substitutes the evolved $\tilde\Gamma^r$ only in
$\bar R_{rr}$. The covariant form also has
$\hat D_\theta\bar\Lambda^\theta=\bar\Lambda^r/r$ in $\bar R_{\theta\theta}$,
which gives the regular combination $\bar\Lambda^{r\prime}-\bar\Lambda^r/r$.
The Γ-driver differs as described in §3, unless `gamma_driver = "brown"` is set.

## References

* J. D. Brown, *Puncture evolution of Schwarzschild black holes*, PRD 77, 044018 (2008), arXiv:0705.3845 [`Brown2008`].
* J. D. Brown, *Covariant formulations of BSSN and the standard gauge*, PRD 79, 104029 (2009).
* P. J. Montero and I. Cordero-Carrión, *BSSN equations in spherical coordinates without regularization: vacuum and non-vacuum spherically symmetric spacetimes*, PRD 85, 124037 (2012).
* T. W. Baumgarte, P. J. Montero, I. Cordero-Carrión and E. Müller, *Numerical relativity in spherical polar coordinates: evolution calculations with the BSSN formulation*, PRD 87, 044026 (2013) [`Baumgarte2013`].
