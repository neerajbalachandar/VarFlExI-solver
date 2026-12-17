# Interface work conservation without a transpose relation

This note states and proves what the VarFlExI interface transfer conserves when
the fluid geometry is **not** updated with the transpose of the load operator.
It is written for Sec. 3.3 (or an appendix) of the paper. Equation numbers
"(P.xx)" refer to the manuscript: (P.33)-(P.36) interface work,
(P.47)-(P.49) the force/moment residuals e_F, e_M. Every hypothesis is checked
against the code and measured by `operator_verification.py`; the numbers quoted
in Sec. 6 come from `results/operator/` (see README.md).

## 1. Setting and notation

* Fluid side: panels $a = 1,\dots,n$ with force-application points
  $\mathbf{x}_a$ and forces $\mathbf{F}_a \in \mathbb{R}^3$. In FLOWUnsteady the
  Kutta–Joukowski force acts on the bound-vortex segment AB at the quarter chord
  (fluid `eta_force = eta_bv = 1/4`, audit F4), so $\mathbf{x}_a$ is the
  midpoint of AB. The stacked force is $\mathbf{F} = (\mathbf{F}_1,\dots,\mathbf{F}_n)$.
* Structure side: interface nodes $i = 1,\dots,N$ (vertices of the plate mesh)
  at $\mathbf{x}_i$, displacement DOFs $\mathbf{q}_i = (u_{x},u_{y},w)_i$
  (coordinate-matched parent-space DOFs, audit F9). The reference plate and the
  reference force points are planar: $z_i = z_a = 0$.
* Load transfer (P.37): $\mathbf{f} = \mathsf{T}_F\,\mathbf{F}$. Every operator in
  the code acts componentwise with scalar weights,
  $\mathbf{f}_i = \sum_a T_{ia}\mathbf{F}_a$, i.e.
  $\mathsf{T}_F = T\otimes I_3$ with $T\in\mathbb{R}^{N\times n}$:

  | operator | $T_{ia}$ | code |
  |---|---|---|
  | CRM | $\int_{P_a}\phi_i\,\mathrm{d}A / |P_a|$ ($\phi_i$ the P1 hat function, $P_a$ the panel) | `CommonRefinementMesh.build_common_refinement_operator` |
  | RBF (audit F15) | $T = H_F^{\mathsf T}$, $H_F$ the Wendland-C2 + linear RBF interpolation from the nodes to $\mathbf{x}_a$ | `RBFTransfer` (`coupling/utils/rbf_transfer.py`) |
  | MC-CRM$_\ell$ (production) | $\int_{\Gamma_a}N_i\rho_a\,\mathrm ds$, $N_i$ the P2 basis, $\Gamma_a$ the quarter-chord segment of panel $a$ | `LineLoadOperator` (`coupling/utils/line_transfer.py`), `force_transfer_mode: line_mccrm` |

* Fluid geometry: the fluid moves its force points by
  $\delta\mathbf{x}_a = \sum_i G_{ai}\,\delta\mathbf{q}_i$, $\mathsf{G} = G\otimes I_3$, with

  $$G = A\,S\,\big[(1-\eta_{bv})\,G^{LE} + \eta_{bv}\,G^{TE}\big],\qquad (1)$$

  where $G^{LE}, G^{TE}\in\mathbb{R}^{n\times N}$ map the nodal displacements to the
  LE/TE stations (1-D CRM average along the edge lines,
  `build_edge_common_refinement_operator`, or the RBF interpolant $H_G$),
  $S\in\mathbb{R}^{(n+1)\times n}$ is the station-to-node linear
  inter/extrapolation (`stations_to_nodes`, `fluid/src/geom_update.jl`), the
  bracket is the chordwise placement of the bound-vortex nodes
  (`geom_receiver.jl`), and $A\in\mathbb{R}^{n\times(n+1)}$ takes the midpoint
  of AB. $S$ and the bracket commute because both are linear. This is the map
  the fluid actually applies; `operator_verification.py` replays one
  displacement through the production Julia code on a FLOWVLM wing and matches
  (1) to $1.2\times10^{-16}$ m.

* Virtual work of an increment $\delta\mathbf{q}$ (P.33)–(P.36):

  $$\delta W_f = \sum_a \mathbf{F}_a\cdot\delta\mathbf{x}_a = \mathbf{F}^{\mathsf T}\mathsf{G}\,\delta\mathbf{q},\qquad
    \delta W_s = \sum_i \mathbf{f}_i\cdot\delta\mathbf{q}_i = \mathbf{F}^{\mathsf T}\mathsf{T}_F^{\mathsf T}\,\delta\mathbf{q},$$

  $$D(\mathbf{F},\delta\mathbf{q}) := \delta W_f - \delta W_s = \mathbf{F}^{\mathsf T}\big(\mathsf{G} - \mathsf{T}_F^{\mathsf T}\big)\,\delta\mathbf{q}. \qquad (2)$$

  The transpose construction of van Schie et al. (2023), $\mathsf{G} = \mathsf{T}_F^{\mathsf T}$,
  makes $D \equiv 0$ for every $\mathbf{F}$ and $\delta\mathbf{q}$. The former
  VarFlExI metric evaluated exactly this identity
  ($(\mathsf{T}_F^{\mathsf T}\delta\mathbf q)\cdot\mathbf F$ vs
  $\delta\mathbf q\cdot\mathsf T_F\mathbf F$), which is round-off for **any**
  $T$ (audit F14) and never sees $\mathsf G$. Here $\mathsf G\neq\mathsf T_F^{\mathsf T}$,
  and $D$ is the quantity to control.

Why not the transpose? $\mathsf T_F^{\mathsf T}$ returns one displacement per
panel, at $\mathbf x_a$. The lifting-surface geometry needs the LE, TE and
control point of every panel (the chord orientation sets the local incidence),
so a transpose update would have to be extended from one point to many — a
one-to-many reconstruction that the transpose relation does not define. VarFlExI
therefore uses the separate 1-D operators $G^{LE}, G^{TE}$; the statements below
replace the transpose identity.

## 2. A duality lemma

**Lemma 1 (load conservation ⇔ affine reproduction of the transpose).** Let
$T$ have scalar weights and the points be planar. Then, for all $\mathbf F$,

1. $\sum_i\mathbf f_i = \sum_a\mathbf F_a$ $\iff$ $\sum_i T_{ia} = 1$ for every $a$;
2. given 1, $\sum_i \mathbf x_i\times\mathbf f_i = \sum_a\mathbf x_a\times\mathbf F_a$
   (moment about any point) $\iff$ $\sum_i T_{ia}\,\mathbf x_i = \mathbf x_a$ for every $a$;
3. 1 and 2 together $\iff$ $T^{\mathsf T}$ reproduces every affine function of
   $(x,y)$ at the points $\mathbf x_a$: $(T^{\mathsf T}\ell)_a = \ell(\mathbf x_a)$
   for $\ell(\mathbf x) = \alpha + \boldsymbol\beta\cdot\mathbf x$.

*Proof.* (1) $\sum_i\mathbf f_i = \sum_a(\sum_iT_{ia})\mathbf F_a$; equality for all
$\mathbf F$ forces $\sum_iT_{ia}=1$. (2)
$\sum_i\mathbf x_i\times\mathbf f_i = \sum_a\mathbf v_a\times\mathbf F_a$ with
$\mathbf v_a = \sum_iT_{ia}\mathbf x_i$; equality with $\sum_a\mathbf x_a\times\mathbf F_a$
for all $\mathbf F_a$ requires $(\mathbf v_a-\mathbf x_a)\times\mathbf F_a = 0$ for all
$\mathbf F_a$, i.e. $\mathbf v_a = \mathbf x_a$; with 1, a change of moment
reference point adds $\mathbf r_0\times(\sum\mathbf f-\sum\mathbf F) = 0$.
The $z$-components are $0 = 0$ for planar points. (3) $(T^{\mathsf T}\ell)_a =
\alpha\sum_iT_{ia} + \boldsymbol\beta\cdot\sum_iT_{ia}\mathbf x_i$. $\square$

An infinitesimal rigid motion $\mathbf r(\mathbf x) = \mathbf c + \boldsymbol\theta\times\mathbf x$
restricted to the plane $z = 0$ is affine in $(x,y)$ in each component, so (3)
contains rigid-motion reproduction. For scalar-weight operators the converse
also holds (the $x$- and $y$-rotations already require items 1–2), so **force
and moment conservation, rigid-motion reproduction of $T^{\mathsf T}$, and affine
reproduction of $T^{\mathsf T}$ are the same property.**

## 3. Theorem 1: exact conservation for rigid motions

**Theorem 1.** Suppose (H1) $\mathsf T_F$ conserves force and moment about the
force-application points (Lemma 1, items 1–2), and (H2) $\mathsf G$ reproduces
infinitesimal rigid motions at those points: if $\delta\mathbf q_i = \mathbf r(\mathbf x_i)$
with $\mathbf r(\mathbf x) = \mathbf c+\boldsymbol\theta\times\mathbf x$, then
$\delta\mathbf x_a = \mathbf r(\mathbf x_a)$. Then

$$D(\mathbf F,\delta\mathbf q) = 0\quad\text{for every }\mathbf F\text{ and every rigid }\delta\mathbf q,$$

whatever the relation between $\mathsf G$ and $\mathsf T_F$.

*Proof.*
$\delta W_s = \sum_i\mathbf f_i\cdot(\mathbf c+\boldsymbol\theta\times\mathbf x_i)
= \mathbf c\cdot\sum_i\mathbf f_i + \boldsymbol\theta\cdot\sum_i\mathbf x_i\times\mathbf f_i
\overset{(H1)}{=} \mathbf c\cdot\sum_a\mathbf F_a + \boldsymbol\theta\cdot\sum_a\mathbf x_a\times\mathbf F_a
= \sum_a\mathbf F_a\cdot\mathbf r(\mathbf x_a) \overset{(H2)}{=} \delta W_f.$ $\square$

**Corollary 1 ($e_F$, $e_M$ are rigid-motion work defects).** If (H2) holds but
(H1) need not, let $\mathbf r_F = \sum_i\mathbf f_i-\sum_a\mathbf F_a$ and
$\mathbf r_M = \sum_i(\mathbf x_i-\mathbf x_0)\times\mathbf f_i-\sum_a(\mathbf x_a-\mathbf x_0)\times\mathbf F_a$
(the residuals of (P.47)–(P.49), about the rotation centre $\mathbf x_0$). Then for
$\mathbf r(\mathbf x) = \mathbf c+\boldsymbol\theta\times(\mathbf x-\mathbf x_0)$

$$D = -\big(\mathbf c\cdot\mathbf r_F + \boldsymbol\theta\cdot\mathbf r_M\big).\qquad(3)$$

So $e_F$ and $e_M$ are exactly the translational and rotational interface work
defects, and they are the only part of $D$ that survives on rigid motions.
*Plain CRM* has $\sum_iT_{ia}\mathbf x_i = \bar{\mathbf x}_a$, the panel centroid
(mid-chord), so $\mathbf r_M = \sum_a(\bar{\mathbf x}_a-\mathbf x_a)\times\mathbf F_a$ with
$\bar{\mathbf x}_a-\mathbf x_a = c(\tfrac12-\eta_F)\,\mathbf e_x = \tfrac c4\mathbf e_x$:
a pitch rotation $\theta_y$ leaves the defect $D = -\theta_y\,\tfrac c4\sum_aF_{z,a}$
(up to the sign convention), which is of the same size as the work itself
($e_W = O(1)$). This holds whenever the CRM centre of load differs from the
force point, at every resolution.

**Which operators satisfy the hypotheses (current code).**

| | (H1) force | (H1) moment about $\mathbf x_a$ | (H2) rigid / affine at $\mathbf x_a$ |
|---|---|---|---|
| CRM loads | yes | **no** ($c/4$ lever arm) | — |
| RBF loads (F15) | yes | yes (exact, linear tail) | — |
| MC-CRM$_\ell$ loads (line, P2 trace) | yes | yes (exact: P2 reproduces affine fields; density centroid at $\mathbf x_a$) | — (also $\mu_a=0$ exactly, unswept) |
| CRM geometry $G$ | — | — | yes (exact). The edge average is now taken on the physical LE/TE line. The former $10^{-6}c$ inward offset left a $1.6\times10^{-7}$ rigid-rotation defect. |
| RBF geometry $G$ (F15) | — | — | yes (exact) |

$S$ reproduces affine functions of $y$ including the end extrapolation, the
chordwise placement is exact for fields affine in $x$, and $A$ averages two
nodes, so (H2) for $G$ reduces to affine reproduction of the station maps. The
1-D CRM average of a P1-interpolated affine field over the dual segment
$[y_{a-1/2},y_{a+1/2}]$ equals its value at the segment midpoint, which is the
station for the uniform `midpoint` sampling used by the code (for non-uniform
stations it is $O(h)$ off).

## 4. Theorem 2: asymptotic conservation for deformations

Write the operator errors at the force points for a smooth field $\delta\mathbf u$
sampled at the nodes, $\delta\mathbf q_i = \delta\mathbf u(\mathbf x_i)$:

$$\mathbf e^G_a = (\mathsf G\delta\mathbf q)_a-\delta\mathbf u(\mathbf x_a),\qquad
  \mathbf e^T_a = (\mathsf T_F^{\mathsf T}\delta\mathbf q)_a-\delta\mathbf u(\mathbf x_a).$$

From (2), $D = \sum_a\mathbf F_a\cdot(\mathbf e^G_a-\mathbf e^T_a)$, hence

$$|D|\;\le\;\|\mathbf F\|_{1}\,\big(E_G+E_T\big),\qquad \|\mathbf F\|_1=\sum_a|\mathbf F_a|,\quad E_\bullet = \max_a|\mathbf e^\bullet_a|. \qquad(4)$$

**Lemma 2 (stencil error).** Let a row $w_{a\cdot}$ of a scalar-weight map
reproduce affine functions at $\mathbf x_a$. Then, with
$\Delta\mathbf x_i = \mathbf x_i-\mathbf x_a$,

$$e_a = \sum_i w_{ai}\,R_a(\mathbf x_i),\qquad R_a(\mathbf x) = \delta u(\mathbf x)-\delta u(\mathbf x_a)-\nabla\delta u(\mathbf x_a)\cdot(\mathbf x-\mathbf x_a),$$

and, if the field is affine in the chordwise coordinate,
$\delta u = \alpha(y)+x\,\beta(y)$ (spanwise bending plus twist — what a single
chordwise lifting-surface panel can represent),

$$e_a = \sum_i w_{ai}\Big[\tfrac12\big(\alpha''+x_i\beta''\big)(\xi_i)\,\Delta y_i^2\Big] \;+\;\beta'(y_a)\,\mu_a,\qquad
  \mu_a = \sum_i w_{ai}\,\Delta x_i\,\Delta y_i . \qquad(5)$$

*Proof.* Insert the affine reproduction ($\sum_iw_{ai} = 1$,
$\sum_iw_{ai}\Delta\mathbf x_i = 0$) and expand
$\alpha(y_i)+x_i\beta(y_i)$ about $y_a$ with Taylor remainders; the only
cross term is $(x_i-x_a)\beta'(y_a)(y_i-y_a)$. $\square$

**Theorem 2.** Assume (A1) $T^{\mathsf T}$ and $G$ reproduce affine functions at
$\mathbf x_a$ (Theorem 1's hypotheses), (A2) the stencils are uniformly bounded,
$\sum_i|w_{ai}|\le\Lambda$, and their spanwise extent is $O(h)$, $h$ the panel width
(so $\sum_i|w_{ai}|\Delta y_i^2\le C h^2$), and (A3) the mixed moments of the
force stencils vanish to second order, $\max_a|\mu_a| = O(h^2)$. Then for every
field affine in the chordwise coordinate,

$$|D|\;\le\;C\,\|\mathbf F\|_1\,h^2\big(|\alpha|_{2,\infty}+\max|x|\,|\beta|_{2,\infty}+|\beta|_{1,\infty}\big) = O(h^2).$$

*Proof.* (4) and (5) for both maps. For $G$ the station stencils lie on the
LE/TE lines ($\Delta x_i=0$ within each station stencil, $\mu=0$), $S$ and $A$ are
second-order spanwise interpolations of the station values and the chordwise
placement is exact for $x$-affine fields, so $E_G = O(h^2)$ (plus $O(h_s^2)$ from
the P1 interpolation of the nodal data). For $T^{\mathsf T}$ apply (5) with (A2)–(A3). $\square$

Remarks.

1. *(A3) for the CRM family.* For plain CRM,
   $\mu_a = |P_a|^{-1}\int_{P_a}I_h[(x-\bar x_a)(y-\bar y_a)]\,\mathrm dA = 0+O(h_s^2)$
   about the centroid (the P1 interpolation error of a quadratic), but CRM fails
   (A1). For MC-CRM$_\ell$, (A3) holds exactly: $\mu_a=\int_{\Gamma_a}\xi\eta\,\rho_a\,\mathrm ds=0$
   on the unswept force line ($\xi\equiv0$ on $\Gamma_a$), and $O(h^2)$ on a swept line,
   on any structural mesh (`stencil_moments.csv`, `max_mixed_moment_over_ch`).
2. *RBF.* $e^T$ and $e^G$ are RBF interpolation errors, not stencil moments. With a
   fixed support radius $r$ and $h_s\to0$ (non-stationary) they converge; with
   $r\propto h_s$ (stationary) compactly supported RBF interpolation saturates
   (Wendland 2005, Ch. 11). The code uses $r = \max(r_{\mathrm{cfg}},3h_s)$, so
   coarse meshes are stationary and fine meshes non-stationary.
3. *Chordwise camber is a model limit.* For $\delta u = \tfrac12\kappa(x-x_c)^2$
   the fluid geometry sees only LE/TE, $e^G = -\tfrac12\kappa\,\eta_F(1-\eta_F)c^2$,
   while $e^T = \tfrac12\kappa\sum_iw_{ai}\Delta x_i^2$; both are $O(\kappa c^2)$ and do
   not refine away with $n_{\text{chord}} = 1$. The structure does work on the
   camber mode that the one-panel lifting surface cannot exchange.
4. *Transpose map.* With $\mathsf G = \mathsf T_F^{\mathsf T}$ the defect is zero
   identically, but the fluid geometry error is $E_T$: $O(1)$ for plain CRM (a
   twist $\beta$ gives $e^T_a = \beta\,c/4$), $O(h^2)$ for MC-CRM$_\ell$ and RBF only
   for chord-affine fields, and the update defines only $\mathbf x_a$, not LE/TE.
   The separate operator trades an $O(h^2)$ work defect for an $O(h^2)$ geometry
   error at all chord stations; the transpose trades zero defect for the
   geometry error of the load stencil.

## 5. Time-discrete statement (coupled runs)

The coupler writes, for the interval closed at callback $k+1$
(`coupling/varflexi.py`, `interface_energy_row`),

$$W_f^k = \sum_a\mathbf F^k_a\cdot(\mathbf X_a^{k+1}-\mathbf X_a^k),\qquad
  W_s^k = \mathbf f^k\cdot(\mathbf q^k-\mathbf q^{k-1}),\qquad \mathbf f^k = \mathsf T_F\mathbf F^k,$$

with $\mathbf X_a$ the force points reported by the fluid (FLOWVLM AB midpoints
after the kinematic hook), $\mathbf F^k$ the load sent to the solid (after the
coupler's relaxation), and $W_s^k$ computed by the solid from the global load
vector and DOF increment (`interface_work_solid`). The fluid geometry at
callback $k+1$ is $\mathbf X^{k+1} = \mathbf X^{\mathrm{ref}}+\mathsf G\mathbf q^k$
(geometry relaxation 1), so

$$W_f^k-W_s^k = D(\mathbf F^k,\mathbf q^k-\mathbf q^{k-1})\quad\text{exactly}, \qquad
\sum_{k\le K}(W_f^k-W_s^k) = \sum_{k\le K}D(\mathbf F^k,\Delta\mathbf q^k).$$

No time-level error enters: both sides use the same load and the same increment.
(The generalized-α stage extrapolation of the load, audit F8, changes the work
of the *applied* load, `work_solid_applied_load_J`; that difference is a
time-integration term, not an interface-transfer defect.) With
`geom_relax` $<1$ the fluid geometry lags $\mathsf G\mathbf q^k$ and $D$ also
contains the relaxation lag.

## 6. Numerical confirmation (summary)

The numbers are in `results/operator/` and `tables/wc_*.{csv,tex}`. The pairs evaluated
(loads / geometry) are CRM/CRM, RBF/RBF and MC-CRM$_\ell$/CRM (production). The levels
are n_span = 10…160 on matched and non-matching meshes, plus the Table 3 plate.

* **Rigid modes.** $e_W\le2\times10^{-16}$ for MC-CRM$_\ell$/CRM and RBF/RBF. Plain CRM gives $1.6\times10^{-2}$, with $e_{M_y}=0.250$ exactly.
* **Twist** (order between n_span 80 and 160):

  | operator pair | matched | non-matching | note |
  |---|---|---|---|
  | CRM / CRM | 0.00 | 0.00 | defect stays 0.50: (A1) fails |
  | RBF / RBF | 2.00 | 2.67 | $\mu/(ch)\approx10^{-2}$ on non-matching meshes; not a clean rate |
  | MC-CRM$_\ell$ / CRM | 2.00 | 2.00 | $\mu=0$ by construction |

* **Bending.** Order ≈ 2 for every pair.
* **Camber.** $e_W=O(1)$: model limit, excluded.
* **Transpose map.** $D\equiv0$ is an identity and is not evaluated further. Remark 4 gives its geometry error.

## 7. The production line operator MC-CRM$_\ell$

* **Operator.** `force_transfer_mode: line_mccrm` (`coupling/utils/line_transfer.py`) uses $w_{ia}=\int_{\Gamma_a}N_i\rho_a\,ds$ on the quarter-chord segment of each panel, with the P2 basis and the loads on all P2 trace DOFs. Quadratic reproduction gives (H1), (H2) and $\mu_a=0$ (unswept; $O(h^2)$ when swept) without any constraint or optimisation. The proof is in `tex/appendix_interface_work.tex`, section "Consequences for the operators".
* **Geometry.** It is paired with the 1-D CRM LE/TE edge transfer. That map is exact for affine fields and has zero mixed moment by the LE/TE blend argument. On the Table 3 mesh its force-point error for twist is $1.3\times10^{-7}$ m, against $5.8\times10^{-7}$ m for the RBF geometry.
* **Consistency** (MMS; `studies/mms/results/transfer_diagnostics/DIAGNOSIS.md`). MC-CRM$_\ell$ converges at order 2.00 on aligned and cut meshes. The Wendland-C2 RBF converges at 2.00 with a smaller constant on aligned meshes and is non-monotone on cut meshes. MC-CRM$_\ell$ is therefore not uniformly more accurate than RBF. Its advantages are exact conservation, a clean rate on every mesh family with no support-radius parameter, and setup cost (0.6 s against 188 s at n_span 160).
* **Coupled** (Table 3 discretisation, 0.5 s, 499 intervals). The absolute cumulative defect is $5.9\times10^{-5}$ (CRM/CRM), $7.4\times10^{-5}$ (MC-CRM$_\ell$/CRM) and $7.5\times10^{-5}$ (RBF/RBF). The energy balance does not separate the pairs, but the moment residual does: the mean $e_M$ is $7.4\times10^{-2}$ for CRM against $10^{-15}$ for the others. This is one mesh and one window: a comparison, not convergence.
* **Manuscript.** The text is in `tex/work_conservation_section.tex` and `tex/appendix_interface_work.tex`; the tables come from `analysis/work_conservation_analysis.py`.

Reference: H. Wendland, *Scattered Data Approximation*, Cambridge Univ. Press, 2005.
