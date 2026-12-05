# Finite rotations for the Reissner–Mindlin plate: design note (studies/TODO.md §2.1)

## 1. Present formulation (`rotation_model: small`, the default, unchanged)

`solid/utils/reissner_mindlin_model.py`, mixed P2 space $(\mathbf u_0, w, \boldsymbol\theta)$:

* **Kinematic variables.**
  * In-plane mid-surface displacement $\mathbf u_0=(u_x,u_y)$.
  * Transverse displacement $w$.
  * Two rotation unknowns $\boldsymbol\theta=(\theta_x,\theta_y)$.
* **Rotation convention** (paper Eq. 16).
  * Through-thickness displacement $\mathbf u(z)=\mathbf u_0-z\boldsymbol\theta$.
  * Linearised director $\mathbf d\approx(-\theta_x,-\theta_y,1)$.
  * There is no drilling rotation.
* **Membrane strain.** Green–Lagrange $E=\tfrac12(\nabla\mathbf u_0+\nabla\mathbf u_0^T+\nabla\mathbf u_0^T\nabla\mathbf u_0+\nabla w\otimes\nabla w)$, with the in-plane quadratic term switchable.
* **Curvature.** $\kappa=\operatorname{sym}\nabla\boldsymbol\theta$, linear.
* **Shear.** $\gamma=\nabla w-\boldsymbol\theta$, linear.
* **Rotary inertia.** $\rho h^3/12\,\ddot{\boldsymbol\theta}\cdot\delta\boldsymbol\theta$.

This is a moderate-rotation (von Kármán-type) plate. A rigid rotation of the whole plate by angle $\alpha$ about an in-plane axis gives a spurious shear strain of order $\alpha$. The patch test measures $|\gamma|_{\rm rms}=2.1\times10^{-2}$ at 0.5 rad and $2.9$ at 3 rad (`results/verify/patch.csv`).

* **Tangent.** UFL `derivative` of the generalized-α residual, so it is exact for this residual.
* **Nonlinear solve** (`solid/structural_solver.py` `_solve_newton_step`).
  * Newton with Armijo backtracking and Levenberg–Marquardt regularisation on failure.
  * Adaptive load bisection (`force_ramp_iters`, `newton_max_load_subdivisions`).
  * MUMPS linear solves.

## 2. Chosen finite-rotation formulation (`rotation_model: finite`)

Geometrically exact director plate (Simo–Fox type), total-Lagrangian.

* **Reference-to-current map.**
  * Mid-surface: $\boldsymbol\varphi(\mathbf X)=\mathbf X+(u_x,u_y,w)$, with $\mathbf X=(x,y,0)$.
  * Deformation gradient $F=\nabla\boldsymbol\varphi\in\mathbb R^{3\times2}$.
* **Director: exponential map of an in-plane rotation vector.**
  $$\boldsymbol\omega(\boldsymbol\theta)=(\theta_y,-\theta_x,0),\qquad
  \mathbf d=\exp(\widehat{\boldsymbol\omega})\,\mathbf e_3=\cos\phi\,\mathbf e_3+\tfrac{\sin\phi}{\phi}\,\boldsymbol\omega\times\mathbf e_3
  =\Bigl(-\tfrac{\sin\phi}{\phi}\theta_x,\;-\tfrac{\sin\phi}{\phi}\theta_y,\;\cos\phi\Bigr),\quad\phi=|\boldsymbol\theta|.$$
  * The sign convention keeps the unknowns of the small model: at first order $\mathbf d=(-\theta_x,-\theta_y,1)$.
  * For bending in the span–normal plane, $\theta_y$ is exactly the rotation angle about $x$.
* **Strains** (zero in the flat reference configuration):
  $$E=\tfrac12(F^TF-I),\qquad \kappa=-\tfrac12(F^T\nabla\mathbf d+\nabla\mathbf d^TF),\qquad \boldsymbol\gamma=F^T\mathbf d.$$
  At first order they are exactly the small-model strains. All three are invariant under a superposed rigid rotation ($F\to QF$, $\mathbf d\to Q\mathbf d$).
* **Constitutive law.** The same resultants as the small model, $N(E)$, $M(\kappa)$, $Q=\kappa_sGh\,\boldsymbol\gamma$ (St. Venant–Kirchhoff in the plate strains). Strain energy $\Psi=\tfrac12N:E+\tfrac12M:\kappa+\tfrac12Q\cdot\boldsymbol\gamma$.
* **Residual** (`internal_work_components`). The virtual strains are derived explicitly:
  $\delta E=\operatorname{sym}(F^T\nabla\delta\mathbf u)$,
  $\delta\boldsymbol\gamma=\nabla\delta\mathbf u^T\mathbf d+F^TJ\delta\boldsymbol\theta$,
  $\delta\kappa=-\tfrac12(\nabla\delta\mathbf u^T\nabla\mathbf d+F^T\nabla(J\delta\boldsymbol\theta)+\nabla(J\delta\boldsymbol\theta)^TF+\nabla\mathbf d^T\nabla\delta\mathbf u)$,
  where $J=\partial\mathbf d/\partial\boldsymbol\theta$. The residual is $\int N:\delta E+M:\delta\kappa+Q\cdot\delta\boldsymbol\gamma$, evaluated at $q_{n+1-\alpha_f}$ like the small model.
* **Consistent tangent.** UFL Gateaux derivative of that residual, so it is exact including the geometric terms. `newton` verifies it with a Taylor test.
* **Rotary inertia** (`rotary_inertia: director`, the default for finite).
  * Inertial virtual work $\rho h^3/12\,\ddot{\mathbf d}\cdot\delta\mathbf d$, with $\ddot{\mathbf d}=J\ddot{\boldsymbol\theta}+\partial_{\boldsymbol\theta}(J\dot{\boldsymbol\theta})\dot{\boldsymbol\theta}$ and $\delta\mathbf d=J\delta\boldsymbol\theta$.
  * It is evaluated with the generalized-α stage quantities ($\boldsymbol\theta_{n+1-\alpha_f}$, $\dot{\boldsymbol\theta}_{n+1-\alpha_f}$, $\ddot{\boldsymbol\theta}_{n+1-\alpha_m}$).
  * Kinetic energy: $\tfrac12\int\rho h|\dot{\mathbf u}|^2+\rho h^3/12\,|J\dot{\boldsymbol\theta}|^2$.
* **Small-angle safety.** $\sin\phi/\phi$ and $\cos\phi$ are written in $x=\phi^2$, with a Taylor series below $x=10^{-2}$ (truncation below $10^{-13}$). $J$ and the second variation come from UFL differentiation of the same expression (`finite_rotation.ufl_director_derivatives`), so they are consistent with $\mathbf d$ in both branches (unit tests).
* **Quadrature.** Degree 6 for the finite model; the director is transcendental. The spatial MMS confirms the P2 orders are retained.

## 3. Interpolation and update of rotations

* **Interpolation.** $\boldsymbol\theta$ is a total-Lagrangian P2 field, interpolated like the other unknowns. The director is evaluated pointwise from the interpolated $\boldsymbol\theta$ by the exponential map, so it is exactly unit at every quadrature point. No rotation matrices or directors are averaged, and no re-normalisation is needed.
* **Update.** Newton updates $\boldsymbol\theta$ additively. This is exact in the total-Lagrangian parametrisation: there is no incremental rotation composition to accumulate error.
* **Range.** The map is one-to-one for $|\boldsymbol\theta|<\pi$ (the director is not anti-parallel to $\mathbf e_3$), which covers any plate deformation short of folding the director over.
* **Drilling.** It is not a degree of freedom: a two-parameter director. In-plane rigid rotations are carried by $\mathbf u_0$ exactly.
* **Objectivity.**
  * A uniform rigid rotation is represented exactly (constant $\boldsymbol\theta$, affine $\mathbf u$), so the strains vanish to round-off. This is the patch test.
  * For a rigid rotation superposed on a non-uniform state, the rotated rotation-vector field is a nonlinear function of the original one. Its P2 interpolant is not the rotation of the interpolant (the Crisfield–Jelenić issue of total-Lagrangian rotation interpolation).
  * Energy invariance therefore holds to interpolation accuracy and converges under refinement. It is measured in `results/verify/objectivity_energy.csv`. The body-frame response of a rotated cantilever problem is measured in `objectivity_body_frame.csv`.
* **Damping.** Rayleigh damping uses the reference mass and stiffness in both models, so it is velocity-linear but not objective under finite rigid rotation. The verification runs undamped. The production plates are clamped, so they have no rigid rotation.

## 4. Coupling paths

* **Fluid geometry.** It is the mid-surface displacement $(u_x,u_y,w)$ at the leading/trailing-edge stations (CRM edge average, RBF or P2 trace). This is the exact updated configuration for any rotation; no small-rotation director reconstruction is used anywhere in the coupling.
* **Loads.** They act on material points through reference-configuration weights: Lagrangian dead point loads on the plate trace. The interface work $W_s=\mathbf f\cdot\Delta\mathbf q$ is exact for any displacement amplitude, so the interface-work analysis is unchanged.
* **Finite rigid motions.** Proposition 1 of the work-conservation appendix extends verbatim: $(Q-I)\mathbf X$ is affine.
* **Deformed-configuration moment balance.** Measured by `operator_verification.py` (modes `frot_*`, `f_roll`; column `e_M_deformed`).

## 5. Switch and metadata

* **Solid keys.** `rotation_model: small | finite` (default `small`) and `rotary_inertia: linear | director` (default by model).
* **Recorded in:**
  * the solid force-transfer diagnostic;
  * the coupler's `coupling_run_metadata.json` (`rotation_model`, `rotary_inertia`);
  * the solver log line `Plate rotation model: …`.
* **Production default.** It stays `small` until the gate of §2.3 passes and you decide (see `README.md`).

**Restart.** The solver has no restart path.

## 6. Verification results (TODO §2.3; `./run.sh verify all`, `tables/finite_rotation_gate.md`)

| test | result |
|---|---|
| rigid rotation patch, axes x, y, z and skew, 0.5–3 rad | strains ≤ 1.2e-13, energy/(Eh) ≤ 1.8e-27, internal force/(Eh) ≤ 1.2e-14; the small model gives γ_rms 2.1e-2 (0.5 rad) to 2.9 (3 rad) |
| energy under a superposed 1 rad rotation | 9.4e-6, 6.4e-7, 4.1e-8, 2.6e-9 (n = 4…32, order 3.9–4.0); small model 277 % at every n |
| body-frame response, rotated cantilever (0.8 rad skew rotation + 0.99 rad bending) | tip 4.6e-7, 4.9e-8, 4.5e-9; director 4.9e-7, 4.6e-8, 4.1e-9 (ny = 16, 32, 64) |
| roll-up to a full circle (end moment 2πEI/L, Sze et al. 2004) | tip-position error/L 2.7e-1, 3.0e-2, 1.8e-3 (ny = 12, 24, 48; order 3.2, 4.1); small model 0.92 |
| end-shear cantilever, PL²/EI = 4 (Sze et al. 2004) vs elastica w 6.6996, u −3.2894, rot 1.1212 | ny = 40: w 6.6991, u −3.2887, rot 1.1211 (errors 8e-5, 2e-4); ny = 80: 6.7001, −3.2896 (7e-5, the elastica/shear-deformability floor); small model w error 14 %, u error 73 % |
| spatial MMS, rotations to 1.32 rad, n = 4…32, from rest in 4 load steps | L2 orders u 3.08, w 3.18, θ 3.17; H1 orders w 2.00, θ 2.00 |
| temporal MMS, director inertia, ρ∞ = 0.9, rotations to 1.4 rad | orders w 2.01, θ 2.00 at the finest dt; u reaches 2.04 only for dt ≤ 1.25e-3 (the stiff membrane mode is unresolved at larger dt) |
| tangent Taylor test | second-order remainder slopes 2.000–2.009 |
| Newton, last MMS increment (0.3 rad), no line search | 9.3e1 → 4.1e2 → 4.7e1 → 1.1e1 → 9.7e-1 → 1.9e-2 → 1.2e-5 → 1.1e-11 (quadratic) |
| transfer/work, finite rigid rotations and roll (`operator_verification.py`) | rigid 0.5 rad about x, y, z: e_W ≤ 7e-15 and deformed-frame e_M ≤ 1.2e-14 for mc_crm, mc_crm_mixed, line_mccrm, rbf (CRM: e_W up to 0.25, e_M ≈ 0.1); 1 rad roll: e_W 2e-7…2e-2, O(h²), e_M 4.7e-4 (line_mccrm) vs 9.4e-2 (CRM) |
| coupled smoke (line_mccrm + trace) small vs finite | smoke: tip w 2.318e-4 vs 2.320e-4 m, cumulative defect 3.7e-5 both; flexible (E = 3e7): tip w 7.984e-2 vs 7.979e-2 m, tip rotation 0.128 rad, defect 1.0e-4 both |

**Notes from the verification.**
* **MMS design.** A manufactured state with a compressive in-plane perturbation (membrane strain −6 %, ~100× the plate buckling load) is an unstable equilibrium: the tangent at the exact state has a negative eigenvalue for λ ≥ 0.2, and Newton cannot reach it from rest. The verification state is an exact inextensional roll plus tensile/twist/shear perturbations. Its tangent is positive definite along the whole load path.
* **Body-frame test.** The rotated problem must start from the rigidly rotated flat plate. Starting from the flat plate with only the root rotated is a kinked state, from which Newton reached another branch.
* **Coupled cases.** They reach only 0.13 rad. At that level finite and small agree to 0.06 % in tip deflection, as expected. A coupled case in the finite-rotation range (> 0.5 rad) has not been run; the offline operator test covers transfer at 0.5–1 rad.

**References.**
* Simo & Fox (1989), CMAME 72:267.
* Crisfield & Jelenić (1999), Proc. R. Soc. A 455:1125.
* Sze, Liu & Lo (2004), Finite Elem. Anal. Des. 40:1551.
