# VarFlExI code verification by the method of manufactured solutions

`verification/mms_2` verifies the partitioned FSI solver — FEniCS
Reissner–Mindlin plate, FLOWUnsteady lifting-line VLM + rVPM fluid, and the
CRM / MC-CRM / RBF interface transfer — by the method of manufactured solutions
(MMS). Each study runs the production code paths on a manufactured problem
whose exact solution is known in closed form. It measures errors against that
solution under systematic refinement and reports observed orders of
convergence.

```bash
verification/mms_2/run_pipeline.sh all                 # everything (about 3 h on 12 cores; coupled r=8 is ~30 min per variant)
verification/mms_2/run_pipeline.sh selftest            # analytic identities + Julia/Python agreement
verification/mms_2/run_pipeline.sh structural          # plate: scalar gen-alpha, spatial, temporal
verification/mms_2/run_pipeline.sh transfer            # CRM / MC-CRM / RBF force and displacement maps
verification/mms_2/run_pipeline.sh vpm                 # free-space rVPM Eulerian field
verification/mms_2/run_pipeline.sh coupled --levels 1,2,4 --variants two_way,prescribed_structure,bc_without_surface_velocity
verification/mms_2/run_pipeline.sh report              # results/MMS_REPORT.md
```

Every study writes CSV tables (errors and pairwise observed orders), PNG/PDF
convergence plots with reference slopes, and a JSON summary under
`results/<study>/`. `report` collects them into `results/MMS_REPORT.md`, which
gives the verdict for every quantity. The coupled study also keeps every
case's configs, logs, raw fluid/solid MMS histories and `case_errors.json`.

The paper's MMS (Sec. 6-7, Tables 7-12, Fig. 5) is run from `studies/mms`
(`studies/mms/run.sh`), which uses this code with `studies/mms/mms_config.yaml`:
the same manufactured fields, but geometry and material from
`studies/common/baseline` (paper Table 3) and results in `studies/mms/results`.
`config_dir` in an MMS config (relative to the repository root) selects the
production configs; every study reads it through `target.config_dir_of`.

## Files

| file | role |
|---|---|
| `mms_config.yaml` | manufactured fields, refinement paths, expected orders, documented MMS settings |
| `target.py` | the analytic manufactured solution and the continuum models of the production operators (Python) |
| `fluid_mms.jl` | the same target in Julia; the fluid hooks: particle seeding, rVPM stage source, VLM BC source, Eulerian reconstruction, diagnostics |
| `solid_source.py` | exact plate target in UFL, independent weak-form source, continuum aerodynamic load, error norms |
| `study_structural.py` | standalone plate studies |
| `study_transfer.py` | standalone transfer-operator studies |
| `study_vpm.py`, `study_vpm.jl` | standalone free-space rVPM study |
| `coupled.py` | coupled case generation, three-process launch (as `run.sh`), error extraction, orders, plots |
| `convergence.py` | observed orders, verdicts, tables, plots |
| `run_mms.py`, `run_pipeline.sh` | entry points |

The production solvers carry only opt-in hooks. These are active only with
`--mms-manifest`: `solid/structural_solver.py` (`_setup_mms`, `_mms_*`) and
`fluid/src/{cli,setup,execute,runtime_callback}.jl`. `fluid/src/mms_rk3.jl` is
the stage-source RK3 adapter; it also holds the `production_zeta_fmm_compat!`
used by production CoreSpreading.

## Why the first attempts failed and what changed

* `verification/mms` manufactured per-particle Lagrangian trajectories and
  built each source from the discrete operator applied to the target. The
  structural error and the VLM circulation error were therefore zero by
  construction. The aerodynamic reference force was computed from target
  quantities only, and the particle "refinement" changed the target at every
  level. No coupled level could run in any case: the YAML writer, a
  `nothing`-returning wake monitor, an n_span mismatch, always-on trailing-wake
  shedding and an off-by-one MMS clock each blocked it.
* The previous `mms_2` defined a continuum vorticity target but never applied
  it. Its fluid and coupled modes exited with status 2. Its target was 99.7%
  uniform-freestream advection and overlapped the wing. No particles carried
  the target vorticity. Its reconstruction called a `zeta_fmm` that crashes
  with the installed FastMultipole, and its grid rule always exceeded its own
  memory cap.
* The production generalized-α pair then in `config/solid_params.yaml`
  (α_m = 0.5789, α_f = 0.5263 as old-state weights, with γ = ½ + α_m − α_f) had
  a spurious root −α_m/(1−α_m) = −1.375. The scheme was unconditionally
  unstable, which made every earlier structural "convergence" result
  meaningless. This is now fixed (Findings, "fixed" list).

## The manufactured problem

All fields are closed form (`target.py`). Nothing uses a discrete operator of
the solver.

* **Plate**: `q* = Φ(x,y) S(t)`, `S = 1 − cos Ωt`. This is a pure twist about
  the bound-vortex line `x = c/4`: `w* = −(x − c/4) θ₀ (y/b)² S`, an in-plane
  `u*`, and `θ* = ∇w* + ε ψ` (non-zero transverse shear). All fields vanish
  with their span derivative at the clamped root. The twist keeps the fluid's
  bound vortex straight and fixed. A curved line vortex has a logarithmically
  divergent self-induction and therefore no convergent lifting-line limit.
* **Bound circulation**: `Γ*(y,t) = G₀(1 + a sin(Ω_g t + φ)) sin²(πy/b)(1 + βy/b)`.
  It vanishes with its slope at both wing ends.
* **Free vorticity**: a compact analytic vortex ring `ω* = ∇ρ × m(t)` with
  `u_ω* = curl(m × ∇φ)` and `∇²φ = ρ`. Here `ρ = ρ₀(1 − r²/R²)⁴` about a centre
  that moves with the freestream. `u_ω*` is the exact decaying Biot–Savart
  velocity of `ω*`, with a dipole far field, so the ring also induces velocity
  on the wing (and vice versa through the static particles).

### Continuum models of the production operators (the "PDE" being verified)

* **Plate**: the documented Reissner–Mindlin model with Green–Lagrange
  membrane strain and Rayleigh damping on the reference stiffness. The source
  is the weak residual of that model at `q*`, transcribed independently of
  `ReissnerMindlinModel`, minus the continuum aerodynamic load. The weak form
  automatically contains the free-edge tractions of `q*`.
* **Lifting line** (one chordwise panel, wake-coupled, finite "staple"
  horseshoes). In the spanwise continuum limit the bound line carries `Γ(y)`
  and the legs form a chordwise sheet of density `−∂Γ/∂y`. The control-point
  condition contains a principal-value integral, evaluated by singularity
  subtraction and checked against QUADPACK QAWC. The manufactured BC residual
  `r*` (with the surface velocity) is injected into FLOWUnsteady's
  `_extraVinf2` as `−r* n̂`.
* **Force law** (production: Kutta–Joukowski on the bound segment, plus the
  unsteady term `s·(−ρ ∂Γ/∂t A n)` selected by the fluid key
  `unsteady_force_model`: s = 0 for `none`, the production default; −1 for
  `bernoulli`; +1 for `flowunsteady_legacy`): the continuum line load
  `f*(y,t)`. Panel resultants are `∫ f* dy`.
* **Transfer**: CRM implies a uniform chordwise pressure `f*/c`. MC-CRM and RBF
  imply a line load on the bound vortex `x = c/4`, where the lifting-line force
  acts (fluid `eta_force`).
* **rVPM**: FLOWVPM's reformulated VPM (f = 0, g = 1/5, transposed
  stretching) with Gaussian-erf kernel and low-storage RK3. Positions carry no
  source. The full-state sources are
  `dΓ_p/dt ← + V_p [s_ω + 3 Z* ω*]` and `dσ_p/dt ← + σ_p Z*`, where
  `s_ω = ∂_t ω* + (u*·∇)ω* − (∇u*)ᵀω*` and `Z* = (f+g)/(1+3f) ω*·(∇u*)ω*/|ω*|²`.
  These make `Γ_p = V_p ω*(x_p)` and `σ_p = σ₀` exact solutions of the particle
  system. The `3Z*ω*` term is required for rVPM: without it the error plateaus
  at about 9%. `u*` includes the continuum limit of FLOWUnsteady's static
  surface particles (one Gaussian blob per segment midpoint, same core size).
* **Eulerian reconstruction**: velocity through FLOWUnsteady's `Vvpm_on_Xs`
  (UJ_direct) and vorticity through FLOWVPM's `zeta_direct`, on fixed grids
  that are identical at every level.

## Studies, refinement paths, expected orders

| study | refined | measured | expected |
|---|---|---|---|
| structural spatial | mesh 4×16 → 32×128, static nonlinear | L2 / H1 of each field | 3 / 2 |
| structural temporal | dt, P2-exact target (zero spatial error) | L2 at final time | 2 |
| structural spatial, finite rotations | mesh 4×16 → 32×128, static, `rotation_model: finite`, rotations to 1.2 rad | L2 / H1 of each field | 3 / 2 |
| structural temporal, finite rotations | dt on a fixed 16×64 mesh, Ω = 4·10⁴ rad/s, undamped | successive-dt differences (and L2 vs q*) | 2 |
| coupled `two_way_finite` | as coupled, solid `rotation_model: finite`, rotations to 0.64 rad | as coupled | 1 |
| scalar gen-α | dt | relative error | 2 |
| transfer (force) | n_span, mesh | plate response to transferred vs continuum load | 2 |
| transfer (displacement) | n_span, mesh | LE/TE station displacement | 2 |
| rVPM spatial | σ ∝ h^0.75, so h/σ decreases | Eulerian u, ω vs particle spacing h | 1.5 (leading σ² smoothing term) |
| rVPM temporal | dt at fixed lattice | successive-dt differences | 3 (RK3) |
| coupled | n_span, mesh ∝ r; dt ∝ 1/r; h_particle ∝ r^−½ | solid, Γ, forces, geometry, CP wake velocity, Eulerian field | 1 |

The coupled expected order is 1. The coupling is explicit and staggered (the
fluid force of `t_n` is extrapolated to the structural stage
`t_n + (1 − α_f)dt`), and the fluid's surface velocity at the control points is
the backward difference `−(X^{n+1} − X^n)/dt`. Both are first order in dt.
Particle spacing is refined as `r^−½` so that the O(σ²) particle error also
scales as `1/r`. At the tested coupled levels the circulation, force, and edge
geometry errors can be steeper than first order while spatial and particle
errors dominate; the plate response to the lagged load shows the first-order
staggering effect.

The standalone spatial plate sequence uses
`Theta(y) = theta0 * (1 - cos(pi*y/(2b)))` in both spanwise fields. Its P2
projection errors approach L2 order 3 and H1 order 2; these are tabulated
separately from the nonlinear discrete-solution errors, whose L2 rates can be
superconvergent over the available meshes.

Variants:

* `two_way`: the full problem.
* `prescribed_structure`: the solid imposes `q*(t)` exactly, isolating fluid
  and transfer errors.
* `bc_without_surface_velocity`: negative control. The manufactured BC omits
  the kinematic surface velocity `u_kin` (the pre-F2 production behaviour).
  The fluid includes `u_kin`, so this variant must plateau; the finest two
  levels are near 1% in Γ. Before the fix it was the only variant that converged.

## Finite rotations

* **Why.** The small-rotation MMS (θ0 = 0.02 rad, `rotation_model: small`) verifies only the
  moderate-rotation plate. The geometrically exact plate has its own:
  * strain measures: E = (FᵀF − I)/2, κ = −(Fᵀ∇d + ∇dᵀF)/2, γ = Fᵀd;
  * director d(θ);
  * director rotary inertia.
  These terms vanish, or are invisible, at θ0 = 0.02. `structural.finite` and the coupled variant
  `two_way_finite` verify them at rotations of order 1 rad.
* **Target** (`finite_twist`, `finite_twist_cosine`). Chord sections rotate rigidly by
  φ = θ0 Z(y/b) S(t) about x_bv:
  * u = (x − x_bv)(cos φ − 1) + a_u (x − x_bv) Z S, v = 0, w = −(x − x_bv) sin φ.
  * u and w stay linear in x, so the fluid's bound vortex stays straight, as in the small target.
  * θ puts the director on the unit normal of the deformed surface (θ = −(n_xy/n_z) atan(|n_xy|/n_z)/(|n_xy|/n_z)),
    plus ε_s ψ S, so that the transverse shear is small but nonzero.
  * The target is not separable in time, so `solid_source.py` differentiates it with respect to a UFL
    time variable. The gradients inside θ are written analytically, because UFL's `diff` does not
    pass through `grad`.
  * `target.py` and `fluid_mms.jl` carry the same u, w with their time derivatives.
* **Independent source.** `PlateMMS.internal_finite` is the UFL derivative of the strain energy
  ψ(E, κ, γ) with respect to (∇u, ∇w, θ, ∇θ). Production writes δE, δκ, δγ by hand.
  * The director is built by the Rodrigues formula with its own series.
  * The rotary inertia uses the exact ∂²d(θ*(t))/∂t² (production: J a + H[v, v] at the generalized-α stage).
  * At the exact state, both agree with the production forms to round-off (1e-15).
* **Term visibility.** A defect is only detectable where its term is a visible part of the source.
  `PlateMMS.term_visibility` reports:
  * |s − s_small|/|s| per block: the part of the source that only the finite terms produce;
  * the rotary and director-specific inertia shares of the θ block.

  These go to `structural_summary.json`, `coupled/two_way_finite/term_visibility.json` and the report.
  * At the paper frequency (Ω = 40 rad/s), the rotary inertia is 1.5e-7 of the θ source. This is true
    for the small model too.
  * The finite temporal study therefore uses Ω = 4·10⁴ rad/s without Rayleigh damping. The rotary
    inertia is then ~15 % of the θ source, and its director-specific part ~0.4 %.
  * The damping operator is linear, the same in both models, and verified by the small-model
    temporal study.
* **Spatial error in the temporal study.** The finite target is not P2-exact. The temporal study
  therefore also reports successive-dt differences on its fixed mesh, in which the spatial error
  cancels.

## Settings that differ from production (and why)

| setting | MMS | production | reason |
|---|---|---|---|
| solid α_m, α_f | production (ρ∞ = 0.9: 0.4211, 0.4737) | same | none (before the F1 fix the MMS had to use 0.5/0.5 because the production pair was unstable) |
| particles_per_step | 0 | 3 | the free vorticity is manufactured and seeded, not shed |
| pruning | off | on | it would delete manufactured particles |
| `vpm_relaxation` | none | corrected Pedrizzetti (every step) | a fixed-fraction projection each step is O(1) per step and does not converge |
| `vpm_UJ` | UJ_direct | UJ_fmm (rtol 1e-3) | the FMM error floor (about 1%) and autotune side effects would mask orders |
| VLM kernel regularization | off | off (`regularize_vlm: false`; it used to be forced on by `vlm_patch.jl`) | the fixed dimensional offset has no continuum limit; its relative effect on Γ grows about n_span² (2e-4 at n_span = 64), which capped the t = 0 order at 1.4 |
| VLM Γ relaxation (`relaxation`) | off (−1) | 0.7 | a low-pass filter on Γ (lag, O(dt) error); production needs it for stability of the shed wake, which the MMS does not shed |
| force_ramp_iters | 1 | 10 | continuation stages are unnecessary on the manufactured path |
| force/geom relax | 1 | 1 | unchanged |
| t = 0 circulation | re-solved with the wake-coupled operator and BC source | FLOWUnsteady's first solve uses semi-infinite legs and no extraVinf | consistent initial data |
| unsteady-force start | Γ_prev = Γ_h(0) − dt ∂_tΓ*(0) | Γ_prev = Γ_h(0) (no impulse) | consistent initial data |
| initial solid state | q*(0), q̇*(0), q̈*(0) | 0 | exact initial data |

The kinematic-velocity handling, the geometry update, the transfer operators
and their DOF maps, the force law, the load time level and the staggering are
all run as in production. That is how the defects below became visible.

## Findings (production defects the MMS detected)

These are measured by the studies; see `results/MMS_REPORT.md`. Items 1–4 and
8–9 were fixed after they were found (`review/CHANGES_AND_FIXES.md`), and the
studies were rerun on the fixed code.

Fixed:

1. **Generalized-α instability** (F1). The production α pair diverged: in the
   scalar check the error grew to about 1e13 at dt = 6.25e-3, and in the plate
   temporal study Newton failed. After the fix (`γ = ½ − α_m + α_f`,
   `β = ¼(1 − α_m + α_f)²`, weights from ρ∞), the production pair gives order
   2.00 in the scalar check and in the plate temporal study.
2. **Interface DOF map** (F9). Collapsed w-space indices were used on the
   mixed-space DOF lists, so three tip leading-edge nodes were read and written
   at the wrong DOFs; CRM LE displacement transfer converged at order 1.5.
   With the coordinate-matched map it converges at 2.0 (the legacy map is
   still evaluated as a diagnostic and still gives 1.5).
3. **Vkin = 0 at the control points** (F2). FLOWUnsteady's previous geometry
   was snapshotted after the geometry update, so the surface velocity never
   entered the no-penetration condition. `two_way` and `prescribed_structure`
   plateaued at about 3 % in Γ, and only `bc_without_surface_velocity`
   converged. With the geometry applied after the snapshot, `two_way` and
   `prescribed_structure` converge (Γ and force order 2.1 at the finest pair)
   and `bc_without_surface_velocity` plateaus.
4. **Half-panel node shift** (F13). VLM nodes received the displacement of the
   adjacent panel centre (`e_edge_geometry` order 1). With linear
   station-to-node interpolation the edge geometry converges at order 2.0 with
   the structure prescribed and 1.6 in `two_way`.
8. **Γ under-relaxation start-up**. The relaxed circulation (0.35) lagged at
   start-up and the then-included unsteady force differentiated it, giving an
   O(1) non-convergent force spike. The unsteady force is now off by default
   (F10) and the MMS runs without Γ relaxation; the full-window force maximum
   converges at order 2.0.
9. **Fixed VLM core radius**. `vlm_patch.jl` always added core_rad = 1e-9 m².
   It now follows `regularize_vlm` (default false).

Open (properties of the chosen operators or schemes):

5. **MC-CRM chordwise load**. The optimiser's chord distribution has no
   consistent limit, so the plate-response error plateaus at about 1e-3.
6. **RBF with a fixed radius**. Force transfer degrades from order 2 to order
   1. Displacement transfer stops converging once the station spacing falls
   below `rbf_radius`.
7. **Explicit staggering**. The coupled scheme is first order in time by
   design; the observed coupled orders (1.4–2) are above that because the
   spatial errors dominate at these levels.

## Notes and limits

* The rVPM spatial study starts pre-asymptotic. Observed orders rise
  monotonically (1.19, 1.50, 1.72, 1.85 for u) and reach the order-2 tolerance
  on the finest pair. Direct summation limits it to about 3×10⁴ particles.
* Membrane (in-plane) temporal errors are noisy (pairwise orders 2.49, 0.43,
  1.79 with ρ∞ = 0.9): the stiff membrane modes (about 7×10³ rad/s, ω·dt ≫ 1)
  are only weakly damped. w and θ show clean order 2.00.
* The coupled study was rerun on levels r = 1, 2, 4 (r = 8 takes about 30 min
  per variant and was not rerun after the fixes).
* Shedding and pruning are excluded from the coupled MMS. With a manufactured
  free-vorticity field the wake is not shed, so those code paths are not
  verified here.
* Coupled errors are evaluated at one common time `t_c = t_f − dt₀`, which is
  a fluid callback at every level (the fluid's last callback is at `t_f − dt_r`).
  Time maxima use `max_t ‖e(t)‖ / max_t ‖exact(t)‖`, because instantaneous
  relative errors are ill-conditioned while `q* ∝ 1 − cos Ωt ≈ 0`. The force
  maximum is also reported after the start-up window.
* `e_grid_u_total` is normalised by the induced velocity, not by the
  freestream-dominated total.
