> **Superseded in part (Nov 2026):** see `review/CORRECTIONS_REPORT.md`. Files referred to here under `scripts/`, `notebooks/`, `coupling.py`, `fluid/fluid_validation_span_heave_viscous.jl` and `solid/elastodynamics_reisner_span*.py` were moved into `studies/` or removed.

# Heathcote heave validation path: changes, evidence and verification

Scope: the Heathcote, Wang & Gursul (2008) heave validation path only.

| File | Role |
|---|---|
| `fluid/fluid_validation_span_heave_viscous.jl` | rVPM/VLM fluid driver |
| `solid/elastodynamics_reisner_span_for_validation.py` | Reissner-Mindlin plate, root heave BC |
| `coupling.py` | socket relay |
| `notebooks/validation_plots.ipynb` | figures |
| `scripts/validation/kG.py` | kG sweep launcher |

The production path (`fluid/src`, `solid/structural_solver.py`, `coupling/`, `config/`) was not touched. The only shared file used is `fluid/src/kinematic_hook.jl`, which is included, not edited. F-numbers refer to `review/AUDIT_FINDINGS.md`. Nothing has been committed.

Scratch evidence: `/tmp/claude-1000/-home-dysco-FLOWUnsteady-VarFLEXI-rVPM-Fenics/a38e28a3-8956-48ff-841f-9f508d73fe3a/scratchpad/validation_runs/` (stub runs, solid checks, coupled smoke run) and `.../scratchpad/nbedit/` (notebook test).

---

## 0. The phase offset in the tip-displacement plot: what it is and what fixes it

The Fig. 4 comparison is at kG = 1.82 (f = 1.738 Hz, T = 0.5754 s). The plotted run used dt = 0.005 s, so omega*dt = 3.13 deg. Phase convention: lag = how many degrees the tip peaks after the root.

| | Experiment (Heathcote Fig. 4 CSV, harmonic fit) | VarFlExI as plotted | Visible gap |
|---|---|---|---|
| Flexible tip | R = 1.643, lag +26.1 deg | R = 1.637, peaks 22.8 deg early vs. the t/T clock | **48.9 deg** |
| Inflexible tip | R = 1.130, lag +4.9 deg | R = 1.061, peaks 22.4 deg early | **27.3 deg** |

### Part 1: 22.4 deg, a plotting artefact (F21, plus F55)

The notebook window started at t_end - 2T and set t/T = 0 at its first sample. Heathcote's t/T = 0 is root top-dead-centre (TDC). With t_end = 15 s, the first sample (13.850 s) is 22.4 deg past the root TDC, so the simulated root peaks at t/T = 0.938 instead of 0. Both tips inherit this shift.

The 22.4 deg is made of +25.5 deg from the window start and -3.1 deg from F55 (root BC imposed one step late).

The synthetic test reproduces exactly 22.40 deg from kG = 1.82, dt = 0.005 and t_end = 15 (section 7).

**Fixed by:**
- the notebook TDC re-referencing (section 7), which removes all of it;
- F55 (section 6.1), which removes the 3.1 deg BC lag at its source.

### Part 2: about 26.5 deg flexible / 4.9 deg inflexible, missing physics

The simulated tip-root lag was -0.4 deg (flexible) and 0.0 deg (inflexible), i.e. essentially zero. The model plate behaved as if it were in vacuo:

1. **F2: the fluid never saw the plunge velocity.** The callback moved the wing before FLOWUnsteady took its "previous geometry" snapshot, so Vkin = 0. The circulation therefore had no plunge-induced angle of attack and there was no aerodynamic damping. The loads were about 0.03 N instead of O(1 N).
2. **No added mass.** The water entrained with the plate, rho*pi*c^2/4 = 7.84 kg per metre of span, is 7-70 times the plate mass. It lowers the first wet bending frequency, here from 7.84 Hz to 2.74 Hz for the flexible plate.
3. **Plate properties tuned in vacuo.** E = 2.6e10 / about 3.1e9 at rho = 1100 kg/m^3 were tuned so that an in-vacuo plate reproduces the measured amplitude ratio.

The tip lag in water comes from the circulatory damping (proportional to the heave velocity) acting on a plate whose wet frequency is near the forcing frequency. With the fluid unable to see the motion, the only possible lag was zero.

**Fixed by** these changes, which must be used together (section 8 explains why):
- F2 (deferred geometry, Vkin != 0);
- the implicit added mass in the solid;
- physical plate presets;
- F10 (no reversed-sign Funs);
- N1 (correct shedding);
- F4 (force at the bound vortex);
- all temporal filters at 1.

The modal model in the design study (fix_heathcote.md section 3) predicts what remains after these changes:
- flexible tip lag 24.1 deg with no relaxation and R = 1.90, against the experiment's 26.1 deg;
- residual gap about 2 deg (2-D strip) to 13 deg (3-D factor kappa = 0.7).

The remaining uncertainty comes from:
- the 3-D added-mass and lift reduction at AR = 3 (SOLID_ADDED_MASS_FACTOR is 2-D strip theory);
- the single chordwise VLM panel (about 14 deg of lift-phase error at k = 0.3 in the F2 prototype, fix_vkin.md B);
- the residual vlm_rlx lag (section 3.5);
- the backward-difference Vkin, which lags by omega*dt/2 = 1.6 deg;
- the approximate plate properties (section 6.6).

**Not yet demonstrated:** the full coupled 15 s run (hours) was not run here. Section 9 gives the exact commands to produce the new plots.

### Budget table

| Source | Effect on the plotted gap (old run) | Fixed by | Status |
|---|---|---|---|
| F21 window start not at root TDC | -25.5 deg (both plates) | notebook cell 25 | fixed, verified on synthetic data |
| F55 root BC at t_n | +3.1 deg (both plates; inside the 22.4) | solid :1477-1480 | fixed |
| F2 Vkin = 0 | the missing ~26 deg (flexible) / ~5 deg (inflexible) | fluid deferred geometry | fixed, Vkin verified exactly |
| No added mass, tuned plate | (same) | solid `ma_form` + plate presets | fixed, eigenvalue verified |
| Filters 0.2 / 0.8 / 0.8 / vlm_rlx 0.35 | about 0 then (loads were about 0); about 5 deg and 11% amplitude once loads are physical | defaults 1 / 1 / 1 / 0.7 | fixed; vlm_rlx 0.7 kept because -1 diverges (1.3 deg lag, section 3.5) |
| F10 Funs reversed sign | 0 in the plotted version; 45-100 deg in HEAD | `FLUID_UNSTEADY_FORCE_MODEL=none` | fixed |
| N1 double trailing shedding | wake lag / Kelvin missing | shedcrit 1e-10 | fixed (161 particles/step = 81 + 80 verified) |
| Rayleigh / generalized-alpha dissipation | < 0.5 deg | unchanged | n/a |

---

## 1. F2: structural geometry reaches the no-penetration condition (fluid)

**Original.** `apply_from_message!` (old :720-766) applied the received geometry immediately at the end of the runtime callback (old :925). FLOWUnsteady's next `nextstep_kinematic` then snapshotted the already-moved wing as "previous", so `Vkin = -(X_cur - X_prev)/dt = 0`. Shedding also saw no trailing-edge motion.

**Evidence.** vkin_test.jl gives Vkin = [0, 0, 0] after a 1 mm move. The stub run below shows that only the KJ Vtran saw the motion.

**Change.**
- `include("src/kinematic_hook.jl")` (:11-13).
- `apply_from_message!(...; defer=(defer_geometry && !first_step))` stores the geometry in `pending_geometry[]` (:853-866, :916-924). `apply_pending_geometry!()` applies it from the hook, which is registered after the initial (immediate) geometry: `register_kinematic_hook!(vehicle, apply_pending_geometry!)` (:952).
- Switch: `FLUID_DEFER_GEOMETRY` (default 1; 0 = legacy).
- F26: root/tip z are recorded at the start of the callback, at time T, from the geometry used in that solve: the 3/4-chord point of the y = 0 and y = b chord lines (:970-983). Time, thrust and Ct are now pushed once per step, so `thrust_coefficient_history.csv` is written; the old hcat threw DimensionMismatch.
- New diagnostics columns: `vkinZ_mid, zCP_mid, vkinZ_tip, zCP_tip`.

**Verification** (`validation_runs/stub/rlxoff`, the real driver against a stub solid with rigid prescribed heave; columns of `fluid/fluid_val_2_fluid_diagnostics.csv`):

| step | z_CP (m) | Vkin_z (m/s) | -(dz)/dt |
|---|---|---|---|
| 2 | 3.2556e-6 | -6.5112e-4 | -6.5112e-4 |
| 3 | 1.2962e-5 | -1.9412e-3 | -1.9412e-3 |

All steps checked agree to round-off (section 3.5 run).

**Also fixed.** `ensure_gamma!` was called (old :291) before its definition (old :538), so the committed driver could not start (UndefVarError). It is now defined before first use (:313).

## 2. N1: shedding criterion (fluid :171-180)

**Original.** `unsteady_shedcrit = 0.0`. FLOWUnsteady sheds trailing particles when crit <= 0 and spanwise/starting particles only when crit > 0. With 0.0 the post-solve call re-shed the trailing wake and never shed dGamma: no Kelvin wake, no Theodorsen/Wagner lag, and about 10% lift lost (fix_forces.md N1).

**Change.** `FLUID_UNSTEADY_SHEDCRIT`, default 1e-10. A value <= 0 now prints a warning (allowed only to reproduce legacy runs).

**Verification.** The stub run sheds 161 particles per step at n_span = 80 (81 trailing + 80 spanwise), plus 80 starting particles at step 1 (241).

## 3. F10/F11: unsteady force and start-up (fluid callback :996-1022; model selection :205-220)

**Original.** `frow = KJ + Funs`. FLOWUnsteady's Funs = -rho*dGamma/dt*A*n has the opposite sign to unsteady Bernoulli and about 2.5 times the 2-D added mass (fix_forces.md B). `previous_force_system` started with Gamma = 0, so step 1 had an impulsive dGamma/dt.

**Change.** `FLUID_UNSTEADY_FORCE_MODEL`:
- `none` (default): KJ only. The added mass is in the solid, so adding it again would double count.
- `bernoulli`: KJ - Funs.
- `flowunsteady_legacy`: KJ + Funs.

The KJ and unsteady parts are logged separately (`liftKJ`, `liftUnsteady`, and `force_kj` / `force_unsteady` in the jsonl trace). At step 1 the previous force system is seeded with the current system (F11).

## 3.5 Filters and VLM/VPM settings (fluid)

**F61 / S8 / S9.**
- `FLUID_GEOM_RELAX` and `FLUID_FORCE_RELAX` now default to 1.0 (were 0.8).
- When geometry relaxation is < 1 it is applied to LE/TE/CP/BV and rotations alike, so the CP stays on the chord line (:889-907; defaults :200-203). Before, only the CP was relaxed, which created a spurious camber.

**S13.** `vlm.VLMSolver._regularize(true)` became `FLUID_VLM_REGULARIZE` (default 0). It weakened the nearest trailing leg by 4.8% at this scale.

**S5.** `vpm_relaxation` is now `FLUID_VPM_RELAXATION`, default `corrected_pedrizzetti`. The run previously used FLOWUnsteady's default plain `pedrizzetti`, which loses strength.

**S16.** FMM `absolute_tolerance` is now `FLUID_FMM_ATOL`, default 1e-6 (was 1e-3, i.e. 0.33% of U).

**F62.** `vpm.CoreSpreading(nu, sigma, 1.0)` passed 1.0 as the zeta function, so the first core reset (about 5.6 s) would fail. It now passes `validation_zeta_fmm!`, a local copy of the production FMM adapter (:421-471), with `FLUID_CORE_SPREADING_BETA` (default 1.5). `FLUID_VISCOUS=inviscid` is also available.

**F25.** The diagnostics CSV header is now one line, in row order.

**vlm_rlx (Gamma relaxation): default 0.7, was 0.35 (:181-189).**

The relaxation is an IIR filter. Its lag at omega*dt = 3.13 deg is atan((1-r) sin(omega dt) / (1-(1-r) cos(omega dt))), and its gain is r/|1-(1-r)e^{-i omega dt}|.

The test used the real driver against a stub solid (`validation_runs/stub/stub_solid_server.py`):
- rigid prescribed heave h = a cos(omega t), a/c = 0.175, kG 1.82, 1T ramp;
- U dt/c = 0.015, n_span = 80;
- wake-coupled, shedcrit 1e-10, Funs off;
- 230 steps (2 periods).

| r | result | lift amplitude (N) / phase vs h | sawtooth (rms d2L / rms L) | filter lag / gain |
|---|---|---|---|---|
| -1 (off) | **diverges**: period-2 sawtooth from step ~10, lift 6 N at step 29, 7e4 N at step 31 | - | - | 0 |
| 0.85 | stable over 2 periods | 1.989 / -104.2 deg | 0.0072 (growing) | 0.55 deg / 0.9997 |
| **0.7** | stable | 1.986 / -104.6 deg | 0.0042 | **1.34 deg / 0.9991** |
| 0.35 (old) | stable | 1.964 / -107.1 deg | 0.0031 | 5.77 deg / 0.992 |

Interpretation:
- The measured lift-phase changes (0.35 to 0.7: 2.5 deg; 0.7 to 0.85: 0.4 deg) are consistent with the filter formula diluted by the wake response.
- r = 0.85 survives 2 periods but its sawtooth is 70% larger. Over a 1266-step run with a growing wake it is the less safe choice, so 0.7 is the default.
- The remaining Gamma lag of 1.3 deg is documented as numerical.
- **Reference:** the 2-D Theodorsen circulatory lift for this heave is 2.80 N at -96.9 deg (C(1.82) = 0.515 - 0.063i). The VLM gives 0.71 of it, the 3-D (AR = 3) reduction, and is 7-8 deg more lagged. That is the n_chord = 1 / backward-difference Vkin limitation (fix_vkin.md B: about 14 deg at k = 0.3).
- Mean thrust is 0.39 N (sum Fx = -0.39 N).
- With the old Vkin = 0 path, the corresponding loads were about 0.03 N.

## 4. F4: force application point (fluid + solid)

**Original.**
- The fluid labelled its force channel `eta_chord = [0.75]` (control point).
- The solid spread the forces around the 3/4-chord targets.
- The Kutta-Joukowski force acts on the bound vortex at 1/4 chord (FLOWVLM pn = 0.25). The torsional load about the plate mid-chord therefore had the wrong sign (nose-down instead of nose-up c/4 lever).

**Change.**
- Fluid: `eta_chord_force = [COUPLING_ETA_FORCE]`, default 0.25 = eta_bv. It warns if this differs from eta_bv (:707-717).
- Diagnostic `momentY_rootLE` uses the bound-vortex midpoints as lever arms (:1060-1066).
- Solid: `eta_force` / `force_targets` at COUPLING_ETA_FORCE (default 0.25) (:160, :1257). The RBF spread is built on `force_targets` and the work audit samples `force_targets`.
- The solid raises an error if the received `eta_chord` differs from its `eta_force` (:1489-1496).
- Geometry is still communicated at LE/TE (and CP for the legacy payload).

**Verification.** The coupled smoke run passed the assertion every step (section 10).

## 5. coupling.py

| Item | Before | After |
|---|---|---|
| `COUPLING_FORCE_RELAX` | 0.2: a 0.2 IIR filter costs -12.8 deg and gain 0.969 at kG 1.9 | 1.0 (:12-21), must lie in (0, 1] |
| "Aitken-like" rule | heuristic x0.9/x1.05 on the step-to-step load change (not Aitken; there are no sub-iterations) | removed; `COUPLING_AITKEN` != 0 raises an error (:22-29) |
| results dir (F24) | `results/results_KG9_inflex/coupling` | `$VALIDATION_OUT_DIR/coupling`, or `results/heathcote_validation/<plate>_kG<kG>/coupling` (:97-104) |

## 6. Validation solid

### 6.1 F55: heave BC at t_{n+1} (:1477-1480)

**Original.** `heave_expr.t = time[i_step]` was imposed for the solve that produces the state at t_{n+1}. This is a one-step lag (omega*dt = 3.13 deg at kG 1.82).

**Change.** `time[i_step + 1]`.

**Verification.** In the solid-only run, Root_Uz at t = 0.07 s is 4.557029e-4 m, equal to h(0.07) from the same formula in the stub (4.557029e-4 m).

### 6.2 F57: load ramp (:620-626, :1565)

**Original.** `SOLID_FORCE_RAMP_ITERS` defaulted to 20, and convergence was tested regardless of the ramp. The recorded NewtonIterations = 2 means steps were accepted with 5% of the load.

**Change.** Default 0, and convergence is accepted only at ramp >= 1. The final factor is logged in the `LoadFactor` column.

### 6.3 F19: kG, Tramp, output directory, metadata

- `VALIDATION_KG` (default 1.82, the Fig. 4 point; was a hard-coded 1.90), read by both drivers.
- `VALIDATION_HEAVE_AMP` (a/c, 0.175) and `VALIDATION_TRAMP_PERIODS` (default 3).
- Case directory: `VALIDATION_OUT_DIR`, or `results/heathcote_validation/<plate>_kG<kG>`.
- `metadata.json` in the case directory holds the plate preset and all physical, numerical and coupling parameters, including the FE added-mass integral and beam frequency estimates. The fluid writes `fluid/fluid_metadata.json`.
- Restart files now carry time[i+1]; the old code used a stale `t`.

### 6.4 Implicit added mass (:261-272, :463-480, :601-606)

`SOLID_FLUID_RHO` (998) and `SOLID_ADDED_MASS_FACTOR` (1.0; 0 disables it):

```python
mu_added = factor * rho_f * c(y) * 2 sqrt(xi (1 - xi)),   xi = (x - x_le(y)) / c(y)
ma_form(a, w) = int mu_added * a_w * w_test dA            (quadrature degree 8)
res = m_form(a_alpha) + ma_form(a_alpha) + c_form(v_alpha) + k_form(q_alpha) - Wext
```

- It uses the same generalized-alpha acceleration `a_alpha` as the structural inertia, so the time integration stays consistent.
- Rayleigh damping stays on the structural mass only.
- The chordwise integral is rho*pi*c^2/4, the 2-D flat-plate non-circulatory heave mass. Its pitch inertia is 2 times the 2-D value, which is acceptable because twist is negligible here.
- The fluid added-mass kinetic energy is logged in `AddedMassKineticEnergy`.

**Verification** (`validation_runs/solid_checks/solid_eig.py`). The script executes the real script up to its socket connection, then solves the clamped-plate eigenproblem K x = lambda M x.

| preset | m_s (kg/m) | m_a/m_s | f1 vacuo (Hz) | f1 wet (Hz) | f1_vac/sqrt(1+m_a/m_s) | ratio |
|---|---|---|---|---|---|---|
| flexible | 1.090 | 7.19 | 7.837 | 2.7375 | 2.7384 | 0.9997 |
| inflexible | 1.600 | 4.90 | 42.83 | 17.63 | 17.64 | 0.9997 |
| highly_flexible | 0.570 | 13.75 | 6.438 | 1.6756 | 1.6762 | 0.9996 |
| legacy_tuned (E 2.6e10) | 0.110 | 71.3 | 8.958 | 1.0534 | 1.0538 | 0.9996 |
| legacy_tuned_flexible (E 3.4e9) | 0.110 | 71.3 | 3.239 | 0.3809 | 0.3811 | 0.9996 |

- The FE added-mass integral is 7.83845 kg/m against rho*pi*c^2/4 = 7.83827 kg/m (relative error 2.3e-5).
- The forcing is 1.738 Hz.
- The old tuned plates are past resonance in water (f_wet = 1.05 / 0.38 Hz < 1.74 Hz). With correct physics they would give a tip almost out of phase with the root. **Physical properties are required.**

**Time-domain check** (`validation_runs/solid_checks/flex_water_coarse`). The real solid script was run against a stub coupler that sends zero fluid load: the flexible plate in water with added mass only, 8x48 mesh (eigen f_wet = 2.7427 Hz), 1T ramp, 600 steps over 3 s.
- Root amplitude 0.017500 m: the BC is exact (F55).
- Forced tip/root R = 2.045 with lag +0.03 deg.
- The 1-mode undamped base-excitation prediction R = 1 + 1.566 r^2/(1-r^2) with r = 0.6337 gives 2.051.
- Newton converges in 2 iterations, LoadFactor = 1.

This confirms that the implicit added mass is integrated consistently by generalized-alpha. With the fluid's circulatory damping added, the lag appears and R drops toward the measured 1.64.

### 6.5 F9: interface-node to DOF map (:994-1033, :1314-1324)

**Original.** `add_nodal_forces_to_rhs_plate` and `get_nodal_displacements_plate` indexed the parent sub-space dof arrays (`V.sub(0).sub(0)`, `V.sub(0).sub(1)`, `V.sub(1)`) with node ids taken from the collapsed w-space. The orderings differ.

**Change.** `interface_component_dofs(V, path, interface_coords)` matches parent DOFs to the interface nodes by coordinate and raises an error if any distance exceeds 1e-10 m. Loads and displacements use these arrays (np.add.at).

**Verification.** The log prints "19721 nodes; 4 differ from the old collapsed-index map" for 20x240, and 4 for 10x80 and 8x48. Those 4 nodes previously received loads meant for other nodes.

### 6.6 Plate properties (VALIDATION_PLATE)

**What could and could not be obtained.**
- Heathcote, Wang & Gursul (2008), J. Fluids Struct. 24:183-199, Table 1, could not be accessed. The Bath portal has no full text; Elsevier, ResearchGate, deepblue and scispace were blocked. The secondary source (Liu et al., arXiv:2311.05255, Sec. 1) gives only the construction:
  - inflexible: nylon with two 8 mm steel rods;
  - flexible: PDMS with a 1 mm stainless-steel sheet;
  - highly flexible: PDMS with an aluminium sheet.
- A web search also found arXiv:2609.05243, which appears to be this solver's own paper. It quotes the tuned E = 3.4e9 / 2.6e10.
- **All presets are therefore approximate.**

| preset | equivalent plate | EI (N m^2) | areal mass (kg/m^2) | basis |
|---|---|---|---|---|
| `flexible` (default) | h = 1 mm, E = 200 GPa, nu = 0.30, rho_eff = 10900 | 1.83 | 10.9 | 1 mm stainless sheet (7.9 kg/m^2) + about 3 kg/m^2 PDMS (assumed). An independent 1-mode strip fit of the measured response needs EI about 1.6 (fix_heathcote.md section 2). |
| `inflexible` | h = 3.53 mm steel-equivalent, rho_eff = 4535 | 80.4 | 16.0 | two 8 mm steel rods (EI = 2*E*pi*d^4/64); nylon stiffness neglected; mass = rods + about 0.8 kg/m nylon (assumed) |
| `highly_flexible` | h = 1 mm, E = 70 GPa, nu = 0.33, rho_eff = 5700 | 0.66 | 5.7 | aluminium sheet; **thickness unknown, 1 mm assumed**. Wet f1 = 1.68 Hz, close to the 1.74 Hz forcing, which is consistent with the measured 118 deg lag. |
| `legacy_tuned` | h = 1 mm, E = 2.6e10, nu = 0.35, rho = 1100 | 0.024 | 1.1 | old in-vacuo tuned plate (published inflexible plots) |
| `legacy_tuned_flexible` | as above, E = 3.4e9 | 0.0031 | 1.1 | old flexible tuning |

Individual `SOLID_E / SOLID_NU / SOLID_RHO / SOLID_THICKNESS_RATIO` override a preset. The default is `flexible`, with a printed warning when `VALIDATION_PLATE` is not set. **The user must choose the plate explicitly for every run.** The notebook compares flexible and inflexible, so run both.

**Caveat: inflexible preset.**
- With the rods-only EI, the wet f1 is 17.6 Hz, and a 1-mode estimate gives tip/root R = 1.02 at kG = 1.82.
- Heathcote Fig. 4 shows R = 1.13, lag 4.9 deg, which implies an effective EI of about 7-10 N m^2.
- The real foil is therefore much softer than two clamped rods, probably through mount or rod compliance or incomplete clamping, which cannot be known without the paper.
- Expect the inflexible amplitude to be under-predicted with this preset. **Decision for the user:** obtain the measured stiffness or first natural frequency from Heathcote et al. Table 1, or calibrate one preset parameter (E) on a single Fig. 5(a) point and validate on the rest.

### 6.7 Other solid changes

- **S11.** Forces above `COUPLING_MAX_FORCE_COMPONENT` now raise an error instead of being silently clipped.
- **Probe positions** are derived from the planform. The defaults are unchanged: (0.075, 0) and (0.075, 0.30).
- **F1** (`parameters_from_spectral_radius`) is kept unchanged.

## 7. Notebook (notebooks/validation_plots.ipynb)

| Cell | Change |
|---|---|
| 4 | Case paths prefer the new layout `results/heathcote_validation/<plate>_kG<kG>` and fall back to the legacy `results_*` folders. |
| 14 | **F20:** lag = wrap(phi_root - phi_tip). harmonic_fit returns phi for z = A sin(omega t + phi). Positive means the tip peaks after the root, which matches Fig. 5(b). |
| 23 | Overlays Heathcote Fig. 5(b) and fixes the axis label. |
| 24 | Skips missing cases instead of crashing (the highflex case did not exist). Reads `metadata.json` and asserts kG == TIPDISP_KG. |
| 25 | **F21:** see below. |
| 26 / 27 / 28 | **F58:** distinct files `tip_displacement_kg182_{all_cases,flexible_validation,inflexible_validation}.pdf`. Each figure uses its own case's root. |

**Cell 25 (F21) in detail:**
- Harmonic fits at the known omega over the last 5 periods, with a warning if the fit window enters the ramp.
- A free-frequency check that the root runs at 1.000 +- 0.005 cycles per T.
- Root TDC from the fit; the window starts at the last root TDC that leaves 2T of data.
- Prints, for each case: R, lag = wrap(phi_root - phi_tip), the Heathcote Fig. 4 R/lag (fitted from the CSV with root TDC at t/T = 0), the gap, and the offset of the old window.

**Verification** (`scratchpad/nbedit/test_nb_cells.py`, run on synthetic histories). The raw data on `/media` is not mounted. The synthetic histories use kG 1.82, dt 0.005, t_end 15 s, a 3T ramp, the old F55 lag, and true (R, lag) = (1.643, 26.1) / (1.130, 4.9).
- Recovered R = 1.6430 / 1.1300 and lag = 26.100 / 4.900 deg.
- The root peak lands at t/T = 0.0014 (the first sample).
- The old window gives a root phase of -22.40 deg, reproducing the forensic number.
- The experimental fits from the real dataset CSVs are R = 1.643 / 1.130 and lag +26.1 / +4.9 deg.
- Cells 26-28 run and write the three distinct PDFs.

## 8. Why these changes have to go in together

- F2 alone, with the tuned plate and explicit coupling, makes the staggered scheme unstable. The plunge damping c_a*dt/m_s is about 2-4 (> 2), and the explicit added mass diverges for any relaxation (fix_vkin.md section 5, fix_damping.md item 4).
- With the added mass in the solid mass matrix, c_a*dt/(m_s + m_a) is about 0.05 and relaxation 1 is stable.
- The tuned plate plus correct physics gives a tip about 176 deg out of phase, because f_wet < f.
- Funs must stay off (`none`) while the solid carries the added mass, otherwise it is counted twice with the wrong sign.

## 9. How to produce the new validation plots

The recommended length is a 3T ramp + 8T, i.e. 6.33 s and 1266 steps at dt = 0.005 (the notebook fits the last 5T). The full 15 s run is about 1-2 days once the wake is physical. Use one port per concurrent case.

```bash
cd /home/dysco/FLOWUnsteady/VarFLEXI-rVPM-Fenics
export LD_LIBRARY_PATH=$HOME/.julia/artifacts/7f39a18d94f87b5135df6731a327b61b8c463af6/lib
# both Fig. 4 cases (flexible + inflexible) at kG = 1.82 with all corrected defaults:
python scripts/validation/kG.py --plates flexible inflexible --kg 1.82
#   -> results/heathcote_validation/{flexible,inflexible}_kG1.82/{solid,fluid,coupling,metadata.json,*.log}
# optional cheaper wake: FLUID_WAKE_SPHERE_FACTOR=10 python scripts/validation/kG.py ...
# Fig. 5 sweep (both plates, 10 kG values; long at low kG):
python scripts/validation/kG.py --plates flexible inflexible
```

Manual equivalent for one case (three terminals, same environment):

```bash
export VALIDATION_PLATE=flexible VALIDATION_KG=1.82 COUPLING_TTOT=6.33 COUPLING_NSTEPS=1266 \
       VALIDATION_OUT_DIR=$PWD/results/heathcote_validation/flexible_kG1.82 COUPLING_PORT=9000
python coupling.py
(cd solid && conda run -n fenics-env python elastodynamics_reisner_span_for_validation.py)
julia --project=/home/dysco/FLOWUnsteady fluid/fluid_validation_span_heave_viscous.jl
```

Then run `notebooks/validation_plots.ipynb`. Cell 25 prints the sim/experiment R, the lags and the gap for each plate. The Fig. 4 PDFs are `plots/heathcote_validation/tip_displacement_kg182_{flexible,inflexible}_validation.pdf`.

**Re-plot the OLD data (no rerun):** mount the `/media` drive, point BASE in cell 1 to it, and run the notebook. Cell 25 then removes the 22.4 deg artefact. Expected remaining gaps are 26.5 deg (flexible) and 4.9 deg (inflexible), which is the old physics gap.

**Reproduce the OLD physics (not recommended):**

```
VALIDATION_PLATE=legacy_tuned_flexible SOLID_ADDED_MASS_FACTOR=0 FLUID_DEFER_GEOMETRY=0
FLUID_UNSTEADY_SHEDCRIT=0 FLUID_VLM_RLX=0.35 FLUID_GEOM_RELAX=0.8 FLUID_FORCE_RELAX=0.8
COUPLING_FORCE_RELAX=0.2 COUPLING_ETA_FORCE=0.75 FLUID_VLM_REGULARIZE=1 FLUID_VPM_RELAXATION=pedrizzetti
```

F55, F57, F9 and F62 are bug fixes and cannot be switched back.

## 10. Coupled smoke run

**Run:** `validation_runs/coupled/flex_smoke_coarse` (`run_coupled.sh`). Real coupling.py + validation solid + validation fluid with all new defaults.
- VALIDATION_PLATE=flexible, kG 1.82, dt 0.005, 230 steps = 1.15 s = 2T.
- Coarse settings: VALIDATION_TRAMP_PERIODS=1, SOLID_NX=10, SOLID_NY=80, COUPLING_NSPAN_COMM=40 (fluid n_span 40), FLUID_VLM_RLX=0.7 (now the default).
- Wall time about 45 min on the shared, overloaded machine.

**Results:**
- All three processes exited 0.
- The `eta_chord` assertion held at every step.
- Newton: 2 iterations per step, LoadFactor = 1.
- **Stable explicit coupling with implicit added mass.**
  - Lift amplitude per window (steps 60-115 / 115-173 / 173-230): 2.60 / 3.73 / 2.87 N. Not growing; the ramp ends at step 115.
  - Step-to-step oscillation indicator (rms second difference / rms): 0.0046 / 0.0040 / 0.0050, the same level as the prescribed-motion stub (0.0042).
  - Tip |z| max: 0.031 / 0.043 / 0.041 m.
- **Fluid load is now O(N):** total Fz up to 3.73 N, against about 0.028 N in the old runs (more than 100x). Mean thrust over the post-ramp period is +0.99 N (Ct = 0.73). Vkin at the mid station reaches about 0.3 m/s.
- **Energies:** added-mass kinetic energy (max 0.150 J) exceeds plate kinetic energy (0.021 J) by 7x, as expected from m_a/m_s = 7.2.
- **Indicative only:** a harmonic fit over the single post-ramp period gives tip/root R = 2.23 and tip lag +14.0 deg.
  - The old model gave -0.4 deg. The fluid now produces a tip lag in the measured direction.
  - The 1T ramp leaves an undecayed free-vibration transient at f_wet = 2.74 Hz, and the mesh is coarse. These numbers are **not** a validation result.
  - The validation needs the recommended 3T + 8T run (section 9).

## 11. Environment variables (defaults = corrected physics)

**Fluid**

| Variable | Default |
|---|---|
| VALIDATION_KG | 1.82 |
| VALIDATION_HEAVE_AMP | 0.175 |
| VALIDATION_PLATE | flexible (used for the directory name) |
| VALIDATION_OUT_DIR | |
| FLUID_DEFER_GEOMETRY | 1 |
| FLUID_UNSTEADY_SHEDCRIT | 1e-10 |
| FLUID_VLM_RLX | 0.7 |
| FLUID_GEOM_RELAX | 1 |
| FLUID_FORCE_RELAX | 1 |
| FLUID_UNSTEADY_FORCE_MODEL | none |
| FLUID_VLM_REGULARIZE | 0 |
| FLUID_VPM_RELAXATION | corrected_pedrizzetti |
| FLUID_FMM_ATOL | 1e-6 |
| FLUID_FMM_RTOL | 1e-3 |
| FLUID_VISCOUS | corespreading |
| FLUID_CORE_SPREADING_BETA | 1.5 |
| FLUID_NSTEPS_SAVE | 5 |
| FLUID_MAX_PARTICLES | 400000 |
| COUPLING_ETA_FORCE | 0.25 |

**Solid**

| Variable | Default |
|---|---|
| VALIDATION_KG | 1.82 |
| VALIDATION_PLATE | flexible |
| VALIDATION_TRAMP_PERIODS | 3 |
| VALIDATION_HEAVE_AMP | 0.175 |
| VALIDATION_OUT_DIR | |
| SOLID_FLUID_RHO | 998 |
| SOLID_ADDED_MASS_FACTOR | 1 |
| SOLID_FORCE_RAMP_ITERS | 0 |
| COUPLING_ETA_FORCE | 0.25 |
| SOLID_E / SOLID_NU / SOLID_RHO / SOLID_THICKNESS_RATIO | override the preset |

**coupling.py**

| Variable | Default |
|---|---|
| COUPLING_FORCE_RELAX | 1 |
| COUPLING_AITKEN | must be 0 |
| VALIDATION_OUT_DIR / VALIDATION_PLATE / VALIDATION_KG | set the output directory |

**scripts/validation/kG.py (F16).** Previously it set a config key no solver reads and launched the production solver, so every case was identical. It now launches coupling.py, the validation solid and the validation fluid per (plate, kG) with VALIDATION_KG/PLATE/OUT_DIR and a run length of the ramp + `--fit-periods` periods. The kG set is the notebook's 0.3-1.9 (step 0.2) plus 1.82. `--dry-run` prints the cases.
