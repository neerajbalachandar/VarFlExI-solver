> **Superseded in part (Nov 2026):** see `review/CORRECTIONS_REPORT.md`. Files referred to here under `scripts/`, `notebooks/`, `coupling.py`, `fluid/fluid_validation_span_heave_viscous.jl` and `solid/elastodynamics_reisner_span*.py` were moved into `studies/` or removed.

# VarFlExI: what was implemented, what was wrong, and what was changed

This document covers the fixes made after the audit in `review/AUDIT_FINDINGS.md`. Finding numbers (F1…F82) refer to that file. N1 and S1–S18 are new findings from the fix investigations: N1 is the shedding criterion, and S-numbers refer to the damping inventory (section 4). For each item it gives:
- **Before:** how it was implemented;
- **Problem:** what was wrong, with evidence;
- **Change:** what was changed, with file references;
- **Verification:** how the fix was checked.

Nothing has been committed. Every change is in the working tree.

Contents
1. Production solver: solid, fluid, coupler, transfer (F1, F2, N1, F3, F4, F8–F14, F39–F45, F49, F74, F75, S5, S11, S13)
2. Heathcote validation path and the tip-displacement phase offset (F7, F19–F26, F55–F62) → `review/changes_validation.md`
3. Sweep and benchmark scripts (F5, F6, F16, F17, F18, …) → `review/changes_scripts.md`
4. Artificial damping inventory
5. MMS (verification/mms_2) after the fixes
6. Decisions left to you

---

## 1. Production solver

### F1: generalized-α time integrator (solid)
- **Before:** `solid/utils/generalized_alpha_coefficients.py` used old-state weights x_α = α x_n + (1−α) x_{n+1}, combined with γ = ½ + α_m − α_f and β = ¼(1 + α_m − α_f)². These are the formulas for the *complementary* convention. The config had α_m = 0.5789 and α_f = 0.5263.
- **Problem:** that mixture has a parasitic root −α_m/(1−α_m) = −1.375. The scheme is therefore unconditionally unstable at every time step, not just at high frequency. The MMS temporal study diverged with the production pair.
- **Change:**
  - Formulas are now Chung–Hulbert in the old-state convention: γ = ½ − α_m + α_f, β = ¼(1 − α_m + α_f)².
  - The weights come from ρ∞ through `parameters_from_spectral_radius`: α_m = (2ρ∞−1)/(ρ∞+1), α_f = ρ∞/(ρ∞+1).
  - `check_stable` rejects any pair that violates α_m ≤ α_f ≤ ½.
  - `structural_solver._alpha_weights` derives the pair from `alpha_inf` and rejects inconsistent explicit values.
  - Config: `alpha_inf: 0.9` gives α_m = 0.4211 and α_f = 0.4737.
  - Changed files: `solid/utils/generalized_alpha_coefficients.py`, `generalized_alpha.py`, `reisner_mindlin_model.py`, `structural_solver.py`, `config/solid_params.yaml`, `solid/elastodynamics_reisner_span*.py`, `verification/resolution/modal_analysis.py`.
- **Verification:**
  - The amplification-matrix spectral radius is 1.0 at low Ωdt, 0.984 at Ωdt = 10 and 0.900 as Ωdt → ∞.
  - The MMS scalar and temporal studies now use the production pair (section 5).

### F2: the structural motion never entered the fluid boundary condition (Vkin ≡ 0)
- **Before:** the coupling callback runs at the end of a FLOWUnsteady step. It received the deformed geometry and applied it to the wing immediately (`geom_receiver.jl`).
  - At the start of the next step, FLOWUnsteady's `nextstep_kinematic` deep-copies the current wing into `prev_vlm_system` and `prev_wake_system`.
  - `precalculations` then computes Vkin = −(X_cur − X_prev)/dt at the control points.
- **Problem:** the new geometry was already on the wing when the snapshot was taken, so X_prev = X_cur. That gives Vkin = 0 at every control point, every step.
  - The no-penetration condition (V∞ + V_wake + Vkin)·n = 0 never contained the plate velocity.
  - Heave, bending velocity and pitch rate produced no circulation, and there was no aerodynamic damping.
  - The trailing-edge shedding also ignored the trailing-edge velocity.
  - Only the quasi-static channels worked: deformed positions and normals (twist), and the Kutta–Joukowski `Vtran` term.
  - Verified in a prototype on the real code path: with the legacy order Vkin_z = 0 and Γ ≡ 0 for a plunging wing.
- **Change:**
  - New `fluid/src/kinematic_hook.jl` adds a more specific `uns.nextstep_kinematic(::UVLMVehicle, dt)`. It first calls FLOWUnsteady's own method (the snapshot), then applies the geometry the callback stored.
  - `geom_receiver.jl`: `apply_from_message!(…; defer=true)` stores the geometry; `apply_pending_geometry!` applies it.
  - `setup.jl` registers the hook. `runtime_callback.jl` defers every geometry after the initial one.
  - The KJ force snapshot (`previous_force_system`, X^k with Γ^k) is unchanged.
- **Verification:**
  - Prototype: Vkin_z equals −(h_n − h_{n−1})/dt to 7e-16.
  - Quasi-steady plunge Γ matches the static-VLM Γ_α·(−ḣ/U) to 8e-5.
  - The coupled MMS `two_way` variant includes the manufactured surface velocity in its BC (section 5).
  - Vkin is a backward difference over the last step: first order, with a phase error of ωΔt/2.
- **How the solid affects the fluid, now:**
  1. positions of control points, bound vortex, edges and horseshoes (influence matrix, induced-velocity evaluation points);
  2. panel normals: twist and spanwise slope change the incidence;
  3. **surface velocity Vkin at the control points** (plunge, bending rate, pitch rate): restored by this fix;
  4. trailing-edge position **and velocity** for the shed wake: restored by this fix;
  5. the static surface particles that drive the wake advance (now X^k with Γ^k, as in stock FLOWUnsteady);
  6. the KJ force: V includes Vtran = −Ẋ, and l = B − A rotates with the deformation.

### N1 (new): `unsteady_criterion: 0` shed the trailing wake twice and never shed the unsteady wake
- **Before:**
  - `config/fluid_params.yaml` had `unsteady_criterion: 0.0`; the `FluidConfig.jl` default was also 0.0.
  - The validation driver had `unsteady_shedcrit = 0.0`.
- **Problem:**
  - FLOWUnsteady's VLM2VPM sheds trailing vorticity when the criterion is ≤ 0, and spanwise (unsteady, Kelvin) vorticity only when it is > 0.
  - It calls the shedding twice per step: before the solve with −1, after it with the configured value.
  - With 0 the trailing wake was shed twice (2(m+1) particles per step) and ΔΓ was never shed. Kelvin's theorem was violated: no starting vortex, no Wagner/Theodorsen lag.
  - Steady CL was about 10 % low: AR 4 midspan Γ was 0.0982, against 0.1088 with the fix and 0.1099 from the lifting-line reference.
- **Change:**
  - Default and config are now `1.0e-10`. Not 0.01, which drops increments below 1 %.
  - `FluidConfig.jl` raises an error if `unsteady=true` and the criterion is ≤ 0.
- **Verification:** particle counts per step go from 82 (2×41 trailing) to 81 (41 trailing + 40 spanwise). Steady CL is restored.

### F3: lift/drag in body axes
- **Before:** lift = ΣF_z and drag = −ΣF_x. This was in the fluid callback, the station history, `execute.jl` and the coupler.
- **Problem:** the freestream is tilted by the AoA (5°). In body axes cd was overstated about 2.2× (0.0161 vs 0.0073 at step 600) and cl was off by 0.14 %.
- **Change:**
  - The fluid defines `lift_dir = [−sin α, 0, cos α]` and `drag_dir = [cos α, 0, sin α]` and projects on them.
  - The station cl/cd, CSV lift/drag and coupler lift/drag use these wind axes.
  - The body-axis values are kept as `normal_force` / `axial_force`.
  - The directions travel in every payload. The coupler requires them: it errors rather than guessing.
- **Effect:** reporting only. The coupled solution is unchanged.

### F4: force application point (1/4 chord vs 3/4 chord), checked against FLOWUnsteady
- **What FLOWUnsteady/FLOWVLM do** (source read and printed):
  - FLOWVLM fixes pn = 1/4 (bound vortex AB) and pm = 3/4 (control point).
  - The no-penetration condition is enforced at the control point.
  - The KJ force ρΓ V×l is evaluated on segment AB only (`include_trailingboundvortex=false`), at its midpoint, with V = V∞ + V_vpm + V_vlm + Vtran. **The force acts at the 1/4-chord bound vortex.**
  - FLOWUnsteady's unsteady term `Funs = −ρ dΓ/dt · area` (full panel area, centroid at mid-chord) is computed but **not added to the total by default**. Its docstring says it "tends to add a lot of numerical noise".
- **Before:**
  - The fluid sent `eta_chord = [eta_cp] = 0.75`.
  - The solid built the MC-CRM moment constraints and RBF targets at 3/4 c.
  - The fluid computed the pitching moment with lever arms at the control point.
  - The solid read eta_cp from an environment variable, never cross-checked (F45).
- **Problem:** for the flat plate, the 3/4-c placement put a spurious nose-down torque F·c/2 about the force line, i.e. nose-down F·c/4 about the plate mid-chord. That is artificial wash-out, which is artificially stabilising. The physical tendency is nose-up (wash-in), the divergence/flutter tendency. The reported cm and station moments were also wrong: cm about the root quarter chord was ≈ −0.5 CL instead of ≈ 0.
- **Change:**
  - Fluid: new key `eta_force` (default = eta_bv = 0.25). The fluid errors if eta_force ≠ eta_bv, eta_cp ≠ FLOWVLM pm, or eta_bv ≠ pn. It sends `eta_chord = [0.25]` and `force_application_point_absolute` (the AB midpoints).
  - Moments: the KJ part uses the bound-vortex point; any unsteady part uses mid-chord.
  - `CouplingTransfer(eta_force=…)` builds `force_targets` at 1/4 c for the MC-CRM moment constraint and the RBF stations. A lazily built mid-chord operator handles a non-zero unsteady part.
  - The solid reads eta_cp/eta_force from the fluid config. It refuses a conflicting `COUPLING_ETA_CP` and refuses a payload whose `eta_chord` differs from eta_force.
  - Plain CRM (no moment constraint) still spreads each panel load uniformly over the panel. That is its modelling assumption; MC-CRM is the consistent operator.
- **Effect:** changes results for twisting wings. The torsional load changes sign about the plate mid-chord, the leading part of the plate carries more load, and cm changes.

### F10 / F11: the unsteady force and the start impulse
- **Before:** the callback always added FLOWUnsteady's `Funs-vector` to the KJ force. `previous_force_system` started from the Γ = 0 template.
- **Problem:**
  - **Sign.** Funs = −ρΓ̇A·n opposes lift when Γ grows. Unsteady Bernoulli (Katz & Plotkin 13.37) gives +ρ d/dt∫γ, so the sign is reversed.
  - **Size.** With one chordwise lumped vortex, |Funs| is 1.9–2.9× the flat-plate added mass.
  - Verified in prescribed-plunge runs against Theodorsen: KJ+Funs shifts the lift phase by 45–100° and is the worst option. Flipping the sign gives the right direction but about 2.5× too much added mass.
  - **Start impulse.** At step 1 the "previous" Γ was 0, so Funs was about 5× the steady load (−64.7 N against +12.5 N) as a dt-dependent impulse.
- **Change:**
  - New key `unsteady_force_model: none | bernoulli | flowunsteady_legacy`, default `none`. This is FLOWUnsteady's default.
  - KJ and unsteady parts are reported separately (`force_kutta_joukowski`, `force_unsteady`). The unsteady part is transferred about mid-chord.
  - Step 1 seeds the previous state with the current one (dΓ/dt = 0, Vtran = 0).
  - The MMS force law follows the configured model (`target.py`).
- **Effect:** steady mean loads are unchanged, since Funs averages to zero; the step noise and the start spike are removed. Unsteady cases lose a reversed, oversized "added mass". For added-mass-dominated cases (water) the added mass belongs in the structural mass matrix (section 2).

### F8: load time level in generalized-α
- **Before:** the solid applied the fluid force F_n (computed at t_n) for the whole step. Generalized-α needs it at the stage time t_n + (1−α_f)dt.
- **Problem:** the scheme was first order in time with a load lead of (1−α_f)dt. Scalar test: observed order 1.06/1.03/1.01.
- **Change:** `load_time_level: extrapolated` (default) applies F_n + (1−α_f)(F_n − F_{n−1}), built on the global load vector. `t_n` gives the old behaviour.
- **Verification:** scalar test order 2.63/2.32/2.15, approaching 2.

### F9: interface-node → DOF map
- **Before:** node ids of the *collapsed* w space indexed the per-component dofmap arrays of the mixed space. The orderings differ.
- **Problem:** on 15×80, three tip/LE-corner nodes received loads on, and read displacements from, the wrong DOFs. The w error was up to 5e-2 for a smooth field. The MMS showed displacement-transfer order 1.5 instead of 2.
- **Change:** `CouplingTransfer._build_interface_dofs` matches the parent-space DOFs of (u_x, u_y, w) to the interface node coordinates by k-d tree. It errors above 1e-10 m. `add_nodal_forces_to_rhs_plate` and `get_nodal_displacements_plate` use it.
- **Verification:** MMS transfer study (section 5): production vs legacy map.

### F12: time labels
- **Before:**
  - Fluid diagnostics labelled callback k as t = k·dt, but FLOWUnsteady calls it at T = (k−1)·dt.
  - Coupler rows mixed the fluid force at (k−1)dt with solid timings from step k−1 (read from the geometry message) and the solid diagnostic from step k.
- **Change:**
  - The fluid stores T per callback (`fluid_time_s`).
  - Coupler columns are `fluid_time_s` and `solid_interval_end_s`.
  - The solid sends all step-k quantities (solve/IO/geometry times, CP-geometry errors) in its step-k diagnostic. That diagnostic is now sent after the geometry is computed; the protocol order is unchanged.
  - The run metadata states the time convention.

### F13: half-panel node shift in the fluid geometry
- **Before:** the solid sends LE/TE displacements at the m panel span midpoints. `geom_update.jl` gave VLM node i (m+1 nodes) the value of panel min(i, m).
- **Problem:**
  - The bound vortex and edges sat at w(y + dy/2) while the control point had w(y). That is a spurious twist w′·dy/c.
  - The tip node got w(b − dy/2), and the root node was never at the structure's root value.
  - CL error from the shift: +3.2 % at n = 80 for a 5 cm tip deflection, and +6.6 % for 10 cm. First order in 1/n.
- **Change:**
  - `stations_to_nodes` interpolates the station displacements linearly to the nodes, with linear extrapolation at root and tip. This is second order.
  - The bound-vortex and edge nodes use the node values. The control point uses the station values.
  - The reported LE/TE geometry is the panel-midpoint average of the node arrays (comparable with the solid stations).
  - Non-zero rotation payloads, which mixed node and panel lever arms, are rejected. They are always zero in this coupling.

### F14: "work conservation" metric
- **Before:**
  - Per step, W_f = Σ δcp·F with δcp = diag(1/A) Cᵀ Δu.
  - W_s = Δu·(C diag(1/A) F).
  - The README claimed "strong work conservation".
- **Problem:** W_f − W_s = 0 is an algebraic identity (Δuᵀ C D F both ways) for any operator C. It was about 1e-16 for every transfer and never saw:
  - the aerodynamic geometry operator;
  - the eta locations;
  - the DOF map;
  - the time levels.

  A real interface check on the production mesh (bending + twist) gives −13.6 % for plain CRM and 5e-5 for MC-CRM about its own targets.
- **Change:**
  - The identity is computed once at setup as `operator_adjointness_relative_error` (metadata).
  - The coupler writes `coupling/interface_energy_history.csv`:
    - W_f = F_sent^k·(X_pt^{k+1} − X_pt^k), using the fluid's declared force-application points (and mid-chord points for an unsteady part);
    - W_s = f_nodal·Δq over the same solid step, from the global vectors, so it is independent of the DOF maps;
    - the per-interval defect and the cumulative defect normalised by the cumulative gross work.
  - The solid diagnostics gain `external_work_cumulative_J` and `energy_balance_residual_J` (F34).
  - The README claim is replaced by an accurate description.
  - `work_conservative_mode` / `work_conservation_mode` are rejected with an explanation; use `audit_transfer_metrics` (F49).

### F39 / F40: outputs and increments
- **F39:**
  - **Problem:** FLOWUnsteady's `create_savepath` runs `rm -rf save_path` inside `run_simulation`. That deleted the run metadata, config snapshots, geometry CSV and the open force-trace JSONL written during setup.
  - **Change:** `setup.jl` now prepares the directory itself (`vpm.create_path`) and passes `create_savepath=false`. The force trace is streamed and flushed every step. The coupler flushes its CSV and JSONL every step.
- **F40:**
  - **Problem:** the step-to-step changes were labelled "residual"/"relative error", step 1 reported a fake 0, and a non-finite Γ was silently set to 0.
  - **Change:** renamed `*_increment` / `*_relative_increment`; step 1 is NaN; a non-finite Γ is an error.

### F43 / F44: relaxation applied three times; heuristic "Aitken"
- **Before:**
  - `force_relax` was applied in the fluid, again in the coupler, and again in the solid.
  - `use_aitken` multiplied the factor by 0.9 or 1.05 depending on the force change. That is not Aitken's method, and there are no sub-iterations for it to accelerate.
- **Change:**
  - Relaxation is applied only in the coupler. The fluid and solid pass forces through.
  - `use_aitken: true` raises an error.
  - The coupler reports both the fluid's raw lift/drag and `lift_sent` / `drag_sent`.
  - With the production value `force_relax: 1.0` results are bit-identical.

### F45, F49, F74, F75, S11, S13: configuration and silent overrides
- **eta_cp / eta_force:** taken from the fluid config by both sides and cross-checked (F45).
- **`vlm_patch.jl`:** it called `_regularize(true)` unconditionally, overriding `regularize_vlm` and adding FLOWVLM's core of 1e-9 m² (a 4.8 % kernel weakening at validation scale) (S13). It now follows the config, default `false` (FLOWVLM's default; the MMS verifies this operator).
- **Load clipping:** `max_abs_force_component` silently clipped loads; it now raises (S11). The default is null.
- **Dead keys** (F74):
  - Removed: `save_every`, `create_directory`, `io`, `print_solver_info`, `save_force_history`, `save_diagnostics`, `omit_rows`, `comm_nchord`, `payload_indexing`, `send_cp/le/te`, `work_conservative_mode`, `work_conservation_mode`.
  - `n_chord ≠ 1` and `dihedral ≠ 0` are now errors instead of being ignored.
- **Parser** (F5, Julia side): the fluid YAML parser accepts block lists, and errors on nested mappings, flow mappings, unparseable lines and duplicate keys. Before, it skipped them silently.
- **Comments** that contradicted values were corrected (F75): particles per step, wake sphere, α weights, MC-CRM, Rayleigh.
- **E** is written as `5.0e+9`. PyYAML read `5.0e9` as a string.

### S5: Pedrizzetti relaxation of the rVPM
- **Before:** `vpm.pedrizzetti`. It rotates Γ_p towards the local vorticity and shrinks |Γ_p| by √(1 − 2r(1−r)(1−cos θ)) at every step. FLOWVPM's own docstring says this "made the strength to continually decrease over time".
- **Change:** default `vpm_relaxation: correctedpedrizzetti`, which keeps |Γ_p|; selectable as none / pedrizzetti / correctedpedrizzetti. The MMS still uses none.

---

### Γ under-relaxation (`relaxation`, FLOWUnsteady `vlm_rlx`)
- **Before:** 0.35. That is a low-pass filter on the bound circulation (artificial damping):
  - production: 2.5° lag on the first bending mode, 18.7° and 8 % gain loss on the first torsion mode;
  - Heathcote: 5.8° lag.
- **Tests with shedding fixed:**
  - Production-like wing at U·dt/c = 0.156: −1 (off) was stable over 300 steps. Step-to-step jitter was bounded at 0.13 % and did not grow; unsteady lift phase was 4° different from 0.35.
  - Heathcote validation at U·dt/c = 0.015: off diverged (lift 7e4 N by step 31). 0.85 oscillated; 0.7 was stable.
- **Change:** default 0.7, which is FLOWUnsteady's own example value: 0.6° (B1) / 4.6° (T1) lag. It is documented in the config as a filter. The MMS runs with it off.

### Review of these changes
A multi-agent adversarial review of the full diff (4 reviewers, 12 independent verifiers) found no critical or major defects. Nine minor issues were confirmed and fixed:
- **Renamed CSV columns:** fallbacks added in `verification/resolution/collect.py` and `notebooks/crm_rbf_analysis.ipynb`.
- **`force_unsteady` resampling:** it is now resampled to the solid stations like the total force.
- **Solid geometry increment at step 1:** now NaN instead of 0.
- **Standalone `solid/elastodynamics_reisner_span.py`:** received the same DOF-map (F9) and no-clipping fixes.
- **Coupler:** the unsteady part is relaxed consistently, and the raw-force energy uses the mid-chord split.
- **MMS:** stale level directories are removed, and the report text was rewritten for the fixed code.

Running the MMS on the fixed code then exposed one more problem:
- **Problem:** undefined increments are NaN, and Julia's JSON parser rejects NaN.
- **Change:** the coupler now sends non-finite numbers as JSON null.

---

## 2. Heathcote validation path and the tip-displacement phase offset (F7)

The full notes are in `review/changes_validation.md`. Summary:

### What "cannot test the wet response" meant
- In water, the fluid accelerated with the plate (added mass ρπc²/4 = 7.84 kg per metre of span) is 7–70 times the plate mass. It lowers the first bending frequency drastically: flexible preset 7.84 Hz in vacuo → 2.74 Hz wet.
- The circulatory lift, proportional to the heave velocity, damps the motion. The tip phase lag measured by Heathcote is the response of this wet, damped oscillator.
- The validation run had neither:
  - Vkin = 0, so the fluid never felt the heave (loads ≈ 0.03 N instead of a few N);
  - no added-mass model;
  - Funs, when added later, was reversed and about 2.5× too large.
- Its plate properties had been tuned in vacuo so that the dry plate reproduced the measured amplitude ratio. The amplitudes matched for the wrong reason, and the phase could not.
- **Improvement now in place:**
  - Vkin restored;
  - the non-circulatory added mass put into the structural mass matrix (implicit, so the explicit coupling stays stable; an explicit fluid-side added mass diverges at this mass ratio);
  - circulatory loads from the VLM/rVPM;
  - Funs off;
  - correct shedding;
  - force at the bound vortex;
  - physical plate presets;
  - filters at 1 (Γ relaxation 0.7).

### The steady phase difference in the tip-displacement plot: what it was and how it is fixed
The visible gap was **48.9°** (flexible) and **27.3°** (inflexible).

1. **22.4° was a plotting artefact (F21 + F55).**
   - The notebook started the 2-period window at t_end − 2T and called that t/T = 0. Heathcote's t/T = 0 is the root top-dead-centre.
   - With t_end = 15 s, dt = 0.005 s and kG = 1.82, the first sample is 22.4° past root TDC: +25.5° from the window start, −3.1° because the root heave BC was imposed one step late.
   - **Fix:**
     - notebook cell 25 now fits the root harmonic and starts the window at a root TDC;
     - the solid imposes the heave at t_{n+1};
     - lag is computed as wrap(φ_root − φ_tip) and Heathcote Fig. 5(b) is overlaid;
     - each figure has its own file name.
   - Verified on synthetic data: the old logic reproduces exactly 22.40°, the new one 0°. It can be applied to the old run data without rerunning once the `/media` data drive is mounted.
2. **About 26.5° (flexible) / 4.9° (inflexible) was missing physics.**
   - The simulated tip–root lag was ≈ 0° at every kG, against 2–25° measured, for the reasons above.
   - **Fix:** the physics changes above. The design model predicts ≈ 24° after the fixes against 26.1° measured.
   - A 2-period coarse coupled smoke run with the new defaults was stable:
     - loads rose from ≈ 0.03 N to 3.7 N;
     - the tip lag went from −0.4° to an indicative +14° (start-up transient not yet decayed).

     This is **not** yet a validation result.
3. **To produce the new plots** (≈ 6.3 s simulated per case, several hours each), then rerun the notebook:
   `LD_LIBRARY_PATH=$HOME/.julia/artifacts/7f39a18d94f87b5135df6731a327b61b8c463af6/lib python scripts/validation/kG.py --plates flexible inflexible --kg 1.82`

Other validation fixes:
- F19 (kG 1.82 from `VALIDATION_KG`, ramp, output directory, `metadata.json`);
- F24 (coupling.py relaxation 1, Aitken removed);
- F25, F26 (records at the solve time);
- F57 (load ramp off, convergence only at full load);
- F61, F62;
- F9 in the validation solid (4 mis-mapped nodes);
- a pre-existing bug that stopped the committed driver from starting at all (`ensure_gamma!` called before definition).

## 3. Sweep and benchmark scripts

The full notes are in `review/changes_scripts.md`. Summary:
- **F5:** per-case configs are written in the flat format the fluid parser reads, with typed floats. They go to `<run_dir>/config/` and the run is launched with `VARFLEXI_CONFIG_DIR`; `config/` is no longer rewritten in place. All 44 generated case configs load in Python and in Julia.
- **F16:** sweep keys are strict.
  - `stiffness.py` sets `E`.
  - `Re.py` sets ν and refuses on an inviscid baseline with no polar, where ν has no effect.
  - `Sr.py` sweeps the gust frequency and refuses while the gust amplitude is zero.
  - Empty sweeps explain why there is nothing to sweep.
  - Each case writes a run manifest with the values actually written.
- **F6 / F18:** the time-complexity benchmark uses disjoint timing phases, raises on missing columns, reads setup times and the DOF count from the run metadata, and splits the spatial sweep into fluid-span and solid-mesh sweeps.
- **F3 / F12 consumers:** they use the wind-axis directions and `fluid_time_s`, with warned fallbacks for old files. `plot_coupling_diagnostics.py` plots the new interface energy balance.
- **Also fixed:** F17 (sweeps relabelled as combined refinement paths, constant ratio 2), F27, F28, F29–F31, F50–F54, F63–F65, F67, F69, F70.

## 4. Artificial damping inventory (answer to "is there artificial damping that should not be there?")

| # | Source | Size | Verdict | Action |
|---|---|---|---|---|
| S4 | Γ under-relaxation `vlm_rlx` 0.35 | 2.5° (B1), 18.7° (T1) lag; 6° at Heathcote | numerical filter | 0.7 (stability floor), documented |
| S5 | FLOWVPM `pedrizzetti` relaxation | loses 0.08–1.3 % of particle strength per step at 5–20° misalignment | dissipative | `correctedpedrizzetti` (norm-preserving) |
| S6 | `force_relax` applied 3× (fluid, coupler, solid) | identity at 1.0; ω³ cascade otherwise | redundant filter | coupler only (F43) |
| S8 | validation `COUPLING_FORCE_RELAX` 0.2, fluid force/geometry relax 0.8 | −12.8° and −0.8° each; chain −19.6° and 4 % gain loss at kG 1.9 | artificial | defaults 1.0 |
| S9 | validation geometry relax on the CP only | spurious camber, the only path by which the plunge reached Γ | artificial | uniform on LE/TE/CP/BV, default 1 |
| S10 | "Aitken" | amplitude-dependent load filter | not Aitken | removed (raises if enabled) |
| S11 | force clipping 5e3 N | inactive at present loads | silent override | raises instead |
| S13 | VLM kernel core 1e-9 m² forced on | 0.1 % production, 4.8 % at validation scale | bias | off (config) |
| F10 | Funs reversed sign | 45–100° lift-phase error, negative "added mass" | wrong physics | off by default |
| S1 | Rayleigh η_m = 1.2, η_k = 5e-5 | 6.3 % of critical in B1, about 1 % in B2/T1 | not from material data | **kept; your decision** (comment in config) |
| S2 | validation Rayleigh | < 0.1 %, phase < 0.05° | negligible | kept |
| S3 | generalized-α ρ∞ = 0.9 | ≤ 0.0003 % at physical modes | legitimate high-frequency dissipation | kept (after the F1 fix) |
| S12 | RBF Shepard geometry filter | 0.6–2.5 % tip under-deflection if RBF geometry is chosen | spatial smoothing | production uses CRM geometry; documented |
| S14–S17 | core spreading, wake pruning, FMM tolerance, core sizes | physical or regularisation | legitimate | kept; validation FMM tolerance tightened to 1e-6 |
| S18 | explicit staggering | about 1 step of load lag | scheme property | load extrapolated to the stage time (F8) |

## 5. MMS (verification/mms_2) after the fixes

All studies were rerun on the fixed code (`verification/mms_2/results/MMS_REPORT.md`):

| study | before the fixes | after |
|---|---|---|
| scalar generalized-α, production pair | diverged (1e13) | order 2.00 |
| plate temporal, production pair | Newton failure | w, θ order 2.00 |
| plate spatial | L2 ≈ 3.5, H1 ≈ 2 | unchanged (3.5–3.8 / 2.1–2.6) |
| CRM force transfer | 2.00 | 2.00 |
| CRM LE displacement transfer | 1.50 (DOF map) | 2.03 (legacy map still 1.50 as a diagnostic) |
| MC-CRM / RBF | plateau ~1e-3 / order ≤ 1 | unchanged (operator properties, open) |
| coupled two_way, Γ / force | plateau ~3 % | order 2.07 / 2.05 |
| coupled two_way, edge geometry | order ~1 (half-panel shift) | 1.55 |
| coupled prescribed_structure, Γ / force / edge | plateau / plateau / ~1 | 2.06 / 2.05 / 2.03 |
| coupled bc_without_surface_velocity (negative control) | converged (it was what production solved) | plateaus at ~3 %, as it must now |
| full-window force maximum | non-convergent start spike | order 2.03 |

The coupled levels were r = 1, 2, 4. The r = 8 level was not rerun because it takes about 30 min per variant.

## 6. Decisions left to you

1. **Production Rayleigh damping** (η_m = 1.2, η_k = 5e-5 → 6.3 % in B1). It is not based on material data, and with Vkin restored the aerodynamic damping is now present. Set it from measured damping or a target ratio, or keep it.
2. **Heathcote plate properties.** Table 1 of Heathcote et al. (2008) could not be accessed. The presets are approximate (`review/changes_validation.md` §6.6).
   - The inflexible two-rod estimate (EI ≈ 80 N·m²) predicts R ≈ 1.02 against the measured 1.13, which implies EI of about 7–10 N·m².
   - Provide the measured stiffness or natural frequency, or calibrate on one point.
3. **Added-mass factor.** The added mass is 2-D strip theory (`SOLID_ADDED_MASS_FACTOR = 1`). The 3-D reduction at aspect ratio 3 is a modelling choice.
4. **Unsteady force model.** `none` is the default. `bernoulli` has the right sign but about 2.5× the flat-plate added mass with one chordwise panel; use it only with that in mind.
5. **Γ relaxation.** 0.7 is a stability compromise (0.6° / 4.6° lag in B1 / T1). A smaller-lag alternative needs strong coupling or smaller particle cores.
6. **`verification/resolution/`:** your decision is still pending. Only a column-name compatibility fallback was added to `collect.py`.
7. **Runs not done here:**
   - the full Heathcote validation runs (command in section 2);
   - a production run with the new defaults. Expect a different twist sign under load (F4), about 10 % higher CL (N1) and wind-axis cd (F3), so earlier production plots are not comparable.
