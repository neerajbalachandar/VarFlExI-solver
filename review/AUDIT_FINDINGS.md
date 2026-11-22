# VarFlExI code audit: consolidated findings

Source: 127 findings in `audit_sorted.json` that survived adversarial verification. After merging duplicates there are **82 consolidated findings**, plus 2 findings dropped and 5 refuted sub-claims. Findings about `verification/mms` and `verification/mms_2` are excluded. `verification/resolution` has its own section at the end (F78-F82).

| Severity | Main body | verification/resolution | Total |
|---|---|---|---|
| High | 7 (F1-F7) | 0 | **7** |
| Medium | 26 (F8-F33) | 3 (F78-F80) | **29** |
| Low | 44 (F34-F77) | 2 (F81-F82) | **46** |
| **Total** | 77 | 5 | **82** |

**Severity rule.** Each merged entry takes the highest severity that a skeptic vote upheld. Where skeptics downgraded a claim (it was latent, standard practice, or no reported number was affected), the entry uses the lower severity and says why.

**Line numbers.** After the audit, MMS-related edits in the working tree changed four files: `fluid/src/runtime_callback.jl`, `fluid/src/setup.jl`, `fluid/src/execute.jl` and `solid/structural_solver.py`. For those files, locations give the current working-tree line first and the HEAD (1a3f507b) line in brackets, e.g. `fluid/src/runtime_callback.jl:102 [HEAD 318]`. I checked that none of these edits touches the production code paths the findings describe. All other files match HEAD.

## Most consequential

1. **F1**: The solid generalized-alpha integrator is unconditionally unstable as configured (spectral radius 1.375, about 37% growth per step). Any result produced with the current code is invalid. All existing figures predate this change.
2. **F2**: Structural motion never reaches the VLM no-penetration condition (FLOWUnsteady Vkin is always 0). The circulation solve sees no plunge or pitch-rate velocity, so there is no aerodynamic damping.
3. **F7**: The Heathcote heave validation cannot test the wet FSI response. The mass ratio is about 0.014, and there is no added mass and no plunge velocity in the fluid. A 14-20 deg phase lag comes from relaxation filters alone.
4. **F4**: Panel forces are transferred to the plate, and moment-conserved, at the 3/4-chord control point instead of the 1/4-chord Kutta-Joukowski point. This adds a spurious torsional moment F·c/2 per panel and makes the reported cm about -0.5·cl.
5. **F3**: "Lift/drag/cl/cd" are body-axis Fz/-Fx while AoA tilts the freestream. cd is overstated about 2.2x at 5 deg and includes induced drag with the wrong sign.
6. **F5**: Every `run_case.py` / `time_complexity.py` sweep rewrites `fluid_params.yaml` in a form the Julia parser cannot read, so the fluid crashes at startup. No sweep can currently be produced.
7. **F14**: The "work conservation" metric behind the README claim is an adjoint identity (about 1e-16 for any operator). It never sees the displacement the fluid actually uses.
8. **F16**: The kG, Re and stiffness validation sweeps set config keys no solver reads, so every case in a sweep is identical apart from its label.
9. **F6**: The time-complexity benchmark sums a column that does not exist and drops the VPM advance and solid wait. The reported cost is about 15% of the real per-step cost.

---

# HIGH

## Solid

### F1. Generalized-alpha integrator is unconditionally unstable (spectral radius 1.375)
**Severity:** High · **Category:** methodology · **Merged:** 2 reports
- **Where:** solid/utils/generalized_alpha_coefficients.py:13, :25, :36; config/solid_params.yaml:37-42; solid/structural_solver.py:263-264 [HEAD 237-238]; solid/utils/reisner_mindlin_model.py:30-31, 309-323; solid/elastodynamics_reisner_span.py:189-192; solid/elastodynamics_reisner_span_for_validation.py:191-194
- **What is wrong:** `intermediate(old,new,a) = a*old + (1-a)*new`, so alpha is the weight on the OLD state (Chung-Hulbert convention). Commit 1a3f507b did two things at once. It flipped `gamma = 0.5 + alpha_m - alpha_f`, and it set alpha_m = 0.5789 and alpha_f = 0.5263. Those values are `1 - alpha_CH`, the new-state (Jansen) weights for rho_inf = 0.9, and they are fed into the old-state averaging. That violates alpha_m <= alpha_f <= 1/2 and creates a parasitic root of -alpha_m/(1-alpha_m) = -1.375 at every frequency. `parameters_from_spectral_radius` returns the same wrong pair, and its comment calls the CH values "new-state". The `alpha_inf` key is never read.
- **Evidence:** I rebuilt the amplification matrix from the production helpers at dt = 0.0025. The spectral radius is 1.37500 at omega = 10 rad/s, 1.357 at 1e3 and 1.111 as omega goes to infinity. The correct CH pair (0.421, 0.474, gamma = 0.553) gives a radius of at most 1. In the real ReissnerMindlinModel, max|a| grows about 1.36x per step.
- **Impact:** Every coupled, validation or MMS run made with the committed config grows a spurious mode 1.375^n (about 7e13 after 100 steps). The run either diverges or is dominated by the parasite. Existing figures were made with the earlier (0.1, 0.2) scheme and do not represent the current code.
- **Fix:** Keep old-state averaging and use alpha_m = (2rho-1)/(rho+1), alpha_f = rho/(rho+1), gamma = 0.5 - alpha_m + alpha_f, beta = (1 - alpha_m + alpha_f)^2/4. Derive these from `alpha_inf` in all three solvers and the config. Add a unit test that the spectral radius is <= 1 and that the observed order is 2.

## Fluid

### F2. Structural motion never reaches the VLM boundary condition (Vkin is always 0)
**Severity:** High · **Category:** methodology · **Merged:** 1 report (+ part of [0])
- **Where:** fluid/src/runtime_callback.jl:259 [HEAD 515] (geometry applied at the end of the callback); FLOWUnsteady_vehicle_vlm.jl:133, :179, :306-311; FLOWUnsteady_simulation.jl:358-416; the same structure in fluid/fluid_validation_span_heave_viscous.jl
- **What is wrong:** The solid geometry is applied inside the runtime function at the end of step k. FLOWUnsteady takes its "previous" VLM snapshot in `nextstep_kinematic` at the start of step k+1, after the wing already holds the new geometry. So `Vkin = -(X_cur - X_prev)/dt = 0` at every control point, and the Gamma solve never sees dh/dt or the pitch rate. Only the change in normal direction enters. The KJ force post-processing does see structural velocity, because it is passed `previous_force_system`, which is snapshotted before the geometry update. So the circulation and the force use inconsistent kinematics.
- **Evidence:** In a throwaway check, moving the wing 1 mm between two `nextstep_kinematic` calls with dt = 0.01 should give Vkin_z = -0.1 m/s. It returned [0, 0, 0].
- **Impact:** Heave-induced angle of attack and aerodynamic damping are missing from Gamma. For the Heathcote case the peak dh/dt is about 0.2 m/s, an induced AoA of up to about 33 deg, and all of it is lost. Thrust, tip-amplitude, damping and flutter results are wrong, not just slightly off.
- **Fix:** After applying the geometry, write `-(X_new - X_old)/dt` into `system.sol["Vkin"]` (and the ApA/AB/BBp variants), or make precalculations use `previous_force_system`. Verify with prescribed plunge against Theodorsen or Garrick.

### F3. Reported lift/drag/cl/cd are body-axis Fz/-Fx while AoA tilts the freestream; cd overstated about 2.2x
**Severity:** High (reporting) · **Category:** reporting · **Merged:** 4 reports (one rated High by both skeptics; three downgraded to Medium; High kept because every drag number is affected)
- **Where:** fluid/src/runtime_callback.jl:102-103, 118-131 [HEAD 318-319, 335-346]; fluid/src/execute.jl:114 [HEAD 113] (`lift_N = f[3]`, `drag_N = -f[1]`); coupling/varflexi.py:109-128, 475-476; notebooks/convergence.py:177, 218-219; fluid/src/freestream.jl:9 (`Vinf = U[cos a, 0, sin a]`, wing not rotated)
- **What is wrong:** AoA is applied only by tilting Vinf, and the wing stays in the x-y plane. The code reports lift = sum Fz and drag = -sum Fx. In wind axes, L = Fz cos a - Fx sin a and D = Fx cos a + Fz sin a. The reported "drag" is therefore L sin a - D cos a: the projection of lift onto the body x-axis, with the true drag subtracted.
- **Evidence:** Repo-root coupling_history.csv, step 600: reported cd = 0.01607, wind-axis cd = 0.00733. CL²/(pi·AR) = 0.0057, so 0.0073 is the plausible value (e of about 0.78; the reported value implies e of about 0.36). The error in cl is below 0.2%.
- **Impact:** Every cd history, spanwise cd plot (`cd_*_time.pdf`, `cd_*_span.pdf`), cd column, `station_cd` and `drag_N` is a different quantity from its label. Drag-convergence plots mostly track changes in CL. For heave cases, thrust histories have the wrong sign and phase.
- **Fix:** Define D̂ = Vinf/|Vinf| and L̂ = rotate(D̂, +90 deg in x-z), and report F·L̂ and F·D̂ for totals and stations in runtime_callback.jl, execute.jl, varflexi.py and convergence.py. Alternatively, pitch the geometry instead of tilting Vinf, or rename the quantities to CN/CA.

## Coupling / transfer

### F4. Forces are placed, moment-conserved and used as the cm lever arm at the 3/4-chord control point, but the KJ force acts at the 1/4-chord bound vortex
**Severity:** High · **Category:** methodology (+ reporting) · **Merged:** 2 reports
- **Where:** coupling/utils/coupling_transfer.py:71, 137-145; coupling/utils/common_refinement_mesh.py:282-408; solid/structural_solver.py:231 [HEAD 205] (`COUPLING_ETA_CP = 0.75`); fluid/src/setup.jl:287 [HEAD 338] (`eta_chord_force = [eta_cp]`); fluid/src/runtime_callback.jl:119, 126-133 [HEAD 335, 342-349]; config/coupling_params.yaml (comment "preserve the control point's first moment"); FLOWVLM.jl:37-38 (pm = 3/4, pn = 1/4); FLOWUnsteady_processing_force.jl:178 (`vortices = 2:2`, AB only)
- **What is wrong:** FLOWUnsteady evaluates the KJ force on the AB bound vortex at pn = 1/4 chord (`include_trailingboundvortex = false`). The `Funs` term is spread over the panel from 1/4c to the TE. Nevertheless, (a) `cp_targets` are built at eta_cp = 0.75, and MC-CRM forces each panel's first moment to match a force at 0.75c, and (b) the fluid's `moment_y`, `station_my` and `cm` use `cp = (_xm, _zm)` (3/4c) as the lever arm for the whole station force. Every force is therefore placed 0.5c aft of where it acts. MC-CRM also leaves the leading 25% of the plate unloaded: 324 of 1296 nodes carry zero weight.
- **Evidence:** committed coupling_history.csv shows cm/cl = -0.49996 (step 2) and -0.5074 (step 600, cl = 0.2678, cm = -0.1359). A flat plate about the root quarter chord should give cm of about 0. Under uniform lift, the MC-CRM moment residual about cp_targets is 3e-15: it looks perfect, but it is conserved about the wrong point.
- **Impact:** Each panel applies a spurious torsional moment F_j·c/2 (0.12 m·F_j), which biases twist, effective AoA and heave/flutter response. The "moment-conservative" option is physically worse than plain CRM, which is 0.25c off. The reported cm is about -0.5·CL instead of about 0, `station_cm` about the LE is about -0.75·cl_sec instead of -0.25·cl_sec, and `station_moment_y_Nm` is 3x too large.
- **Fix:** Carry the force-application eta (0.25, or `_xn`/geometry_bv) in the payload. Build cp_targets, MC-CRM targets, wrench audits and the fluid lever arm from it, and use 3/4c only for kinematic collocation. Fail if the solid's and fluid's force eta differ (see F45).

## Scripts / sweeps

### F5. Every run_case.py / time_complexity.py sweep writes a fluid_params.yaml the Julia parser cannot read; the fluid crashes at startup
**Severity:** High · **Category:** methodology · **Merged:** 1 report
- **Where:** scripts/run_case.py:47-50, 94-96 (`yaml.safe_dump`); scripts/solver/time_complexity.py:89-91; fluid/src/FluidConfig.jl:29-51 (`load_simple_yaml`), :134-139 (`Float64.(get(fluid, "freestream_gradient", ...))`)
- **What is wrong:** `safe_dump` writes lists in block style (`freestream_gradient:` followed by `- 0` lines). The line-based parser skips lines without ':' and reads the key as an empty string, so `Float64.("")` throws a MethodError. The original hand-written flow-style YAML (`[0, 0, ...]`) parses fine.
- **Evidence:** Re-dumping the current configs with safe_dump and calling `load_configs` gives `MethodError: no method matching Float64(::String)`. results/parameter_sweeps does not exist.
- **Impact:** Every study driven through run_case (dt, dx_dy_solid, dy_fluid, pperstep, crm_rbf, validation/*) and every time_complexity run aborts when fluid.jl starts. No current sweep result can be produced, so the existing sweep plots come from older code (see F54, F73).
- **Fix:** Parse real YAML on the Julia side (YAML.jl), or dump with `default_flow_style=None`. Better, write per-case configs into the run directory and point run.sh at them via `VARFLEXI_CONFIG_DIR` instead of rewriting config/ in place.

### F6. Time-complexity benchmark totals are about 15% of the real step cost (missing column, untimed solid wait, zero setup times, double-counted fractions)
**Severity:** High · **Category:** evaluation · **Merged:** 6 reports
- **Where:** scripts/solver/time_complexity.py:44-47 (COMPONENT_COLUMNS), :243-251 (`sum_column`), :313-322; coupling/varflexi.py:326-372 (CSV header), :584-598 (setup times only in JSON); fluid/src/runtime_callback.jl:134 [HEAD 350] (`fluid_step_time` stops before the socket exchange); scripts/plot_coupling_diagnostics.py:422 (timing_scope.txt); notebooks/time_complexity_analysis.ipynb (COMPONENTS list); notebooks/readme.md:25-26
- **What is wrong:** `t_benchmark = fluid_interstep + fluid_callback`, but `fluid_interstep_time` is not a coupling_history.csv column (it is written as `fluid_advance_between_callbacks_time`). `sum_column` skips missing values, so that term is silently 0. `fluid_step_time` stops before the blocking exchange in which the solid solves, so the solid solve and geometry wait are in neither timer. The comment at :320-321 is wrong. `crm/rbf/geometry_rbf_setup_time` are read from CSV rows with default 0.0 but are written only to coupling_run_metadata.json. The solid/transfer/io sub-timers are divided by t_benchmark and plotted as additive fractions that sum to more than 1, and the notebook's COMPONENTS names columns the script never emits. timing_scope.txt says `fluid_interstep_time` differs from `fluid_advance_between_callbacks_time`, but they are the same variable (runtime_callback.jl HEAD :459-460).
- **Evidence:** plots/coupling_history_crm_crm_moment/summary.csv: fluid_step_time 7.67 s, fluid_advance 39.0 s, solid_solve 5.45 s per step. The benchmark would report about 7.7 s against about 52 s of real cost.
- **Impact:** t_benchmark_s, mean_step_s and frac_*, and every log-log exponent fitted in time_complexity_analysis.ipynb, leave out the rVPM/FMM advance (the cost that depends on particle count). setup_*_s is always 0.
- **Fix:** Read `fluid_advance_between_callbacks_time`, time the solid wait/geometry apply explicitly (or use consecutive coupling timestamps as a wall clock), read the setup times from coupling_run_metadata.json, report disjoint phases, and make sum_column raise on a missing column.

## Notebooks / validation

### F7. The Heathcote heave validation cannot reproduce the wet structural dynamics: no plunge velocity, no added mass, plus a 14-20 deg filter lag
**Severity:** High · **Category:** methodology · **Merged:** 1 report (cross-references F2, F24, F38)
- **Where:** fluid/fluid_validation_span_heave_viscous.jl:32-42 (vz computed, never returned), :135 (rho = 998), :172 (vlm_rlx = 0.35), :182 (FLUID_FORCE_RELAX = 0.8), :306 (Simulation with Vref = 0); solid/elastodynamics_reisner_span_for_validation.py:23, 186, 248 (heave only as a solid Dirichlet BC); coupling.py:12 (FORCE_RELAX = 0.2)
- **What is wrong:** The case runs in water (U = 0.3 m/s, c = 0.1 m) with a 1 mm plate (areal mass 1.1 kg/m², against a 2-D added mass rho·pi·c/4 of about 78 kg/m², about 71x larger). Added mass therefore sets the response that Fig. 4/5 measure. The plunge exists only as a solid BC. The fluid maneuver is dead (Vref = 0), and Vkin is zero (F2), so the circulation sees no plunge velocity, and nothing in the model is non-circulatory or added-mass. The KJ post-processing does see the structural velocity (a correction to the original claim, see "Refuted sub-claims"). The single-pass explicit coupling applies cascaded relaxations (0.2, 0.8, vlm_rlx 0.35), which act as IIR low-pass filters on the load history.
- **Evidence:** In-vacuo f1 is about 9.3 Hz. The wet f1 is about 9.3/sqrt(72), roughly 1.1 Hz, against a forcing of 1.81 Hz at kG = 1.9. The model puts the first mode about 5x above the forcing, while the real plate is near or below resonance. At dt = 0.005 and f = 1.81 Hz, the filter chain alone gives gain 0.97 and phase -13.6 deg, or -19.6 deg with vlm_rlx.
- **Impact:** The Fig. 4 and Fig. 5(a)/(b) comparisons test an in-vacuo plate driven at its root, plus a numerical phase lag comparable to the measured lags. Any agreement must come from tuning, and the kG trend driven by approach to wet resonance cannot be reproduced for the right reason.
- **Fix:** Fix F2, drive the rigid heave consistently in the fluid and the solid, and add or verify a non-circulatory term, or state explicitly that the model cannot capture it. Use strongly coupled sub-iterations (IQN-ILS/Aitken within a step) with relaxation 1 for this low-mass-ratio case.

---

# MEDIUM

## Solid

### F8. The aerodynamic load enters at the wrong time level for generalized-alpha, so the scheme is first order in time
**Severity:** Medium · **Category:** methodology · **Merged:** 2 reports
- **Where:** solid/structural_solver.py:566 [HEAD 540] (`rhs.axpy(load_factor, ext_force_vec)`), :798-801 [HEAD 811-824]; coupling/varflexi.py:375-519 (step ordering); solid/utils/reisner_mindlin_model.py:309-331
- **What is wrong:** Inertia is evaluated at a_{n+1-alpha_m} and internal/damping force at the alpha_f stage. The external load is added unweighted, and it is actually F(t_n): the fluid force for solid step n to n+1 is computed at fluid time t_n, on the t_n geometry. Consistent generalized-alpha needs F_{n+1-alpha_f} = alpha_f·F_n + (1-alpha_f)·F_{n+1}, or an extrapolated load. Without it the load lags by about (1-alpha_f)·dt.
- **Evidence:** Scalar test with the correct CH scheme on x'' + 4x = sin t: applying the end-of-step load gives order 0.90-0.98, and the stage-weighted load gives order 2.00. The new working-tree MMS hook documents the same fact: "the force received for t_n to t_(n+1) was computed by the fluid at t_n".
- **Impact:** The phase and amplitude of the structural response carry an O(dt) error, and any temporal-order study of the coupled solver can show at most first order. (Skeptics: this is the normal behaviour of a conventional serial staggered scheme. The error is in expecting second order and not documenting it.)
- **Fix:** Document the scheme as first-order serial staggered, or keep F_n and use a predictor or extrapolated load at t_{n+1-alpha_f}, or sub-iterate. Verify the observed order.

### F9. The interface-node-to-solid-DOF map is scrambled at the tip/LE corner
**Severity:** Medium · **Category:** methodology · **Merged:** 2 reports (skeptics downgraded from High: 3 of 1296 nodes affected)
- **Where:** coupling/utils/coupling_transfer.py:163-185 (ids from `V.sub(1).collapse().tabulate_dof_coordinates()`), :658-674 (`add_nodal_forces_to_rhs_plate` / `get_nodal_displacements_plate`); solid/utils/reisner_mindlin_model.py:386-390 (`V.sub(i).dofmap().dofs()`); solid/structural_solver.py:798-833 [HEAD 811-907], :978 [HEAD 1045-1057]
- **What is wrong:** `interface_node_ids` index the collapsed w-space but are used to index the sorted mixed-space DOF lists `dofs_u_x/u_y/w`, whose order differs. Nothing checks that the coordinates agree.
- **Evidence:** On the production 15x80 P2 mesh, u_x maps correctly, but 3 interface nodes are wrong for u_y and w. For example, (0, 0.948) maps to (0.016, 0.96), and one maps to an edge-midpoint DOF. The same 3 nodes are wrong at 8x40, 10x60 and 30x160. The tip-LE w error is 4.0e-3, about 100x the CRM operator error.
- **Impact:** Tip-corner loads go to the wrong DOFs, and the tip LE geometry sent to the fluid reads w from the wrong nodes, at the most loaded and most deflected point. The wrench and work audits use the intended coordinates, so they cannot detect this, and refinement studies see a non-converging local error.
- **Fix:** Map each component to parent DOFs by coordinate (KD-tree on `V.tabulate_dof_coordinates()[V.sub(k).dofmap().dofs()]`, or `collapse(True)` maps) and assert that coordinates agree to 1e-12.

## Fluid

### F10. The unsteady circulation force (Funs) is added with the opposite sign to unsteady Bernoulli
**Severity:** Medium · **Category:** methodology · **Merged:** 1 report (one skeptic rated High)
- **Where:** fluid/src/runtime_callback.jl:49-54 [HEAD 264-270]; FLOWUnsteady_processing_force.jl `calc_aerodynamicforce_unsteady` (`Ftot -= rho*dGammadt*cross(Ap-A, B-A)`); fluid/fluid_validation_span_heave_viscous.jl (same add-back)
- **What is wrong:** n = cross(Ap-A, B-A) = +z, and positive Gamma gives positive KJ lift, so an increasing Gamma gives a downward Funs. Unsteady Bernoulli (Katz & Plotkin Eq. 13.37, ΔL = rho[... + ∂Γ/∂t]ΔS) gives an upward one. FLOWUnsteady leaves this term out of Ftot by default, and the repository adds it back.
- **Evidence:** At the impulsive start the step-1 cl is -2.04. It should be a positive spike.
- **Impact:** The added-mass-like part of every unsteady load (heave, gust, start-up) appears reversed. That changes the lift/thrust phase and magnitude sent to the structure.
- **Fix:** Verify on a high-AR plunging plate against Theodorsen or Wagner. If confirmed, flip the sign when adding Funs, or compute the term in-house with the ring-oriented normal.

### F11. The first coupled step sends a dt-dependent impulsive load (lift -64.7 N against about +12.5 N steady)
**Severity:** Medium · **Category:** methodology/evaluation · **Merged:** 2 reports
- **Where:** fluid/src/setup.jl:118-119 [HEAD 156-157] (`previous_force_system` starts with Gamma = 0); fluid/src/runtime_callback.jl:42-54 [HEAD 259-270]
- **What is wrong:** At T = 0, Funs = -rho(Γ1 - 0)/dt·A. That is a spurious impulse that scales as c/(U·dt) relative to the KJ force and is passed unfiltered to the solid.
- **Evidence:** Predicted cl1 = 0.377·(1 - 0.24/(15·0.0025)) = -2.04, and the committed CSV shows cl = -2.037, lift = -64.7 N, against +12.49 N at step 2. The step-2 force "relative error" is 6.16.
- **Impact:** The structure is kicked at t = 0 with a load about -5.4x the steady lift that grows as 1/dt. This contaminates start-up, energy histories and every dt-refinement study.
- **Fix:** Initialise previous_force_system with the first solved Gamma (skip Funs at step 1), or ramp the onset. The new MMS path does the equivalent, but the production path does not. Report KJ and unsteady parts separately.

### F12. Time labels are off by one dt across outputs, and coupling_history rows mix three time levels
**Severity:** Medium · **Category:** reporting · **Merged:** 3 reports (the main report was downgraded from High)
- **Where:** coupling/varflexi.py:385 (`time = step*dt`), :392-404, :556-558; fluid/src/execute.jl:87 [HEAD 86] (`time_value = step_hist[k]*dt`); fluid/src/runtime_callback.jl:270 [HEAD 526] (`return step >= nsteps`); notebooks/convergence.py:171, 222; notebooks/fluidfid_analysis.py:184
- **What is wrong:** FLOWUnsteady calls the runtime function for i = 0..nsteps with T = i·dt, so callback k runs at T = (k-1)·dt, while the coupler and the fluid diagnostics CSV label it k·dt. In coupling_history row k, the loads are from t_{k-1}, the solid timing and cp_geometry metrics are from solid step k-1 (NaN in row 1, and the last solid step is never logged), and the incremental-work metrics are from step k. The run stops at ttot - dt. The station CSV and JSONL use the correct `fluid_time_s`.
- **Evidence:** In the JSONL, (step, time, fluid_time_s) = (1, 0.01, 0.0) and (2, 0.02, 0.01). The same solid solve (10.82 s) appears in row 1 as a wait and in row 2 as a solve.
- **Impact:** Loads are shifted +dt against displacements, which creates a spurious phase lag. dt-sweep overlays are shifted by different amounts, which looks like a dt-dependent phase. Per-step cost tables pair fluid step k with solid step k-1.
- **Fix:** Write `fluid_time_s`/`solid_time_s` explicitly and use them, put solid metrics in the row of the step that produced them (or a separate solid CSV), and run nsteps+1 callbacks or document the mapping.

### F13. Solid displacements sampled at panel midpoints are applied to VLM nodes, and the geometry "residual" measures this offset
**Severity:** Medium · **Category:** methodology/evaluation · **Merged:** 2 reports
- **Where:** fluid/src/geom_update.jl:14-29 (`idx = min(i, m)`); fluid/src/payload_decoder.jl (`extract_le_te_cp_bv` at midpoint etas); coupling/varflexi.py:492 (transfer_metrics); fluid/src/runtime_callback.jl:33-40 [HEAD 249-256]
- **What is wrong:** u_le/u_te/u_bv are sampled at panel-midpoint etas, but node i (the inboard edge of panel i) receives panel i's midpoint value. The root node (y = 0) is not clamped, and the tip node gets the b - dy/2 value. The geometry-transfer residual then compares solid midpoint LE/TE with fluid node LE/TE, a constant Δy = dy/2.
- **Evidence:** In the n_span = 16 smoke run, the geometry residual is 0.1697 = 0.96/sqrt(32) at every step, and the relative error stays at 5.4% while the displacement changes.
- **Impact:** This is an O(dy) geometric error (tip under-deflected by about 1/n, root not clamped) that limits spatial order to 1. `geometry_transfer_relative_error` is set by indexing, not by transfer accuracy.
- **Fix:** Sample LE/TE/BV at the m+1 node etas, and keep midpoint etas only for CPs and forces. Compare CP with CP, or interpolate to node positions, in the metric.

## Coupling / transfer

### F14. The "work conservation" metric is an adjoint identity (about 1e-16 for any operator) and never sees the geometry the fluid uses
**Severity:** Medium · **Category:** evaluation · **Merged:** 6 reports
- **Where:** coupling/utils/coupling_transfer.py:408-453 (`cp_displacements_for_force_work`, `incremental_work_metrics`); coupling/utils/common_refinement_mesh.py:271-279; coupling/utils/rbf_transfer.py:78-83; solid/structural_solver.py:832-850 [HEAD 901-918]; scripts/plot_coupling_diagnostics.py:134 (plots 01/02 "Discrete virtual-work audit"); notebooks/crm_rbf_analysis.ipynb:238 ("Energy Conservation Error", work_cons.pdf); README.md:6 ("ensures strong work conservation")
- **What is wrong:** Wf = (T du)·F and Ws = du·(Tᵀ F), where T is by construction the transpose of the load operator: Cᵀ/A for CRM and MC-CRM (only C changes), and the same nbr_w for RBF. Wf ≡ Ws for any du and F. The docstring itself says it is "deliberately not the aerodynamic geometry reconstruction". The fluid actually receives geometry from a different operator (LE/TE edge CRM or geometry RBF, then the eta_cp blend), one step later. The CRM force and moment residuals are also zero by construction (partition of unity and the moment constraint). The README also lists two methods, while the default is a third (MC-CRM).
- **Evidence:** Over all 600 rows, the max relative work error is 3.1e-15. The mixed CRM-RBF run shows 7.3e-17 while its moment error is 0.118. Measured with the actual LE/TE geometry under a test field, the fluid-side work differs from Ws by +15.2% (plain CRM), 2.7e-5 (MC-CRM) and 2.2e-4 (RBF), and by -26.5% at the KJ point.
- **Impact:** Every work-conservation plot, summary row and the notebook CRM-vs-RBF "energy" comparison shows round-off. None of them can distinguish conservative from non-conservative coupling, so the README claim is unsupported.
- **Fix:** Compute ΔW_f = Σ F·Δx_fluid, using the displacement the fluid actually applied at the force point and time level, against ΔW_s = f_s·Δu_s, accumulated over time. Keep the identity only as an "operator adjointness check", and update the README.

### F15. The "RBF" displacement transfer is a non-interpolating Shepard filter between nearly coincident point sets
**Severity:** Medium · **Category:** methodology · **Merged:** 1 report
- **Where:** coupling/utils/coupling_transfer.py:85-100 (LE/TE stacked in one source set), geometry_common_targets (xi_eps = 1e-6); coupling/utils/rbf_transfer.py:28-57 (row-normalised Wendland weights, nearest-node fallback at :51-54)
- **What is wrong:** The field is sampled at LE/TE (offset 1e-6c) and then "interpolated" to the same LE/TE points with row-normalised kernel weights. No RBF system is solved, so the map does not reproduce nodal values (the correct map is the identity) or linear fields. With a radius of at least the chord, LE targets also average TE samples, which removes twist. A fixed k-neighbour truncation changes the operator with h, and an empty radius silently falls back to the nearest node.
- **Evidence:** The tip-LE w error is -6.3e-3 (0.6%) at rbf_radius = 0.03 and -2.7e-2 (2.5%) at 0.08, against 3.9e-5 for CRM. The error is one-sided and always under-deflects.
- **Impact:** CRM-vs-RBF comparisons attribute an implementation smoothing error to "RBF", and the RBF geometry is only first-order accurate at the tip.
- **Fix:** Use the identity sampling of LE/TE, or a true RBF interpolation (solve Φa = u with linear augmentation). Keep LE and TE in separate sets, use radius-based queries, and raise instead of falling back.

## Scripts / sweeps

### F16. The kG, Re and stiffness sweeps set config keys no solver reads, so all cases are identical
**Severity:** Medium · **Category:** methodology · **Merged:** 5 reports (downgraded from High: the sweeps currently crash anyway, F5)
- **Where:** scripts/validation/kG.py:30 (`reduced_frequency`); scripts/validation/Re.py:26 (`Re`); scripts/validation/stiffness.py:26 (`material.E`); scripts/run_case.py:53-60 (`apply_update` creates any key), :134-147; solid/structural_solver.py:256 [HEAD 230] (reads top-level `E`); fluid/src/FluidConfig.jl:99 (reads `nu`, never `Re`); scripts/validation/Sr.py, ramp.py (empty)
- **What is wrong:** `reduced_frequency` and `Re` are read nowhere. The production fluid has no heave kinematics at all; heave exists only in the separate validation driver, with kG hard-coded to 1.90. `material.E` becomes a new nested key, while the solid reads the top-level E = 5e9. viscous_scheme is `none`, so even a correct Re sweep would not change the physics. run_case accepts unknown keys silently.
- **Impact:** The 8 kG cases, 3 Re cases and 3 E cases would all be the same baseline static-AoA run under different labels, and the copied run configs make them look correct.
- **Fix:** Make run_case reject keys that are not in the target config. Use `E` directly; map Re to nu/vinf and kG to a frequency the solver consumes (or route kG to the heave driver). Echo the realised values in the run manifest.

### F17. dt and particles/step sweeps also change the VPM core size and spacing but are presented as temporal / wake-resolution convergence
**Severity:** Medium · **Category:** methodology · **Merged:** 3 reports (skeptics: tying sigma to the shed spacing at fixed lambda is standard rVPM practice; the defect is the labelling and the unresolved coarse case)
- **Where:** fluid/src/setup.jl:23 (`sigma = lambda*U*dt/p`), :150 [HEAD 192] (rmv_strength), :144-146 (particle budget); scripts/solver/dt.py:14 (`[0.05, 0.01, 0.001]`); scripts/solver/pperstep.py:17 (`[2]` only); notebooks/convergence.py:17; time_complexity dt/pperstep sweeps
- **What is wrong:** Each dt or p case also changes the release spacing U·dt/p, sigma, the pruning thresholds and the particle count. The sweep is a combined space-time refinement, yet the plots label it "dt = x" as temporal convergence. At dt = 0.05, sigma = 0.53 m (2.2 chords, more than half the span), so that case is unresolved. pperstep.py currently runs a single value.
- **Impact:** The plots in notebooks/plots/convergence/dt/*.pdf and plots/tip_disp_dt_* and tip_disp_pperstep_* cannot be read as a time-step error. An apparent order is not a temporal order.
- **Fix:** Label these as combined refinement paths (fixed lambda), drop or flag unresolved levels, scale p with 1/dt if a pure-dt study is wanted, and restore the pperstep levels.

### F18. The time-complexity scaling axes are wrong: the "spatial" sweep never changes the solid mesh, and the DOF count is 6.4x too small
**Severity:** Medium · **Category:** evaluation · **Merged:** 4 reports (the "n_particles always NaN" sub-claim was refuted and removed)
- **Where:** scripts/solver/time_complexity.py:361 (`ny = max(n, base ny)`), :411 (defaults 20, 40, 80), :271 (`3*(nx+1)*(ny+1)`); solid/utils/reisner_mindlin_model.py:68-72; notebooks/time_complexity_analysis.ipynb (`plot_metric('spatial','n_structural_dof', loglog)`); notebooks/readme.md:4
- **What is wrong:** With base ny = 80, every spatial case has ny = 80 and nx = 15; only the fluid n_span changes. The plate uses 5 P2 fields, so dim V = 5(2nx+1)(2ny+1) = 24,955, not 3,888.
- **Impact:** The "structural" scaling plot has one x-value, so fit_power_law returns None, and any exponent shown is a fluid panel-count effect. Cost-per-DOF values are off by 6.4x.
- **Fix:** Refine nx and ny explicitly (or run separate fluid and solid sweeps), log `V.dim()` from the solid, and plot the fluid sweep against n_span.

## Notebooks / validation

### F19. Validation drivers hard-code kG = 1.90, Tramp = 3/f and the output folder; the notebook kG cases cannot be reproduced and are normalised with kG = 1.82
**Severity:** Medium · **Category:** methodology · **Merged:** 3 reports
- **Where:** solid/elastodynamics_reisner_span_for_validation.py:221-229 (kG = 1.90), :246 (Tramp = 3/freq; the comment says "one period"), :887 (results_KG9_inflex); fluid/fluid_validation_span_heave_viscous.jl:17-21, 41, 306 (kG = 1.90, dead maneuver, Vref = 0); notebooks/validation_plots.ipynb (KG1..KG9 = 0.3..1.9 dict, TIPDISP_KG = 1.82); notebooks/validation_ramp.ipynb:1 (K_G = 1.82; T, 3T, 5T labels); scripts/validation/kG.py:30; scripts/validation/ramp.py (0 bytes)
- **What is wrong:** No code varies kG, the ramp or the output directory. Every case requires a manual source edit (commit 736c4563 changed kG 1.82 to 1.90 and Tramp 1/f to 3/f), and nothing records kG, the frequency or Tramp in the outputs. The fluid's printed "validation frequency" comes from its own hard-coded kG and is unused; the actual heave comes from the solid BC. kG.py uses different values and names, and launches the coupled solver rather than these drivers.
- **Impact:** No amplitude-ratio, phase or ramp point is reproducible or traceable. A run of the current code (kG = 1.90) normalised with kG = 1.82 has a t/T axis 4.4% off, which drifts about 0.08 periods (about 30 deg) over the two-period window.
- **Fix:** Expose kG, a_root/c, Tramp and the output directory as config/env inputs to both drivers, write them to a metadata file, and have the notebooks read T from that metadata and assert that it matches the experimental figure's kG.

### F20. The tip phase is never compared with Heathcote Fig. 5(b), and its sign is the opposite of "lag"
**Severity:** Medium · **Category:** evaluation · **Merged:** 1 report (downgraded from High)
- **Where:** notebooks/validation_plots.ipynb:1628-1637 (`phase_diff = phi_tip - phi_root`), :2150-2197 (axis "Tip phase lag, phi_tip - phi_root"); notebooks/dataset/Fig5(b)_*.csv (only printed, in cell 3)
- **What is wrong:** With z = A sin(wt + phi), a positive phi_tip - phi_root means the tip leads, yet the axis is labelled "lag", and Heathcote plots lag as positive. The Fig. 5(b) data are never overlaid.
- **Evidence:** Simulated flexible phase is +0.07 to +0.32 deg (a lead), against a measured 2.2-25 deg lag. Inflexible: +0.002 to +0.04 deg against 0.5-4.3 deg.
- **Impact:** tip_phase_vs_reduced_frequency.pdf implies a phase validation that was never done. The model predicts essentially no lag, a discrepancy of about two orders of magnitude (consistent with F2/F7).
- **Fix:** Define lag = wrap(phi_root - phi_tip), overlay the Fig5(b) data, and report the discrepancy.

### F21. The Fig. 4 tip-displacement overlay is not phase-referenced to the root motion
**Severity:** Medium · **Category:** evaluation · **Merged:** 1 report (downgraded from High)
- **Where:** notebooks/validation_plots.ipynb:2244 (window `t_end - 2T`, t/T reset to the first sample), :2451, :2604 (experimental data plotted "No Shift")
- **What is wrong:** The window's t/T = 0 falls at an arbitrary phase of the root cycle. Heathcote's t/T = 0 is root top-dead-centre.
- **Evidence:** With t_end = 15 s and T = 0.5754 s, t_start/T = 24.07, so the simulated root peaks at t_nd of about 0.93: an offset of about 0.07T (about 25 deg), comparable to the flexible-tip lag being validated.
- **Impact:** Phase agreement or disagreement in tip_displacement_kg182_validation.pdf is a windowing artefact.
- **Fix:** Start the window at a fitted root maximum (set t/T = 0 there), or plot against omega·t mod 2pi referenced to the prescribed heave.

### F22. validation_plots_additional divides the reference t/T by T again and aligns it by hand
**Severity:** Medium · **Category:** evaluation · **Merged:** 1 report (downgraded from High)
- **Where:** notebooks/validation_plots_additional.ipynb:249 (missing reference path), :333 (`t_ref / Tcycle`), :339 (`shift_cycles = 3.2`)
- **What is wrong:** The digitised data are already in t/T (0 to 1.965, period about 0.98). Dividing by 0.5754 s stretches each period to 1.74T, and a hand-set 3.2-cycle shift then aligns the result inside the ramp transient. `read_csv` defaults turn the first data row into the header. The stored outputs come from a different BASE and FIG_DIR than the code shows.
- **Impact:** tip_displacement_reference_comparison.pdf shows neither frequency nor phase agreement in any meaningful sense (the saved PDF visibly shows a 1.75T reference period).
- **Fix:** Drop the division, use `header=None` with dataset/Fig4_Flexible.csv, compare after the ramp, and reference phase to the root motion.

### F23. The start-up ramp falls inside the harmonic-fit window at low kG
**Severity:** Medium · **Category:** methodology · **Merged:** 1 report
- **Where:** notebooks/validation_plots.ipynb:1585 (last min(5, floor(t/T)) cycles); solid/elastodynamics_reisner_span_for_validation.py:246 (Tramp = 3/f)
- **What is wrong:** At kG = 0.3 the window starts at 1.04 s and the ramp ends at 10.47 s. At kG = 0.5 the window starts at 4.53 s and the ramp ends at 6.28 s.
- **Evidence:** Fitted root amplitude is 0.01204 (kG 0.3) and 0.01737 (kG 0.5), against the prescribed 0.0175.
- **Impact:** The first two amplitude-ratio and phase points are biased by the transient.
- **Fix:** Start the fit at max(Tramp + several T, t_end - nT), run long enough for at least 5 post-ramp cycles, and flag cases that have too few.

### F24. The legacy root coupling.py (the Heathcote path) defaults to FORCE_RELAX = 0.2 and always writes to a KG9 folder
**Severity:** Medium · **Category:** methodology · **Merged:** 1 report
- **Where:** coupling.py:12, :81, :227-248; fluid/fluid_validation_span_heave_viscous.jl:182-183
- **What is wrong:** In a non-iterated scheme, 0.2 (server), 0.8 (fluid force) and 0.8 (fluid geometry) are cascaded temporal filters. The output path is hard-coded to results/results_KG9_inflex/coupling, so other cases overwrite or mislabel it. Its "force_residual" is the step-to-step increment, and its "Aitken-like" rule is heuristic (F44).
- **Evidence:** At kG = 1.9 and dt = 0.005, |H| = 0.969 with -13.6 deg phase from the filters alone.
- **Impact:** Heathcote amplitude and phase are biased by about 3% and about 14 deg unless the environment was overridden, and results can collide in one folder.
- **Fix:** Retire coupling.py in favour of coupling/varflexi.py, or at least default every relaxation to 1 and derive the output directory from the case.

### F25. The fluid validation diagnostics CSV header is multi-line and mislabels columns
**Severity:** Medium · **Category:** reporting · **Merged:** 1 report
- **Where:** fluid/fluid_validation_span_heave_viscous.jl:660-665 (header) vs :944-958 (row)
- **What is wrong:** The header is a multi-line string (5 lines), and its 12 names do not match the 12 values. "moment" is actually ||F||, "forceNorm" is Ct, and "sigmaMax/sigmaMean" are the force/geometry increments.
- **Impact:** pandas reads the first line as the header and shifts the rest into data, and plots show the wrong quantities.
- **Fix:** Write a single-line header in row order.

### F26. The validation thrust/Ct history is never saved, and tip/root displacements are mis-timed and mis-located
**Severity:** Medium · **Category:** evaluation · **Merged:** 1 report
- **Where:** fluid/fluid_validation_span_heave_viscous.jl:854-864, 929-936, 1044 (hcat)
- **What is wrong:** thrust/Ct are pushed nsteps times but time only nsteps-1 times, so the final `hcat` throws DimensionMismatch and thrust_coefficient_history.csv is never written. root_z/tip_z are read after the geometry update (the T+dt state, labelled T) at `_zm[1]`/`_zm[end]`: the 3/4-chord CPs of the end panels, not the root and tip. Ct uses relaxed forces and has no parasitic drag.
- **Impact:** No Ct series exists for the Heathcote comparison, and fluid-side amplitudes and phases are biased by one dt, half a panel and the pitch contribution.
- **Fix:** Record all quantities at the same instant, use nodes at y = 0 and y = b, size the arrays identically, and add viscous drag before comparing thrust.

### F27. The convergence scripts compute no error norm, observed order, Richardson extrapolation or GCI
**Severity:** Medium · **Category:** methodology · **Merged:** 1 report (downgraded from High)
- **Where:** notebooks/convergence.py:478-490 (`run_setting` only plots); notebooks/discretization_analysis.py; scripts/solver/dt.py:14
- **What is wrong:** There are only visual overlays. Refinement ratios are not constant (dt 0.05, 0.01, 0.001 gives r = 5 and 10, plus 0.0005 in the stale plots), which rules out a standard three-level order estimate.
- **Impact:** Convergence claims rest on how the curves look, and non-convergence such as a persistent phase drift cannot be detected.
- **Fix:** Interpolate onto a common time grid, compute L2/Linf differences against the finest or extrapolated level, use a constant ratio, and report p and GCI in a table.

### F28. "Tip force" compares the force on one panel, which scales as 1/n_span, across an n_span sweep
**Severity:** Medium · **Category:** evaluation · **Merged:** 1 report (downgraded from High)
- **Where:** notebooks/fluidfid_analysis.py:142-158, 338-422; notebooks/convergence.py:216-220, 344-355
- **What is wrong:** `grid[-1].sum()` is the force on the outermost strip, in N. Its width is 0.048 m at n_span = 20 and 0.0048 m at 200, and its position moves toward the tip.
- **Impact:** The overlay and subplot PDFs of ||F_tip|| [N] show a 10x spread that comes from discretisation alone.
- **Fix:** Plot force per unit span, a sectional coefficient at a fixed eta, or integrated loads (total lift, root bending moment).

### F29. nonlinear_analysis uses a hard-coded 0.7 Hz "gust" for Poincaré sampling and work per cycle
**Severity:** Medium · **Category:** methodology · **Merged:** 1 report (downgraded from High)
- **Where:** notebooks/nonlinear_analysis.py:327-332, 409-416, 677-683, 691
- **What is wrong:** `args.gust_frequency` (default 0.7) is used even though the run's `freestream_frequency_hz` is read (it is 0 for the baseline, so there is no gust at all) and used only for metadata. `gust_amplitude` is not a config key, so it is always NaN.
- **Impact:** For any run not forced at exactly 0.7 Hz, the Poincaré maps and *_work_per_gust_cycle values are sampled at the wrong period, and a periodic response can look quasi-periodic or chaotic.
- **Fix:** Use each run's saved frequency, refuse to compute these metrics when it is 0, and parse `freestream_oscillation` for the amplitude.

### F30. Particle-field snapshot times use the CLI --dt (default 0.001 s) instead of the run's dt
**Severity:** Medium · **Category:** evaluation · **Merged:** 1 report (downgraded from High)
- **Where:** notebooks/nonlinear_analysis.py:613-615, 692
- **What is wrong:** `pt = N*args.dt`, while the baseline dt is 0.0025 s and FLOWVPM stores the exact time in `h5['t']`.
- **Impact:** All flow-metric time axes (enstrophy, circulation, wake length, Q, probes) are compressed 2.5x and misaligned with load and structure histories.
- **Fix:** Read `h5['t']`, or the run's saved coupling_params.yaml.

### F31. Force-displacement loops, the phase lag and the "loop work" are one step apart, have the wrong units, and the phase comment is inverted
**Severity:** Medium · **Category:** evaluation · **Merged:** 1 report
- **Where:** notebooks/nonlinear_analysis.py:388-407
- **What is wrong:** Tip w is interpolated at `step*dt` while the loads are from `(step-1)*dt` (F12), a bias of 2·pi·f·dt (9 deg at 10 Hz). `scipy.signal.csd(x, y)` gives positive values when the force LEADS, but the comment says "lags" (a test with a 0.3 rad lag gives -0.30). `trapz(lift, tip)` has units of J, not "J/m", is not the interface work, and includes the start-up transient.
- **Impact:** The reported phase has the opposite meaning to its documentation, which flips any energy-input interpretation. Loop work is mislabelled and biased.
- **Fix:** Use `fluid_time_s` for the loads, document the phase as positive meaning force leads, label the integral in J, and use the solid's Wf/Ws columns for the actual work.

### F32. Dominant-frequency and stationarity spectra are far coarser than the frequencies of interest
**Severity:** Medium · **Category:** methodology · **Merged:** 1 report
- **Where:** notebooks/nonlinear_analysis.py:118 (drops NaNs), :121 (`nperseg = min(4096, len)`), :343-346, :373-385, :444
- **What is wrong:** For fewer than 4096 samples this is a single periodogram. The baseline gives df = 1.11 Hz (window spectra about 4.4 Hz). The load spectra and burst thresholds include the impulsive start, and dropping NaNs compresses the time base.
- **Evidence:** A 7 Hz sine is reported as 6.67 Hz and a 0.7 Hz sine as 1.11 Hz.
- **Impact:** Dominant frequency, window frequencies and Strouhal are quantised to 1-4 Hz bins and biased by the transient, and "non-stationarity" can be bin jitter.
- **Fix:** Apply the transient cut everywhere, average several segments or zero-pad and interpolate the peak, report df, and never drop samples from a uniform series.

### F33. Flow-field time histories mix physics with a 90x resolution change on an expanding 32³ grid
**Severity:** Medium · **Category:** methodology · **Merged:** 1 report
- **Where:** notebooks/analysis.ipynb:4594 (domain-mean RMS), cell 7 and cell 12 outputs
- **What is wrong:** The grid tracks the cumulative particle bounding box, so it grows from 0.27x1x0.02 m to 23.7x1.7x2 m and dx grows from 0.0084 to 0.74 m (dx/sigma = 308). Vorticity RMS, enstrophy and Q-volume fraction are computed over this changing box at changing resolution.
- **Impact:** Trends in eulerian_diagnostics_vs_time.png and flow_field_diagnostics.csv reflect grid dilution, not wake evolution.
- **Fix:** Use a fixed near-wake control volume with fixed spacing at or below sigma.

---

# LOW

## Solid

### F34. E_tot is labelled a total energy but omits the external work, so it is neither conserved nor a balance (and the "relative drift" divides by step-1 energy)
**Severity:** Low · **Category:** reporting · **Merged:** 2 reports
- **Where:** solid/structural_solver.py:965-966 [HEAD 1030-1034]; solid/utils/reisner_mindlin_model.py:380-384; solid/elastodynamics_reisner_span.py:1079-1082; solid/elastodynamics_reisner_span_for_validation.py:1429-1442; notebooks/nonlinear_analysis.py:497-500
- **What is wrong:** E_tot = E_elas + E_kin + E_damp_acc with no cumulative W_ext. The damping work uses the right-endpoint velocity, not the stage velocity, and algorithmic dissipation is ignored. `total_energy_relative_drift = (E_end - E_first)/E_first` measures aerodynamic input divided by a near-zero step-1 energy.
- **Impact:** E_tot growth can be misread as an energy-conservation failure, or as a transfer-scheme effect, and a real coupling defect (or F1's instability) cannot be separated from physical input.
- **Fix:** Accumulate W_ext (trapezoidal, using the applied nodal vector) and report E - E0 - W_ext normalised by max|W_ext|. Drop the relative-to-initial metric.

### F35. surface_strain_max uses membrane strain only, while surface_strain_rms includes bending
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** solid/structural_solver.py:930-944 [HEAD 999-1011]; solid/utils/reisner_mindlin_model.py:359-378
- **What is wrong:** "max" is the largest DG0 cell-average Frobenius norm of the membrane strain alone. "rms" uses eps_mem ± h/2·kappa.
- **Impact:** For a bending-dominated plate, peak strain is underestimated (it can come out below the rms), and the two columns are not comparable.
- **Fix:** Take the max of eps_top/eps_bottom at quadrature points, or rename the column.

### F36. Reported Newton relative residual and iteration statistics are misleading
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** solid/structural_solver.py:608 [HEAD 579-589], :718-719 [HEAD 689-696]
- **What is wrong:** The stats come from the last load stage only, relative to that stage's own r0. A stage that converges by atol at iteration 0 reports r_rel = 1.0. The norm mixes N and N·m rows.
- **Impact:** Converged steps show a relative residual of about 1, so solver-health plots are not interpretable.
- **Fix:** Report the full-load initial and final residual, per-stage maxima, and separate translational and rotational norms.

### F37. P1-consistent CRM/RBF loads are applied as point loads on P2 vertex DOFs only
**Severity:** Low · **Category:** methodology · **Merged:** 1 report (one skeptic rated Medium)
- **Where:** coupling/utils/common_refinement_mesh.py:158, 205; coupling/utils/coupling_transfer.py:174-183, 658-664
- **What is wrong:** P2 midside DOFs get nothing. For P2 triangles the consistent uniform-pressure load goes entirely to the midside nodes, so this is a set of Dirac loads (which cause a log shear singularity in RM theory).
- **Impact:** This limits the spatial convergence of the coupled solid response and of any MMS run through the production transfer.
- **Fix:** Assemble the load as a distributed traction on the P2 test space.

## Fluid

### F38. Bound circulation is under-relaxed in time (vlm_rlx = 0.35)
**Severity:** Low · **Category:** methodology · **Merged:** 1 report (downgraded: the time-convergence impact is overstated)
- **Where:** config/fluid_params.yaml:84; fluid/src/FluidConfig.jl:105; fluid/src/execute.jl:31; fluid/fluid_validation_span_heave_viscous.jl:172; fluid/fluid_explicit_vpm_v10.jl:108
- **What is wrong:** Without sub-iterations, Γ_n = 0.35·Γ_solved + 0.65·Γ_{n-1} is a first-order low-pass filter on the physical circulation (a lag of about 1.9 dt). It also feeds dΓ/dt, the shed wake and the reported Γ.
- **Impact:** Unsteady loads are attenuated and lagged by a dt-dependent amount (about 6 deg for the heave case).
- **Fix:** Disable it (vlm_rlx < 0) for time-accurate runs, or document it and report its sensitivity.

### F39. All fluid histories are written only after run_simulation returns
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** fluid/src/setup.jl:346-347 [HEAD 396-398]; fluid/src/execute.jl:58-129 [HEAD 57-128]
- **What is wrong:** The JSONL file is opened with "w" and never written during the run. The CSVs are built from memory at the end, with no try/finally.
- **Impact:** A crash or kill leaves no fluid-side diagnostics (data survival only; no number is wrong).
- **Fix:** Append and flush each record in the callback.

### F40. "Residual" metrics are step-to-step increments, step-1 values are fake zeros, and NaN Γ is set to 0
**Severity:** Low · **Category:** reporting · **Merged:** 2 reports
- **Where:** fluid/src/runtime_callback.jl:61-62, 77-101, 259-265 [HEAD 278, 293-316, 516-522]; fluid/src/execute.jl:66-88; coupling/varflexi.py:64-79, 715
- **What is wrong:** With explicit coupling, ||F_n - F_{n-1}|| is a temporal increment, not a coupling residual, and it is computed after relaxation. `residual_metrics` returns 0 when there is no previous state, a missing `bound_circulation` is logged as 0, and a non-finite Γ is silently replaced by 0.
- **Impact:** "Residual" plots suggest convergence information that does not exist, and log-scale plots and min/max statistics include fake zeros.
- **Fix:** Rename them to *_increment, return NaN when undefined, and raise on non-finite Γ.

### F41. Reference area and chord are hard-wired to span·root_chord and root_chord
**Severity:** Low · **Category:** reporting · **Merged:** 2 reports
- **Where:** fluid/src/runtime_callback.jl:104, 133 [HEAD 320, 349]; coupling/varflexi.py:473-475; fluid/fluid_validation_span_heave_viscous.jl:856
- **What is wrong / Impact:** The current rectangular config is unaffected. With taper λ, CL/CD are under-reported by 2/(1+λ), and cm is not taken about the MAC.
- **Fix:** Sum the panel areas, use the MAC, and send both in the payload.

### F42. Legacy fluid_explicit_vpm_v10.jl and the fallback helpers compute wake-free forces with the wrong kinematic sign
**Severity:** Low · **Category:** methodology · **Merged:** 1 report
- **Where:** fluid/fluid_explicit_vpm_v10.jl:457, 665-693; fluid/src/math_utils.jl:32-41; fluid/fluid_validation_span_heave_viscous.jl:561-569
- **What is wrong:** `calculate_field(wing, 'Ftot')` ignores the rVPM wake and dΓ/dt, and it silently switches to a fallback on any error. The fallback computes Vinf + Vind + Vvpm - Vkin, but Vkin is already -v_body.
- **Impact:** Any result produced with v10 or the fallback has quasi-steady, wake-free loads with the motion term reversed. v10 is not used by run.sh.
- **Fix:** Delete or deprecate v10 and the helpers, or use +Vkin.

## Coupling / transfer

### F43. force_relax is applied three times in series (fluid, coupler, solid), and the logged cl and cm come from different forces
**Severity:** Low · **Category:** methodology · **Merged:** 2 reports (latent: the current config uses 1.0)
- **Where:** config/coupling_params.yaml:32; fluid/src/runtime_callback.jl:77-79 [HEAD 293-299]; fluid/src/setup.jl:293 [HEAD 344] (forces_prev = 0, so step 1 sends ω·F); coupling/varflexi.py:157, 286-313, 658, 710; solid/structural_solver.py:311, 784 [HEAD 285, 794-798]
- **What is wrong:** One key drives three cascaded exponential filters (with ω = 0.5 the newest load has weight 0.125). The coupler computes cl/cd from its own relaxed force, cm comes from the fluid-relaxed force, and the solid applies (and audits work with) a third force. geom_relax is applied only in the fluid.
- **Impact:** Any relaxation study gets a much stronger, phase-lagged filter than reported, and the logged coefficients do not match the load the structure feels.
- **Fix:** Relax in exactly one place (the coupler), log both the raw and the sent force, and compute cm from the same vector as cl.

### F44. The "Aitken" option is a heuristic step-to-step damping rule, not Aitken relaxation
**Severity:** Low · **Category:** methodology · **Merged:** 1 report (latent: use_aitken defaults to off)
- **Where:** coupling/varflexi.py:216, 290-297; coupling.py:242-248
- **What is wrong:** The factor is multiplied by 0.9 or 1.05 depending on a time increment, with a floor of 0.25 but a clamp at 0.2, and there are no sub-iterations and no Δ² formula.
- **Impact:** Describing the scheme as "Aitken-relaxed" misstates the method, and enabling it adds amplitude-dependent load filtering.
- **Fix:** Rename it (e.g. adaptive_load_damping), or implement real Aitken within implicit sub-iterations.

### F45. The solid takes eta_cp from an environment variable, and the fluid/solid chordwise force location is never cross-checked
**Severity:** Low · **Category:** methodology · **Merged:** 2 reports (latent: both default to 0.75; see F4 for why 0.75 is itself wrong)
- **Where:** solid/structural_solver.py:231 [HEAD 205] and its uses (transfer setup, tip probe, payload eta_chord, u_cp at :1025 [HEAD 1092]); config/fluid_params.yaml:58; fluid/src/FluidConfig.jl:110; coupling/utils/coupling_transfer.py:210-211 (`interp_profile` returns the single value when n_chord = 1)
- **What is wrong:** Changing eta_cp in config silently gives the fluid and the solid different chord locations, and a mismatched `eta_chord` in the payload is ignored.
- **Impact:** Force points, moment residuals, cp_geometry errors and the tip probe would refer to different points with no warning.
- **Fix:** Read eta_cp/eta_bv from the shared config in the solid, and assert the payload eta_chord matches at handshake.

### F46. The moment relative error mixes bending and pitching with an origin-dependent normaliser
**Severity:** Low · **Category:** reporting · **Merged:** 1 report (downgraded from Medium)
- **Where:** coupling/utils/coupling_transfer.py:504-515; solid/structural_solver.py:88 [HEAD 93] (origin 0,0,0); scripts/plot_coupling_diagnostics.py:179-186
- **What is wrong:** ||ΔM||/||M_fluid|| is dominated by root bending Mx. With plain CRM under uniform lift, the reported error is 0.117 while the My error is -0.333. For MC-CRM the check is tautological, because it is made about the same targets as the constraint.
- **Impact:** Torsional transfer error is understated about 3x and depends on an arbitrary origin.
- **Fix:** Report the components separately, with a chord-based My scale about a documented reference (root quarter chord) and the true KJ points.

### F47. The force-conservation audit starts after payload resampling and clipping, and eta handling silently remaps stations
**Severity:** Low · **Category:** evaluation · **Merged:** 1 report (latent: the current configs use midpoint and n_span = comm_nspan)
- **Where:** coupling/utils/coupling_transfer.py:188-199 (`arr/arr[-1]`, linspace fallback), :217-268 (interpolates extensive forces), :251-252, :272-282 (clip at 5e3 N); solid/structural_solver.py:369, 767 [HEAD 342, 781]; solid/utils/make_solid_domain.py:54-61 (node-stride); fluid/src/setup.jl (no eta check for node-stride)
- **What is wrong:** Interpolating total panel forces as point values does not conserve the total force (40 to 80 stations doubles it). Mis-sized eta arrays silently fall back to linspace or index resampling. Under the node-stride default, every force shifts 0.5·dy inboard. The audit never sees any of this.
- **Impact:** None for current results. A latent hardening issue that could distort spanwise loads while the diagnostics still certify conservation.
- **Fix:** Require identical eta arrays (raise on mismatch) or interpolate per-span load and re-integrate, audit against the raw payload, and default clipping to off.

### F48. The MC-CRM "minimum_active_weight" diagnostic always reports 0 and hides LE unloading
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** coupling/utils/common_refinement_mesh.py:400; solid/structural_solver.py (crm_minimum_active_force_weight print/send)
- **What is wrong:** The minimum includes weights clamped to 0, while 324 of 1296 nodes (the leading 25% of the chord) are zero in every panel.
- **Fix:** Report min(w[w > tol]), the clamped fraction, and the chordwise load centroid against the panel centroid.

### F49. The work-conservation keys are duplicated: the coupling-level key is ignored, and the flag only toggles diagnostics
**Severity:** Low · **Category:** methodology · **Merged:** 1 report
- **Where:** config/coupling_params.yaml:12; solid/structural_solver.py:233-237 [HEAD 207-213], :832 [HEAD 901]; coupling/utils/coupling_transfer.py:62
- **What is wrong / Impact:** `work_conservative_mode` in coupling_params is never read, and `work_conservation_mode = false` only turns the audits into NaN. The transfer never changes, so "conservative vs non-conservative" runs are mislabelled.
- **Fix:** Keep one key, rename it to `audit_transfer_metrics`, and reject unknown or duplicate keys.

## Scripts / sweeps

### F50. crm_rbf.py switches only the force operator
**Severity:** Low · **Category:** methodology · **Merged:** 1 report (+ part of [15]; downgraded because the case names are honest and the modes are logged)
- **Where:** scripts/solver/crm_rbf.py:20-22; config/coupling_params.yaml:21-23; coupling/utils/coupling_transfer.py:45-47
- **What is wrong / Impact:** The cases are MC-CRM/CRM-geometry and RBF-force/CRM-geometry, so the plots/ directories labelled CRM-CRM and RBF-RBF cannot be regenerated by this script.
- **Fix:** Sweep explicit (force, displacement, moment-conservative) triples and name the cases after them.

### F51. run_case --study all / --study time_complexity crashes; empty study files are listed
**Severity:** Low · **Category:** methodology · **Merged:** 1 report
- **Where:** scripts/run_case.py:438 (runpy without resetting sys.argv); scripts/solver/mms.py, tip_displacement.py; scripts/validation/ramp.py, Sr.py; `built_in_studies()` (dead code with different values from the solver files)
- **Impact:** "--study all" stops partway, time_complexity cannot be launched through run_case, and the stale tables misstate which values produced the existing plots.
- **Fix:** Exclude time_complexity or clear argv, delete or implement the empty studies, and keep a single source of truth for study values.

### F52. Rerunning a case reuses the old directory
**Severity:** Low · **Category:** reporting · **Merged:** 1 report (one skeptic: not a bug)
- **Where:** scripts/run_case.py:99 (`ensure_unique_dir` never called), :196-200
- **Impact:** Per-step files from an earlier, longer run can be globbed together with the new run.
- **Fix:** Use ensure_unique_dir or clear the directory, and record a run id.

### F53. Peak-memory sampling stalls during quiet phases and double-counts shared pages
**Severity:** Low · **Category:** evaluation · **Merged:** 1 report
- **Where:** scripts/solver/time_complexity.py:193 (blocking readline), process_tree_rss
- **Impact:** m_peak_mib can miss the peak during the silent VPM advance, and summed RSS counts shared libraries more than once.
- **Fix:** Sample from a thread or with select, and use PSS from smaps_rollup.

### F54. Published convergence plots are stale relative to the sweep scripts
**Severity:** Low · **Category:** reporting · **Merged:** 1 report ("dy_fluid cannot run" sub-claim refuted and removed)
- **Where:** plots/convergence/dx_dy (nx 10-80, ny 60-240) vs scripts/solver/dx_dy_solid.py:22-23 (10/50/100, 30/150/300); plots/convergence/dt (includes 0.0005) vs dt.py:14; plots/convergence/pperstep (1, 2, 3) vs pperstep.py:17 ([2])
- **Impact:** None of these figures can be regenerated from the committed definitions, and they may come from older solver versions (see F5, F73).
- **Fix:** Align the scripts with the published levels and regenerate with a manifest that records the commit.

## Notebooks / validation

### F55. The validation solid sets the root heave BC at t_n but logs the state at t_{n+1}
**Severity:** Low · **Category:** methodology · **Merged:** 2 reports (skeptics: the root-tip phase difference is unaffected; one rated it not a bug)
- **Where:** solid/elastodynamics_reisner_span_for_validation.py:1246-1250, 1416, 1534-1541; also the save_restart time at :1402-1410
- **What is wrong:** The imposed heave is A·cos(omega(t - dt)), labelled t.
- **Evidence:** The fitted root phases are exactly 90° - omega·dt (88.453° at kG 0.9, 86.734° at 1.9).
- **Impact:** Fig. 4 overlays against the analytic/experimental clock shift by dt (3.3 deg at kG 1.9). Root-tip phase is unaffected.
- **Fix:** Set `heave_expr.t = time[i_step+1]` before applying the BC.

### F56. Validation-script "work" and energy diagnostics are not work, and the notebook mislabels and double-normalises them
**Severity:** Low · **Category:** reporting · **Merged:** 2 reports
- **Where:** solid/elastodynamics_reisner_span_for_validation.py:960-971, 1366-1392, 1438-1442; solid/elastodynamics_reisner_span.py:1043-1057; notebooks/validation_plots_additional.ipynb:600-617, 640-641
- **What is wrong:** CumFluidWork/CumStructuralWork sum F·u_prev (total displacement) over steps, which is not work. The per-step Wf vs Ws relative error is a valid virtual-work duality check. "WorkError" (dimensionless) is plotted as |W_f - W_s| under "Work [Nm]" and then divided again by the cumulative sum (giving 1/J, about 2.8e10). E0 is taken after step 1, from rest, so DeltaE_over_E0 is arbitrary and ignores heave input work.
- **Fix:** Use incremental F·Δu, store absolute and relative defects separately, include boundary input work, and normalise by a cycle-scale reference.

### F57. Newton loops in the standalone and validation solids can declare convergence before the load ramp reaches 1
**Severity:** Low · **Category:** methodology · **Merged:** 1 report (one skeptic rated High; the final rating is Low because the production structural_solver.py stages correctly. Note that this does affect the Heathcote path)
- **Where:** solid/elastodynamics_reisner_span_for_validation.py:1301-1324 (ramp = (it+1)/20; the convergence test ignores the ramp); solid/elastodynamics_reisner_span.py:1013-1031
- **Impact:** Steps can be accepted with as little as 5% of the aerodynamic load applied and no warning, which biases Heathcote tip amplitudes.
- **Fix:** Require ramp == 1 before declaring convergence (or use staged continuation as in structural_solver.py), and log the final load factor.

### F58. Validation figures overwrite each other, and the phase plot shows only the inflexible case
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** notebooks/validation_plots.ipynb:1836/1988/2140 (same amplitude filename), :2350/2505/2658 (same Fig. 4 filename), :1885 and :2037 (plot_settings reassigned), :2161
- **Impact:** The flexible-plate figures are lost, the phase figure omits the flexible case, and the PDFs on disk come from no current code path.
- **Fix:** Use unique filenames and local style dicts, and regenerate.

### F59. The transient-check grid uses the wrong kG values (and raises KeyError)
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** notebooks/validation_plots.ipynb:2859-2864 (KG2/3/4 = 0.8/1.3/1.8 vs KG_VALUES 0.5/0.7/0.9; highflex not in SWEEP_CASES)
- **Impact:** Time axes and fit-window markers are wrong by up to 2x.
- **Fix:** Build kg_order from KG_VALUES and STRUCTURES.

### F60. A sinusoidal "harmonic fit" of the experimental data is shown as Heathcote data
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** notebooks/validation_plots.ipynb:1933, 2085 (and cells 27-28)
- **Impact:** For Fig. 5(a) the fit is a sinusoid in kG with no physical basis, presented in the legend as experimental data.
- **Fix:** Plot only the digitised points, or a labelled interpolation.

### F61. The validation fluid relaxes only the CP displacement, while LE/TE/BV use the raw message
**Severity:** Low · **Category:** methodology · **Merged:** 1 report
- **Where:** fluid/fluid_validation_span_heave_viscous.jl:739-753, 182-183
- **Impact:** The CP leaves the LE-TE chord line, which creates spurious camber/normal tilt, and filtering adds phase lag.
- **Fix:** Relax the edges, or nothing, and rebuild CP/BV from them as payload_decoder does.

### F62. The validation fluid passes 1.0 as the CoreSpreading zeta function
**Severity:** Low · **Category:** methodology · **Merged:** 1 report
- **Where:** fluid/fluid_validation_span_heave_viscous.jl:355 vs fluid/src/setup.jl:195-197 [HEAD 237-239]
- **Impact:** The "viscous" heave validation either crashes at the first core-spreading reset or does not run what it claims.
- **Fix:** `vpm.CoreSpreading(nu, sigma, production_zeta_fmm_compat!; beta=...)`.

### F63. Analysis scripts take scales, dt and Strouhal inputs from the live repo config or stale fallbacks instead of the analysed run
**Severity:** Low · **Category:** evaluation · **Merged:** 3 reports ([40] downgraded: run_case and run.sh always copy config/, so the fallback branch is not taken for current runs)
- **Where:** notebooks/convergence.py:29-31, 119-124; notebooks/discretization_analysis.py:27-28; notebooks/fluidfid_analysis.py:25-26; notebooks/reverse_transfer_diag.py:23-28, 97-113 (c = 0.12, U = 8, rho = 1.0 fallbacks); notebooks/nonlinear_analysis.py:531-533 (CWD-relative config for St); notebooks/analysis.ipynb:66 (RUN_DT from the current config for a 715-snapshot run that cannot be a 600-step run), cell 14 (stale print)
- **Impact:** If triggered, s/c is off by 2x and span coefficients by 22.5%. St is NaN or computed with the wrong vinf in sweeps. The time axes and Re_c in analysis.ipynb are unverified.
- **Fix:** Read the run's own config/run_configuration.json, warn or raise when it is missing, and re-execute the notebooks.

### F64. The sweep "bifurcation" plot always uses vinf as the x-axis
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** notebooks/nonlinear_analysis.py:731-742
- **Impact:** For any sweep that does not vary vinf, the plot collapses to a vertical scatter.
- **Fix:** Choose the column with nunique > 1, or pass it as an argument.

### F65. "total_particle_circulation" sums the per-particle scalar "circulation"
**Severity:** Low · **Category:** methodology · **Merged:** 1 report
- **Where:** notebooks/nonlinear_analysis.py:607, 622; FLOWVPM_utils.jl:191-193
- **Impact:** The total scales with particle count and is not conserved.
- **Fix:** Report the vector sum of Gamma and its norm.

### F66. The Rosenstein Lyapunov estimate reports "chaos" for a noisy periodic signal
**Severity:** Low · **Category:** methodology · **Merged:** 1 report
- **Where:** notebooks/nonlinear_analysis.py:197, 210, 226
- **Evidence:** A 7 Hz sine gives λ = 0.22, and the same sine with 1% noise gives λ = 2.94.
- **Fix:** Scale the windows to the dominant period, check linearity, and compare against surrogates.

### F67. Wrong units and unbounded probe proxies in nonlinear_analysis outputs
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** notebooks/nonlinear_analysis.py:431 (m/s² for circulation), :547 (every probe column labelled m/s), :638-640 (5-nearest particles with no radius)
- **Fix:** Use m²/s, label only speed columns as m/s, and apply a distance cut-off.

### F68. reverse_transfer_diag2 needs the legacy "work_rel_error" column
**Severity:** Low · **Category:** evaluation · **Merged:** 1 report ("compares differently defined metrics" was disputed by skeptics for the data it was written for)
- **Where:** notebooks/reverse_transfer_diag2.py:19-21, 72, 97, 105-106, 128-129
- **Impact:** On current outputs it raises KeyError, which is caught and printed, and it silently saves a one-curve "comparison". The RBF label is never checked against the run's transfer mode.
- **Fix:** Read incremental_work_relative_error (but see F14), check coupling_run_metadata.json, and plot cumulative defects.

### F69. discretization_analysis formats dt with 3 decimals, so 0.0005 and 0.001 share a label
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** notebooks/discretization_analysis.py:304, 336
- **Fix:** Use `:g` or the folder name.

### F70. Hard-coded x-limits truncate coefficient histories, and fluidfid applies xlim after savefig
**Severity:** Low · **Category:** reporting · **Merged:** 1 report (one skeptic: not a bug)
- **Where:** notebooks/convergence.py:377, 398-400; notebooks/fluidfid_analysis.py:301, 333-334
- **Fix:** Derive limits from the data or the averaging window, shade the window, and set xlim before saving.

### F71. The vorticity-integral "validation" is biased by its quadrature, and its 90% error is ignored
**Severity:** Low · **Category:** evaluation · **Merged:** 1 report
- **Where:** notebooks/analysis.ipynb:4612-4616 (rectangle rule on 33³ nodes, +9.7% bias); cell 12 (y-error 0.897, curl-vs-W L2 max 1.6)
- **Fix:** Use trapezoidal weights and a box enclosing all cores, and gate downstream diagnostics on a tolerance.

### F72. The CRM/RBF and cyclic-work notebooks read columns and files the current code no longer writes
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** notebooks/crm_rbf_analysis.ipynb:32 (FIG_DIR), 233-234, 563-567 (`work_rel_error`, `geometry_transfer_relative_error` (JSONL only), old diagnostics filename, `round_trip` columns that nothing produces)
- **Impact:** The published comparison figures cannot be regenerated and may describe older metric definitions.
- **Fix:** Update to the current schema (and F14's replacement metric), fix FIG_DIR, and regenerate.

## Docs / config / artefacts

### F73. Committed plot directories and the root coupling_history.csv are stale and duplicated
**Severity:** Low · **Category:** reporting · **Merged:** 3 reports
- **Where:** plots/coupling_history_crm_crm_moment, plots/coupling_history_current_crm, plots/coupling_history_mc_crm_updated (summary.csv identical apart from the label column: same md5, same wall-clock timings); geometry_accuracy_summary.csv (global_relative_l2 = nan because of a pre-9d42bd70 CSV); plots/coupling_history_1, _current (old figure layout); plots/tip_disp_*.pdf (Aug 11, before the force fix and both generalized-alpha changes); repo-root coupling_history.csv (39 vs 42 columns); scripts/plot_coupling_diagnostics.py:429-459 (silently writes NaN)
- **Impact:** Three "methods" are one run under three labels. Nothing can be traced to a code commit, because run.sh records no git hash.
- **Fix:** Delete or regenerate from current code, stamp the git hash and dirty flag into run_configuration.json and summary.csv, and remove the root CSV.

### F74. Config keys that look effective are dead or silently overridden
**Severity:** Low · **Category:** methodology · **Merged:** 1 report
- **Where:** config/coupling_params.yaml:10, 38-43 (comm_nchord, payload_indexing, send_cp/le/te; debug_io honoured only by the server); config/solid_params.yaml:40 (alpha_inf); config/fluid_params.yaml (omit_rows, print_solver_info, save_diagnostics, save_force_history)
- **Impact:** Run snapshots record settings that had no effect (e.g. a rho_inf change).
- **Fix:** Remove or implement these keys, and warn on unknown keys in every loader.

### F75. Config comments contradict the values they describe
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** config/fluid_params.yaml:2-4 (says 5 particles/step, value is 3), :66-69 (sphere_factor 50 gives a 48 m radius against a 22.5 m wake, so nothing is removed); config/solid_params.yaml:37-39 (false CH claim, F1)
- **Fix:** Make the comments and values agree.

### F76. run.sh can mask failures and mislabel outputs
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** run.sh:86 (`wait PID1 PID2` returns only the last status); coupling_params.yaml:45, solid_params.yaml:13-15, fluid_params.yaml:1 (hard-coded "09-11-momentcons-crm" paths)
- **Impact:** A coupler crash is reported as "completed", and RBF runs overwrite a folder named momentcons-crm.
- **Fix:** Wait on each PID separately, derive one run name that includes the transfer modes or a timestamp, and refuse to overwrite.

### F77. notebooks/readme.md and README claim things the code does not do; there are no requirements
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** notebooks/readme.md:3-31 (strain RMS "including shear" (it does not), setup timings "in coupling_history.csv" (they are not), absolute /home paths); README.md:4 (empty arXiv entry, no install/run instructions); requirements.txt ("all reqd"); scripts/plot_coupling_diagnostics.py:325-336 ("nonlinear iterations" is actually the sum over 10 load stages)
- **Fix:** Correct the statements, use relative links, ship a real environment (FEniCS 2019, PyYAML, numpy, scipy, matplotlib, plus the Julia Project/Manifest), and relabel the Newton plot.

---

# verification/resolution (separate folder)

What it is: a resolution and refinement audit. `analyze.py` writes per-study case configs (time, panels, transfer, fmm) and the RESOLUTION_ANALYSIS.md / current_scales.json report. `collect.py` gathers completed cases and computes relative-L2 differences against the finest case. `modal_analysis.py` is meant to provide the FEM eigenfrequencies that the dt recommendations need. As written, none of its refinement studies can produce valid convergence evidence.

### F78. The "panels" and "transfer" refinement studies cannot run: n_span and comm_nspan are varied separately, so every non-baseline case aborts at fluid init
**Severity:** Medium · **Category:** evaluation · **Merged:** 1 report (downgraded from High)
- **Where:** verification/resolution/analyze.py:196, 227-231; solid/structural_solver.py:541 [HEAD 515] (init n_span = comm_nspan); fluid/src/setup.jl:359-362 [HEAD 408-413] ("Spanwise mismatch at init"); verification/resolution/collect.py:99-101, 138
- **What is wrong:** "panels" changes only the fluid n_span (40/160), and "transfer" changes only comm_nspan (40/160), with the other fixed at 80. The fluid requires the two to be equal and errors out. Only the baseline completes, so it becomes its own reference, plotted as a single point at 1e-16.
- **Impact:** Neither the VLM-pitch nor the transfer-pitch convergence can be produced.
- **Fix:** Vary both together and call it a combined refinement, or support non-matching stations in the transfer. Refuse to plot fewer than 3 completed cases.

### F79. The time study does not hold particle spacing or core size fixed for the finer dt cases, including the reference
**Severity:** Medium · **Category:** methodology · **Merged:** 1 report
- **Where:** verification/resolution/analyze.py:196, 236 (`p = max(1, round(3/multiplier))`); collect.py:95; fluid/src/setup.jl:23; fluid/src/execute.jl:87 [HEAD 86]
- **What is wrong:** With p = 3, dt/2 gives round(1.5) = 2 and dt/4 gives round(0.75) = 1. U·dt/p and sigma are then 0.009375 m / 0.01992 m, against the 0.0125 m / 0.02656 m claimed as "fixed": a 25% change, and the reference is dt/4. The comparison also uses the step·dt time column, which is one step off (F12) and adds an O(dt) term.
- **Impact:** Any temporal order read from this study mixes in a 25% change in particle resolution and a label shift.
- **Fix:** Use a base p divisible by every factor (e.g. 12), assert constant U·dt/p and sigma in the manifest, and align histories on the evaluation time.

### F80. collect.py: the fmm study crashes, the work error is always NaN, "PASS" has no criterion, runtime omits the VPM advance, and no order is computed
**Severity:** Medium · **Category:** evaluation · **Merged:** 1 report
- **Where:** verification/resolution/collect.py:86, 89, 105, 119, 138
- **What is wrong:** (1) `item["factor_or_value"]` is applied to a tuple, which raises TypeError (reproduced). (2) It reads `work_rel_error`, which the solid no longer writes, and the replacement metric is tautological anyway (F14). (3) It sets `PASS` unconditionally. (4) Runtime = solid_solve + fluid_step leaves out fluid_advance_between_callbacks_time. (5) It plots log-log differences with a fake 1e-16 reference point and computes no p, Richardson extrapolation or GCI.
- **Fix:** Use `item[0][...]`, drop or replace the work metric, add the advance time to runtime, use a thresholded criterion or "COMPUTED", exclude the reference from the plot, and compute the observed order and GCI from 3 or more levels.

### F81. modal_analysis.py cannot produce any modes
**Severity:** Low · **Category:** evaluation · **Merged:** 1 report (downgraded from Medium; the report already admits the spectrum was never measured)
- **Where:** verification/resolution/modal_analysis.py:48, 59, 62-69, 85
- **What is wrong:** Plain `assemble()` produces a dolfin Matrix, which SLEPcEigenSolver rejects with a TypeError. After patching to PETScMatrix it reports "No finite positive structural modes converged", because M has zeroed BC rows/columns (singular) and "smallest real" is requested without shift-and-invert. The nonlinear-tangent shape sin⁴(pi·x/c)·sin⁴(pi·y/L) vanishes at the free tip (it is a clamped-clamped bubble).
- **Impact:** Every dt recommendation rests on the beam estimate.
- **Fix:** Use PETScMatrix with symmetric BC application (unit mass and large stiffness diagonal), shift-and-invert near 0, and a cantilever shape such as (y/L)².

### F82. The resolution report misstates the configured fluid model and contains stale claims
**Severity:** Low · **Category:** reporting · **Merged:** 1 report
- **Where:** verification/resolution/analyze.py:103 (viscous fallback "CoreSpreading"), :123-124 (beta hard-coded 1.5; reads non-existent min_factor/max_factor keys), :179 (cites the non-existent verification/mms/fluid_components.jl), :202 ("lacks dolfin")
- **What is wrong:** The config is `viscous_scheme: none`, so the run is inviscid. When core spreading is used, beta defaults to 1.0 (setup.jl:191). The wake factors appear as None. Re_c and Fourier numbers are reported for an inviscid run.
- **Fix:** Mirror FluidConfig's parsing, report the actual beta and the strength_/sigma_ factor keys, qualify the viscous indicators, and remove the stale claims.

---

# Dropped findings

| Original | Reason |
|---|---|
| [21] "MMS reference force uses the opposite Vkin sign and a different segment set" (fluid/src/runtime_callback.jl HEAD :95-187) | Out of scope (MMS) and superseded: the whole `solve_mms_target_aerodynamics!` block was removed from the working tree (MMS now lives in verification/mms_2/fluid_mms.jl). |
| [121] "Production solid imports its MMS machinery from verification/mms" (solid/structural_solver.py HEAD :21-26) | Fixed in the working tree: the top-level import is gone, and `_setup_mms` lazily imports from verification/mms_2 only when `--mms-manifest` is given. |

# Refuted sub-claims removed from merged entries

- **[13]** "n_particles is always NaN" is wrong. time_complexity reads the `"particles"` key from `*_force_payload_history.jsonl`, which the fluid writes (runtime_callback.jl:193 [HEAD 447]). Both skeptics refuted this. The rest of [13] is in F18.
- **[97]** "dy_fluid.py cannot run (Spanwise mismatch)" is wrong. run_case `apply_case_updates` sets `comm_nspan = n_span` when only n_span is given. The staleness part is in F54. (The sweep still dies on the YAML issue, F5.)
- **[0]** "the KJ force sees no plunge velocity either" is wrong. Both the production and validation callbacks pass `previous_force_system`, snapshotted before the geometry update, so the force does see the structural velocity. Only the Gamma solve does not (corrected in F2/F7).
- **[118] part 1**: the per-step Wf vs Ws relative error in the validation solid is a legitimate virtual-work duality check. Only the cumulative "work" sums and the notebook's labelling are wrong (F56).
- **[105]** "dt sweeps are wrong because sigma changes": skeptics showed that a fixed overlap ratio lambda is standard rVPM practice, and that holding sigma fixed would over-smooth the wake (lambda of about 106). F17 is reframed as a labelling issue plus the unresolved dt = 0.05 level.
