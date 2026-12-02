> **Superseded in part (Nov 2026):** see `review/CORRECTIONS_REPORT.md`. Files referred to here under `scripts/`, `notebooks/`, `coupling.py`, `fluid/fluid_validation_span_heave_viscous.jl` and `solid/elastodynamics_reisner_span*.py` were moved into `studies/` or removed.

# VarFlExI review: summary of changes and open concerns

## What this is

This page summarises the audit and fix work on the `final` branch. It has three parts:
1. what was changed, in brief;
2. what is still wrong or unverified in the repository;
3. what needs a decision from you.

The detailed records are:

| File | Contents |
|---|---|
| `review/AUDIT_FINDINGS.md` | the original audit: 82 findings (F1–F82) with locations and evidence |
| `review/CHANGES_AND_FIXES.md` | each production fix: how it was before, the problem, the change, the verification |
| `review/changes_validation.md` | the Heathcote validation path and the tip-phase offset |
| `review/changes_scripts.md` | the sweep, benchmark and analysis scripts |
| `review/RESOLUTION_EXPLAINED.md` | what `verification/resolution/` does (decision pending) |
| `verification/mms_2/README.md`, `results/MMS_REPORT.md` | the rebuilt MMS and its results |

**Nothing has been committed.** Every change is in the working tree. The new, untracked files are:
- `fluid/src/kinematic_hook.jl`;
- `review/`;
- the new `verification/mms_2/*` sources.

The old `verification/mms/` and the obsolete `mms_2` files are deleted (staged as deletions).

---

## 1. Changes made

### 1.1 Verification (MMS), rebuilt end to end
- **What it is now:** `verification/mms_2` is a new manufactured-solution suite with five parts:
  - scalar generalized-α check;
  - plate spatial and temporal studies;
  - CRM / MC-CRM / RBF transfer studies;
  - free-space rVPM field study;
  - fully coupled study with three variants (`two_way`, `prescribed_structure`, and the negative control `bc_without_surface_velocity`).
- **Run with:** `run_mms.py` / `run_pipeline.sh`. Results and the report are in `verification/mms_2/results/`.
- **Results after the fixes:**
  - solid time integrator: order 2.00;
  - plate spatial: L2 3.5–3.8, H1 2.1–2.6;
  - CRM force and displacement transfer: 2.00 / 2.03;
  - coupled two_way Γ and force: 2.07 / 2.05;
  - edge geometry: 1.55.
- **Negative control:** it now plateaus, which shows the fluid sees the plate velocity.

### 1.2 Production solver: the main physics fixes

| ID | Problem | Fix |
|---|---|---|
| **F1** | Generalized-α weights from the wrong convention: unconditionally unstable at every time step | Chung–Hulbert old-state formulas from ρ∞ = 0.9 (α_m 0.4211, α_f 0.4737); inconsistent pairs are rejected |
| **F2** | Geometry applied before FLOWUnsteady's snapshot, so the surface velocity Vkin was always 0: plate velocity never in the boundary condition, no aerodynamic damping | `kinematic_hook.jl` applies the received geometry right after the snapshot; Vkin = −Δx/dt checked to 7e-16 |
| **N1** | `unsteady_criterion: 0` shed the trailing wake twice and never shed the unsteady (starting-vortex) wake; CL about 10 % low | 1e-10; ≤ 0 is an error when unsteady |
| **F4** | Force applied and moment-balanced at 3/4 c; FLOWUnsteady's Kutta–Joukowski force acts at the 1/4-c bound vortex | `eta_force = 0.25` end to end, cross-checked on both sides |
| **F10/F11** | The dΓ/dt force had the opposite sign and about 2.5× the size; the first step sent a 5× load spike | `unsteady_force_model: none` (FLOWUnsteady's default); step 1 is seeded |
| **F8** | Load applied at the wrong time level for generalized-α (first order) | Load extrapolated to the stage time (order about 2) |
| **F9** | Interface-node → solid-DOF map scrambled at the tip/LE corner | DOFs matched by coordinates |
| **F13** | Half-panel spanwise shift of the fluid geometry (spurious twist, +3–7 % CL) | Linear station → node interpolation |
| **F3** | Lift/drag in body axes (cd about 2.2× too high) | Wind axes; reporting only |
| **F14** | "Work conservation" was an algebraic identity (always 1e-16) | Real interface energy balance in `interface_energy_history.csv`; README claim corrected |
| **F12, F39, F40** | Time labels off by one dt; FLOWUnsteady deleted the run's metadata files; increments mislabelled as residuals | Correct time columns; the save path is created by the solver itself; NaN at step 1 |
| **F43/F44, S5, S11, S13** | Force relaxation applied three times; fake "Aitken"; dissipative VPM relaxation; silent force clipping; a VLM kernel core always forced on | Relaxation only in the coupler; Aitken raises; corrected Pedrizzetti; clipping raises; core follows the config (off) |
| **F38/S4** | Γ relaxation 0.35 acted as a low-pass filter (18.7° lag on torsion) | 0.7: off diverged at the Heathcote time step; documented as a filter |
| **F45, F49, F74, F75, F5 (Julia side)** | Silent overrides, dead keys, comments that contradict values, a lenient YAML parser | Cross-checks, dead keys removed, comments fixed, strict parser |

### 1.3 Heathcote validation path and the tip-phase offset (F7)
- **The offset:** the 48.9° (flexible) / 27.3° (inflexible) gap has two parts:
  - **22.4° is a plotting artefact.** The window was not referenced to the root's top-dead-centre, and the root heave was applied one step late (F21, F55). The notebook and the solid are fixed.
  - **The rest is missing wet physics.** Fixed by restoring Vkin, adding the added mass ρπc²/4 implicitly in the solid mass matrix, turning off the reversed Funs, fixing shedding and the force point, removing the filters, and using physical plate presets.
- **Also fixed:** F19, F20, F24, F25, F26, F57, F58, F61, F62.

### 1.4 Scripts and notebooks
- **F5:** sweeps now write config files the fluid can read, under a per-run config directory.
- **F16:** sweeps set keys the solvers actually read, and refuse sweeps that would change nothing.
- **F6/F18:** the time-complexity benchmark was rebuilt.
- **Others fixed:** F17, F27–F31, F50–F54, F63–F65, F67, F69, F70.
- **Consumers updated:** all scripts that read the outputs follow the new column names, with fallbacks for old files.

### 1.5 Checks run
- **MMS:** rerun on the fixed code.
- **Independent review:** a multi-agent review of the full diff found 9 minor issues, all fixed.
- **Static checks:** all Python compiles and all Julia parses.
- **Short tests:** 79/79 config tests and 32/32 consumer tests pass, and a coarse coupled Heathcote smoke run was stable.

---

## 2. Open concerns about the current repository

### 2.1 Not yet demonstrated (highest priority)
1. **No full Heathcote validation run with the corrected physics.** The smoke run is 2 coarse periods and its start-up had not settled. The +14° tip lag it shows is indicative only. Command: `review/CHANGES_AND_FIXES.md` §2.
2. **No production run with the new defaults.** Earlier production results are not comparable. Expect:
   - an opposite twist tendency under load (F4);
   - about 10 % higher CL (N1);
   - a lower, wind-axis cd (F3);
   - real aerodynamic damping (F2).
3. **The old validation data has not been re-plotted.** It is on the unmounted `/media` drive; the notebook fix is tested on synthetic data only.
4. **Full `run.sh` path not exercised end to end with `VARFLEXI_CONFIG_DIR`.** It was checked by reading the code only.
5. **The finest coupled MMS level (r = 8) was not rerun.** It takes about 30 min per variant.

### 2.2 Modelling limits that remain (by design or open)
- **Coupling scheme.** The coupling is explicit and staggered, with no sub-iterations:
  - the coupled scheme is formally first order;
  - Vkin is a backward difference, with a phase error of ωΔt/2;
  - in water, stability depends on putting the added mass in the solid.

  A strongly coupled scheme (with real Aitken / IQN-ILS) is the proper long-term fix, and would let Γ relaxation be removed.
- **Γ relaxation 0.7** is still a numerical filter: 0.6° lag on the first bending mode, 4.6° on the first torsion mode.
- **Only one chordwise panel** (`n_chord = 1`, now enforced). It cannot represent chordwise camber from the plate deformation, and there is no correct unsteady (added-mass) force on the fluid side.
- **Added mass** is 2-D strip theory with no 3-D correction (aspect ratio 3 in Heathcote).
- **MC-CRM** plateaus at about 1e-3 and **RBF** is a non-interpolating Shepard filter (F15). Both are confirmed by the MMS. Production uses CRM geometry and MC-CRM or CRM forces.
- **Loads on P2 vertices only** (F37): P1 loads are applied as point loads on the P2 vertex DOFs.

### 2.3 Audit findings not fixed (low severity unless noted)

| ID | Issue | Where |
|---|---|---|
| F15 (medium) | The "RBF" displacement transfer is a Shepard filter, not an interpolant | `coupling/utils/rbf_transfer.py` |
| F22 (medium) | The additional validation notebook divides t/T by T again and aligns the data by hand | `notebooks/validation_plots_additional.ipynb` |
| F23 (medium) | At low kG the start-up ramp lies inside the harmonic-fit window | validation notebook / solid |
| F33 (medium) | Flow-field histories are computed on a growing grid whose resolution changes 90× | `notebooks/analysis.ipynb` |
| F32, F66 | Coarse spectra; the Lyapunov estimate calls a noisy periodic signal "chaos" | `notebooks/nonlinear_analysis.py` |
| F35, F36 | Strain max and RMS are inconsistent; Newton statistics are misleading | `solid/structural_solver.py` |
| F37 | Point loads on P2 vertices | transfer |
| F41 | Reference area and chord are hard-wired (wrong for a tapered wing) | fluid callback, coupler |
| F42 | The legacy `fluid_explicit_vpm_v10.jl` and its fallback helpers use the wrong kinematic sign | legacy fluid files |
| F46, F48 | Moment-error normalisation; the MC-CRM minimum-weight diagnostic | transfer diagnostics |
| F47 (partly) | Extensive forces are interpolated, and eta arrays silently fall back; clipping is fixed | `coupling_transfer.py`, `make_solid_domain.py` |
| F56, F59, F60 | Validation "work" diagnostics; wrong kG in the transient grid; a sinusoidal fit labelled as Heathcote data | validation solid / notebooks |
| F68, F71, F72 (partly) | Notebooks that read columns no longer written; biased vorticity-integral check | notebooks |
| F73 | Stale and duplicated committed plot directories and `coupling_history.csv` | `plots/`, repository root |
| F76 | `run.sh` `wait` reports only the last exit status; output paths are hard-coded to `09-11-momentcons-crm` in all three configs | `run.sh:93`, `config/*.yaml` |
| F77 | README and notebook readme overclaim; no real requirements or environment file | docs |
| F78–F82 | `verification/resolution/` studies cannot run as configured | waiting on your decision |

### 2.4 Repository hygiene
- **Large uncommitted working tree.** About 90 modified, deleted or new paths sit uncommitted on `final`. Commit them in logical groups (solid, fluid, coupling, validation, scripts, MMS) so each part can be reviewed and reverted on its own.
- **Untraceable results.** `run.sh` records no git commit, and committed plots cannot be traced to a code version (the sweep manifests now record the commit).
- **Stale study levels.** The `dx_dy_solid` refinement levels have a non-constant ratio and were not changed, because that is a study-design choice. The `Sr.py` St values are placeholders.
- **Renamed sweep cases.** `crm_rbf.py` case names changed; `notebooks/crm_rbf_analysis.ipynb` must be updated to match.

---

## 3. Decisions needed from you
1. **Production Rayleigh damping** (η_m = 1.2, η_k = 5e-5, giving 6.3 % of critical in the first bending mode): it is not based on material data. Now that aerodynamic damping is present, keep it, set it from measurements, or remove it.
2. **Heathcote plate properties:** the presets are approximate. Supply the measured stiffness or natural frequency, or allow a one-point calibration.
3. **Added-mass factor:** 2-D strip theory, or a 3-D reduction.
4. **Unsteady force model:** keep `none`, or use `bernoulli` (correct sign, but too large with one chordwise panel).
5. **Γ relaxation 0.7:** accept it, or invest in strong coupling.
6. **`verification/resolution/`:** keep and repair it (F78–F82), or remove it in favour of `verification/mms_2`.
7. **Which low-severity open findings (§2.3) to fix next.**
