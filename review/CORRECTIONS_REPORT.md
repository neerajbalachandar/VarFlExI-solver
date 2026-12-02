# VarFlExI corrections report (high- and medium-severity findings, F14*, and the study reorganisation)

Audience: the authors, before resubmission to CMAME.
Finding numbers refer to `review/AUDIT_FINDINGS.md`. The detailed record of the
first round of fixes is in `review/CHANGES_AND_FIXES.md` (production solver),
`review/changes_validation.md` and `review/changes_scripts.md`. **Those three
files describe the code before this round:** they refer to the separate
validation solver (`coupling.py`, `fluid/fluid_validation_span_heave_viscous.jl`,
`solid/elastodynamics_reisner_span_for_validation.py`), `scripts/` and
`notebooks/`, all of which have now been removed or moved into `studies/`
(section 4).

Nothing is committed. Each entry gives: **Before** (how it was implemented),
**Problem**, **Change**, **Verified by**.

---

## 1. High-severity findings (F1-F7)

### F1 Generalized-α was unconditionally unstable
- **Before:** old-state weights x_α = α x_n + (1−α) x_{n+1}, with γ and β from the complementary convention; paper Eq. 30 with α_m = 0.1, α_f = 0.2.
- **Problem:** that mixture has a parasitic root −α_m/(1−α_m); the scheme diverges at every step size. The paper's own (0.1, 0.2) pair is unstable in the implemented convention too.
- **Change:** Chung–Hulbert formulas in the old-state convention, γ = ½ − α_m + α_f, β = ¼(1 − α_m + α_f)², parameters from ρ∞ (`alpha_inf: 0.9` → α_m = 0.4211, α_f = 0.4737); inconsistent pairs are rejected (`solid/utils/generalized_alpha_coefficients.py`, `structural_solver._alpha_weights`).
- **Verified by:** spectral radius 1.0 / 0.984 / 0.900 at low / Ωdt = 10 / ∞; MMS scalar and plate-temporal order 2.00 with the production pair.
- **Paper:** Eq. 30 and Table 3 (α_m, α_f) must be changed.

### F2 The structural velocity never entered the fluid boundary condition (Vkin ≡ 0)
- **Before:** the received geometry was applied in the step callback, before FLOWUnsteady's `nextstep_kinematic` snapshot, so X_prev = X_cur.
- **Problem:** no plunge, bending-rate or pitch-rate velocity in the no-penetration condition; no aerodynamic damping; wrong trailing-edge shedding.
- **Change:** `fluid/src/kinematic_hook.jl` applies the stored geometry right after the snapshot.
- **Verified by:** Vkin = −Δh/dt to 7e-16; the coupled-MMS negative control (BC without surface velocity) now stalls while the consistent variants converge.

### F3 Lift/drag in body axes
- **Change:** wind-axis directions carried in every payload; body-axis values kept as normal/axial force. Reporting only.

### F4 Force applied at 3/4 chord instead of the Kutta–Joukowski point
- **Change:** `eta_force = eta_bv = 1/4`, cross-checked on both sides; MC-CRM and RBF targets at the force points; moments about the bound vortex.

### F5 Sweep configs unreadable by the fluid parser; F6 time-complexity benchmark under-counted
- **Change (first round):** flat-YAML writer, per-case config directories, strict keys; disjoint timing phases.
- **This round:** both live on in `studies/common/run_case.py` (moved from `scripts/`) and `studies/time_complexity/benchmark.py`; every study is driven by a `cases.yaml` through `studies/common/run_study.py`.

### F7 The Heathcote validation could not reproduce the wet response
- **First round:** fixes were made in the **separate validation solver** (deferred geometry, implicit added mass, physical plate presets, filters removed, phase-referenced plotting).
- **This round (section 3):** the validation now runs through the production solver (`run.sh`), the separate files are removed, and a reproducible study folder replaces the scripts and notebooks.

---

## 2. Medium-severity findings (F8-F33)

| ID | Before → problem | Change | Status |
|---|---|---|---|
| F8 | load applied at t_n for the whole step → first order | extrapolated to the stage time (`load_time_level: extrapolated`) | fixed (scalar order 2) |
| F9 | collapsed-space node ids indexed the mixed-space DOFs → wrong DOFs at the tip/LE corner | coordinate-matched interface DOF map | fixed (MMS displacement order 1.50 → 2.0) |
| F10 | FLOWUnsteady's dΓ/dt force added with the wrong sign, ~2.5× too large | `unsteady_force_model: none` (FLOWUnsteady default) | fixed |
| F11 | 5× impulsive load at step 1 | previous state seeded at step 1 | fixed |
| F12 | time labels off by one step; mixed time levels in one row | `fluid_time_s`, `solid_interval_end_s`; step-k diagnostics | fixed |
| F13 | station values put on VLM nodes (half-panel shift) | linear station→node interpolation | fixed |
| F14 | "work conservation" metric was an adjoint identity | see **F14\*** below | fixed |
| F15 | "RBF" was a row-normalised Shepard filter (no solve, no linear reproduction) | **this round:** true Wendland-C2 interpolant with linear augmentation (`coupling/utils/rbf_transfer.py` `RBFInterpolation`); RBF loads are its transpose (force and moment conserved exactly); support radius max(rbf_radius, 3h) | fixed: MMS RBF force order 2.05/1.39/0.79 → 2.05/2.01/2.00, displacement plateau 1.4e-3 → order 3.00 |
| F16 | kG / Re / stiffness sweeps set keys no solver read | strict keys; kG now a real set in `studies/heathcote_validation`; stiffness → `parameter_sweeps` `physical_stiffness`; Re dropped (inviscid model, no polar) | fixed |
| F17 | dt / particles-per-step sweeps also changed the core size | **this round:** `conv_dt_fixed_sigma` set (dt 0.004/0.002/0.001 with p 4/2/1, fixed release spacing and σ) = pure temporal refinement; the fixed-λ paths are labelled as combined | fixed |
| F18 | time-complexity axes wrong (solid mesh never changed, DOF count 6.4× low) | `scaling_solid_mesh` (6.4k–604k DOF), DOF from the run metadata | fixed |
| F19 | validation kG, ramp, output folder hard-coded | per-case configs from `cases.yaml` | fixed (now in the production path) |
| F20 | tip phase never compared with Heathcote Fig. 5(b) | phase-lag-vs-kG figure against the digitised Fig. 5(b) | fixed |
| F21 | Fig. 3 overlay not referenced to the root motion (22.4° artefact) | window starts at a root top-dead-centre from a fitted root harmonic | fixed |
| F22 | `validation_plots_additional.ipynb` divided t/T by T again, hand-aligned by 3.2 cycles | notebook removed; replaced by `studies/heathcote_validation/analysis` | fixed by replacement |
| F23 | start-up ramp inside the harmonic-fit window at low kG | run length = ramp + settle (≥ 2.5 s ≈ 5 wet-mode decay times) + fit window; fit strictly after ramp + settle; first-half/second-half drift check | fixed |
| F24 | `coupling.py` force relaxation 0.2, fixed output folder | file removed (production coupler, relaxation 1) | fixed |
| F25, F26 | validation diagnostics mislabelled; thrust never saved; tip/root mis-timed | production outputs: root/tip histories in `solid_state_history.csv`, thrust from `coupling_history.csv` | fixed |
| F27 | convergence scripts computed no error norm, order or GCI | `varflexi_post.gci` (Celik et al. 2008), observed order, Richardson; history norms vs finest level | fixed |
| F28 | "tip force" on one panel compared across N_span | per-unit-span sectional loads | fixed |
| F29-F31 | gust/Poincaré/loop analyses with wrong frequency, dt and units | `nonlinear_analysis.py` removed: no figure in the paper uses it | removed |
| F32 | spectra far too coarse | removed with `nonlinear_analysis.py` | removed |
| F33 | flow-field histories on a growing grid (90× resolution change) | `studies/parameter_sweeps/analysis/wake_field.py`: one fixed near-wake box at one spacing h ≤ σ, trapezoidal integrals (also F71) | fixed |

Low-severity items also closed this round: F34 (energy balance column), F42 (legacy fluid file and the wrong-sign fallback helper removed), F46 (moment-residual components and the pitching residual about the root quarter chord, normalised by |ΣF_z| c, now in `coupling_history.csv`), F48 (MC-CRM clamped-weight and unloaded-node fractions reported), F54/F73 (stale `plots/`, root `coupling_history.csv` and every old notebook figure removed; every case manifest records the git commit), F76 (`run.sh` checks the exit status of each process separately), F77 (README and `requirements.txt` rewritten).

---

## 3. This round in detail

### 3.1 F14\*: work conservation without a transpose relation (proof + metric)
**Before.** The paper (Eqs. 34-37) derives the displacement map δu_f = T_Fᵀ δu_s, but the fluid actually rebuilds its surface from separate 1-D LE/TE operators. The code's "work error" compared δu_sᵀ T_F F with (T_Fᵀ δu_s)ᵀ F, which is an identity (~1e-16 for any operator); Table 4 reported it.

**Problem.** Without the transpose relation there was no statement, and no measurement, of whether the work the fluid loads do on the geometry the fluid actually uses equals the work done on the structure.

**Change.** `studies/work_conservation/THEORY.md` (LaTeX-ready, paper notation):
- **Defect.** With G the actual geometry chain (1-D CRM/RBF to the LE/TE stations → `stations_to_nodes` → bound-vortex interpolation → segment midpoints), δW_f − δW_s = Fᵀ(G − T_Fᵀ)δq.
- **Theorem 1 (rigid motions, exact, no transpose).** If T_F conserves force and moment about the force-application points and G reproduces rigid motions, the defect is zero for every load and every rigid motion. **Corollary:** for a rigid motion the defect equals −(c·r_F + θ·r_M), so the paper's e_F and e_M are exactly the rigid-body work defects. Plain CRM fails for rotations (lever arm c/4).
- **Theorem 2 (deformations).** If both maps reproduce affine fields at the force points and the load stencils have zero mixed second moment, the defect is O(h²) for fields affine in the chordwise coordinate (bending + twist). Chordwise camber leaves an O(κc²) defect that does not refine away with one chordwise panel (a model limit).
- **Transpose map (van Schie et al.):** the defect is zero by construction, but the geometry error is the load-stencil error, which is O(1) for plain CRM (panel averages sit at mid-chord, not at the force point). This is the accuracy-vs-conservation trade-off that justifies the separate operator.
- **Time-discrete statement:** the per-interval coupled defect written by the coupler equals this formula exactly.

**New operator option.** The mixed-moment hypothesis fails on non-matching meshes, including the 50×150 Table 3 plate (twist defect only first order). The new opt-in key `crm_mixed_moment_constraint: true` adds Σ w (x − x_a)(y − y_a) = 0 as a 4th MC-CRM constraint (`coupling/utils/common_refinement_mesh.py`, passed through `solid/structural_solver.py`). The default is unchanged.

**Verified by** (`studies/work_conservation/operator_verification.py`, results/operator/):
- **Python replica of the fluid geometry:** matches the production Julia code to 1e-16 m.
- **Rigid modes**, max e_W over all levels and meshes:

  | load map / geometry map | CRM geometry | RBF geometry |
  |---|---|---|
  | CRM | 7.9e-2 | 7.9e-2 |
  | MC-CRM | 8.8e-16 | 1.0e-16 |
  | RBF (new) | 9.2e-16 | 1.4e-16 |
  | Shepard (old RBF) | 1.1e-2 | 1.1e-2 |

  The corollary holds to 7e-16. The 1e-6 c edge offset of the CRM geometry operator was removed, which is why MC-CRM and RBF now reach round-off.
- **Deformations**, observed order of e_W at n_span 80→160: bending ≈ 2.0 for all consistent pairs. Twist: 1.98 on matched meshes for MC-CRM; on non-matching meshes 1.31 for MC-CRM vs **2.03 with the mixed-moment constraint**. RBF/RBF 2.0-2.7. CRM/CRM gives O(1) for twist.
- **Coupled smoke runs:** per-interval relative defect ~1e-3, cumulative 2-3e-4. MC-CRM with the mixed-moment constraint on gives a moment residual of 1e-16 in a coupled run, with no fallback panels.

**Paper.** Replace Table 4 with `tables/table4_transfer.tex`, in which the old e_W is labelled as an identity. Add the theorems to Sec. 3.3 and remove the TODO "analytically prove the work conservation statement".

### 3.2 The Heathcote validation now runs through the production solver
**Question answered.** The first-round validation corrections were made in the separate validation files. Those files duplicated the solver and were never verified by the MMS. The paper's Sec. 6 ends with "this is the basis on which we interpret the comparison with experiment", which is only true if the validation uses the verified code. The validation therefore moved to `run.sh`.

**Change.** Every option below is off by default; production runs are bit-identical (checked on a stub load).
- **Root heave (paper Eq. 50):** prescribed at t_{n+1}; velocity and acceleration of the prescribed DOFs come from the same Newmark update. Keys: `root_heave_amplitude`, `root_heave_frequency_hz`, `root_heave_ramp_periods`.
- **Implicit added mass ρπc²/4:** consistent with generalized-α, Rayleigh damping on the structural mass only. Keys: `added_mass_factor`, `added_mass_fluid_density`.
- **Root/tip histories and added-mass kinetic energy** written to `solid_state_history.csv`.
- **Fluid key `core_spreading_beta`.**
- **Solid key `field_output_every`.**

**Verified by:**
- **Solid alone:** root w = Eq. 50 to 1.4e-16 m. FE added mass 7.83898 vs 7.83827 kg/m.
- **Uniform heave through the production fluid:** CP/LE/TE z exact to 1e-17 m; Vkin = −Δh/dt to 1.7e-15 m/s.
- **Side-by-side run** (same coarse case, both solvers):

  | quantity | difference |
  |---|---|
  | tip displacement (max) | 0.67 % |
  | lift (max) | 1.6 % |
  | R | 2.2165 vs 2.2087 |
  | tip lag | 13.74° vs 13.57° |

  The residual difference comes from the old node-map bug (F13) in the separate validation solver.
- **Bug found in the separate solver:** it never passed the viscosity, so FLOWUnsteady's core spreading ran at ν = 1.8e-8 m²/s (Re ≈ 1.7e6) instead of Re = 30 000.

**Removed:** `coupling.py`, `fluid/fluid_validation_span_heave_viscous.jl`, `solid/elastodynamics_reisner_span_for_validation.py`, the unused stand-alone `solid/elastodynamics_reisner_span.py`, `scripts/validation/*`, and the validation notebooks.

**Stability at the Heathcote time step:** see section 5.

### 3.3 Cost setting changed in the study baselines
- **Before:** `force_ramp_iters: 10` (production `config/`). Every time step solved the full nonlinear problem 10 times on a load ramp.
- **Change:** studies use 1. The solver still bisects the load automatically if Newton fails.
- **Verified by:** tip displacement identical to 6e-5 relative (within the Newton tolerance); solid cost 30-50 s → 5 s per step on the 50×150 plate.

### 3.4 Paper baseline
`studies/common/baseline/` holds the Table 3 values: U 8 m/s, ρ 1.0, α 8°, b 0.80 m, c 0.12 m, h/c 0.12, E 30 GPa, ν 0.35, ρ_s 1600, η_m 0.8, η_k 1e-4, 50×150, N_span 80, dt 1e-3, 5 s, 1 particle/step. The exception is the generalized-α pair, which comes from ρ∞ = 0.9 (F1).

The repository `config/` was a different case: U 15, α 5°, b 0.96, c 0.24, E 5 GPa. The previous MMS used it, which is why paper Table 7 quotes σ_surf = 0.0025 b = 2.4 mm. With the Table 3 geometry the MMS values change; `studies/mms/tables/table7_*.tex` lists them.

---

## 4. Repository reorganisation

| new | replaces |
|---|---|
| `studies/common/` (baseline, `run_case.py`, `run_study.py` with `--resume/--shard/--port`, `varflexi_post.py` for figure style, readers and GCI, `env.sh`, `plot_coupling_diagnostics.py`) | `scripts/run_case.py`, `scripts/plot_coupling_diagnostics.py` |
| `studies/work_conservation/` | `notebooks/crm_rbf_*.ipynb`, `notebooks/reverse_transfer_diag*.py`, `scripts/solver/crm_rbf.py` |
| `studies/time_complexity/` | `scripts/solver/time_complexity.py`, `notebooks/time_complexity_analysis.ipynb` |
| `studies/heathcote_validation/` | `scripts/validation/{kG,ramp}.py`, `notebooks/validation_*.ipynb`, `notebooks/dataset/`, the three validation solver files |
| `studies/mms/` (code stays in `verification/mms_2`) | `scripts/solver/mms.py` |
| `studies/parameter_sweeps/` | `scripts/solver/{dt,dx_dy_solid,dy_fluid,pperstep,tip_displacement}.py`, `scripts/validation/{stiffness,Re,Sr}.py`, `notebooks/{convergence,fluidfid_analysis,discretization_analysis,nonlinear_analysis}.py`, `notebooks/analysis.ipynb` |

**Also removed:**
- `plots/` and the root `coupling_history.csv` (F73);
- `notebooks/plots/`;
- `fluid/fluid_explicit_vpm_v10.jl` (F42).

**Kept, decision pending:** `verification/resolution/` (F78-F82).

---

## 5. Open items and decisions for the authors
1. **Fluid instability in the Heathcote case (unresolved; must be fixed before the validation sets).** Every production-path run at kG 1.82 (flexible) blew up after 1.9-4 periods.
   - **Signature:** a span-smooth, period-2 oscillation of the bound circulation on the upstroke, when the plunge velocity of the outer stations reaches 0.3-1.0 U. It gets worse at smaller dt.
   - **Already excluded:** no compact particle reaches a control point before onset. Removing grown-core particles, σ_solver, Γ relaxation 0.5 alone, a 10× larger surface core and dt/2 each failed 2/2.
   - **Pointer:** the explicit post-solve shedding / Γ-relaxation loop.
   - **Next step:** the `stability` set in `studies/heathcote_validation` holds the remaining candidates (relaxation 0.3, relaxation 0.5 with a 2× or 5× core filter, dt 0.01, ...), with the decision rule in its README.
   - **Table 3 baseline:** it has small plunge velocities (static aeroelastic response) and ran 50 steps without problems in the smoke runs, but no long run was made. Watch the first `conv_dt` case.
   - **Previous validation runs:** the same coupling loop exists in the old separate validation solver, so the earlier published validation runs probably only survived because Vkin was zero there (F2).
2. **Heathcote plate properties.** Table 1 of the paper could not be obtained, so the presets are approximate. The published E = 3.4e9 / 2.6e10 plates have wet first modes (1.10 / 0.40 Hz) below the 1.74 Hz forcing and cannot be used with the corrected physics; the `legacy_properties` set documents this.
3. **Compute budget.** Single-thread estimates:

   | study | estimate |
   |---|---|
   | parameter_sweeps, `conv_*` sets | ~160 h |
   | parameter_sweeps, `paper_*` reproductions | ~200 h |
   | Heathcote, all sets | ~900 h |
   | time complexity | ~15 h |
   | work-conservation `operators` | ~10 h |
   | MMS | ~1 h |

   Use shards (`--shard`/`--port`) and more Julia threads for production runs (not for the time-complexity study). Consider fewer kG points or a smaller wake sphere for Fig. 4.
4. **Use the MC-CRM mixed-moment constraint in production?** It gives second-order twist work conservation on non-matching meshes. Its constant is 2-4× larger on matched meshes.
5. **MC-CRM consistency.** MC-CRM still plateaus in the MMS force-transfer study (about 1e-3; finest order −1.32). This is an operator property: it conserves force and moment exactly but is not consistent. Plain CRM and the new RBF are consistent.
6. **Formal coupled order.** The MMS shows order ≈ 2 at r ≤ 4 (spatial errors dominate); the explicit staggering is formally first order.
7. **Rayleigh damping** (Table 3: ≈ 0.9 % in the first bending mode at 15.8 Hz) is not based on material data.
8. **`verification/resolution/`:** keep and repair, or remove.
