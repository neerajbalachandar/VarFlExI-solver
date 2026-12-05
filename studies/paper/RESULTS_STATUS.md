# Paper results: preprint vs. current code (status 2026-12-05, git e46d1ed6 + working tree)

All paper figures and tables are written by **one** notebook, `studies/paper/paper_results.ipynb`
(paired with `paper_results.py`), into

* `studies/paper/figures/<name>.pdf` (manuscript) + `.png` (preview)
* `studies/paper/tables/<name>.tex` (+ `.csv` for measured values)
* `studies/paper/tables/paper_results_report.md`: which item was written or skipped, and why.

The study analyses (`studies/*/run.sh --analyse-only`) now write only their own tables/CSV;
their diagnostic figures are saved only with `VARFLEXI_DIAGNOSTICS=1`.

Legend: **OK** = generated from current results; **CHANGES** = generated, the preprint text/values must
be updated; **TO RUN** = simulations not run yet (command in `studies/COMMANDS.md`, section "P. Paper revision").

| Paper item | Output file | Status | Source results |
|---|---|---|---|
| Table 3 baseline | `tables/table3_baseline.tex` | CHANGES | `studies/common/baseline/*.yaml` |
| Table 4 transfer metrics | `tables/table4_work_conservation.tex` | CHANGES | `work_conservation/tables/wc_table1_conservation.csv` |
| Table 5 Heathcote parameters | `tables/table5_heathcote.tex` | CHANGES (open decision) | `heathcote_validation/cases.yaml`, `baseline/` |
| Fig. 3 Heathcote tip history | `figures/fig3_heathcote_tip_history.pdf` | TO RUN (blocked) | `heathcote_validation/results/fig3_kg182/`, `resolution/` |
| Fig. 4 Heathcote a_tip/a_root | `figures/fig4_heathcote_amplitude_ratio.pdf` | TO RUN (blocked) | `heathcote_validation/results/fig4_kg_sweep/` |
| Table 6 time complexity | `tables/table6_time_complexity.tex` | TO RUN | `time_complexity/results/paper_table6/` |
| (new) time-complexity figure, Sec. 5.1 | `figures/fig_time_complexity.pdf` | TO RUN | `paper_table6/`, `particle_growth/` |
| Table 7 MMS orders | `tables/table7_mms_orders.tex` | CHANGES | `mms/results/` |
| Fig. 5 MMS | `figures/fig5_mms.pdf` | CHANGES (regenerated) | `mms/results/` |
| (new) Fig. 5b MMS, finite rotations | `figures/fig5b_mms_finite.pdf` | TO RUN (`mms/run.sh finite`) | `mms/results/structural/*_finite*`, `coupled/two_way_finite/` |
| Table 8 sweep ranges | `tables/table8_sweeps.tex` | OK | `parameter_sweeps/cases.yaml` |
| (legacy) Table 8b sweep QoIs | `tables/table8b_sweep_qois.tex` | DROPPED (revision plan 23) | `parameter_sweeps/results/paper_*` |
| (legacy) Fig. 6 tip displacement vs dt | `figures/fig6_dt_tip_displacement.pdf` | DROPPED (replaced by Fig. A1; drawn only if paper_* is run) | `parameter_sweeps/results/paper_dt/` |
| (legacy) Fig. 7 C_L, mean C_l(y/b) vs dt | `figures/fig7_dt_lift.pdf` | DROPPED (replaced by Fig. A1; drawn only if paper_* is run) | `paper_dt/` |
| (legacy) Fig. 8 same vs N_span | `figures/fig8_nspan_lift.pdf` | DROPPED (replaced by Fig. A1; drawn only if paper_* is run) | `paper_nspan/` (+ `paper_dt/dt_0.001` as N_span = 80) |
| (legacy) Fig. 9 C_L, C_D vs particles/step | `figures/fig9_pps_lift_drag.pdf` | DROPPED (replaced by Fig. A1; drawn only if paper_* is run) | `paper_pps/` (+ `paper_dt/dt_0.001` as p = 1) |
| Table 9 reconstruction settings | `tables/table9_reconstruction.tex` | CHANGES (was empty) | `mms/results/coupled/two_way/level_*` |
| Table 10 reconstruction grid check | none | NO DATA | needs a new MMS hook (below) |
| Table 11 MMS parameters | `tables/table11_mms_parameters.tex` | CHANGES (caption) | `mms/mms_config.yaml` |
| (new) Table 4b work defect under refinement | `tables/table4b_wc_refinement.tex` | OK (copied) | `work_conservation/tables/wc_table2_refinement.*` |
| (new) Table 4c force-transfer consistency | `tables/table4c_wc_consistency.tex` | OK (copied) | `work_conservation/tables/wc_table4_consistency.*` |
| (new) Table 4d coupled energy balance | `tables/table4d_wc_coupled.tex` | TO RUN | `work_conservation/results/operators/` |
| (new) Fig. 4b Heathcote phase lag (cf. Heathcote Fig. 5b) | `figures/fig4b_heathcote_phase_lag.pdf` | TO RUN | `heathcote_validation/results/fig4_kg_sweep/`, `fig3_kg182/` |
| (new) Heathcote ramp independence | `figures/fig_heathcote_ramp.pdf` | TO RUN | `heathcote_validation/results/ramp/` |
| (new) Table 5b R and phase vs experiment (GCI bands) | `tables/table5b_heathcote_results.tex` | TO RUN | Heathcote paper sets |
| (new) Table 5c Heathcote numerical checks | `tables/table5c_heathcote_numerics.tex` | TO RUN | `resolution/`, `ramp/`, `sphere_sensitivity/`, `stability*/` |
| (new) Table 6b cost exponents | `tables/table6b_tc_exponents.tex` | TO RUN | `time_complexity/tables/tc_fits.csv` (scaling sets, never smoke) |
| Table 8 (now: Appendix A refinement levels) | `tables/table8_sweeps.tex` | CHANGES | `parameter_sweeps/cases.yaml` (conv_* + physical_stiffness) |
| (new) Table A1 convergence: observed order + GCI | `tables/tableA1_convergence_gci.tex` | TO RUN | `parameter_sweeps/results/conv_*` |
| (new) Fig. A1 convergence | `figures/figA1_convergence.pdf` | TO RUN | `parameter_sweeps/results/conv_*` |
| (new) Table A2 stiffness study | `tables/tableA2_physical_stiffness.tex` | TO RUN | `parameter_sweeps/results/physical_stiffness/` |
| (new) Fig. flutter (U-sweep + p-k) | `figures/fig_flutter.pdf` | TO RUN | `flutter/results/u_sweep/`, `linear_pk/` |
| (new) Table flutter | `tables/table_flutter.tex` | TO RUN | `flutter/results/u_sweep/` |
| (new) Table finite-rotation gate | `tables/table_finite_rotation_gate.tex` | OK (1 item open: coupled finite-range run) | `finite_rotations/tables/` |

## Item by item

### Table 3 / Eq. (30)
* alpha_m, alpha_f = **0.4211, 0.4737** (rho_inf = 0.9), not 0.1, 0.2. Eq. (30) must state the
  Chung-Hulbert relations alpha_m = (2 rho_inf - 1)/(rho_inf + 1), alpha_f = rho_inf/(rho_inf + 1).
* Transfer method: production uses **MC-CRM loads / CRM geometry** (`crm_moment_conservative: true`),
  not plain CRM. If you switch production to MC-CRM_l + P2 trace, do it before the long runs
  (decision 2 below); the table picks it up automatically.
* t_tot = 5 s is the baseline value; the sweeps run 1.5 s (t* = 100), stated in the Table 8 caption.

### Table 4 (Sec. 4.1)
| Loads / geometry | e_F | e_M | e_W bend | e_W twist |
|---|---|---|---|---|
| RBF / RBF, paper | 7.2e-16 | 4.8e-15 | 2.5e-4 | 9.4e-6 |
| RBF / RBF, now | 7.2e-16 | 4.8e-15 | 2.5e-4 | 9.4e-6 |
| CRM / CRM, paper | 8.5e-15 | 8.8e-2 | 2.3e-4 | 5.0e-1 |
| CRM / CRM, now | 8.5e-15 | 8.8e-2 | 2.3e-4 | 5.0e-1 |
| MC-CRM / CRM, paper | 1.6e-15 | 1.7e-15 | 1.9e-4 | 3.8e-5 |
| MC-CRM / CRM, now | 1.8e-15 | **4.2e-16** | 2.0e-4 | **2.0e-5** |
| MC-CRM+mu / CRM, now (new row) | 1.6e-15 | 1.7e-15 | 2.0e-4 | 3.8e-5 |
| MC-CRM_l / CRM, now (new row) | 8.8e-16 | 5.3e-16 | 2.5e-4 | 5.3e-5 |
| MC-CRM_l / P2 trace, now (new row) | 8.8e-16 | 5.3e-16 | 1.9e-4 | 4.0e-5 |

The preprint's MC-CRM row is the current MC-CRM+mu row. A rigid-motion e_W column was added
(CRM 1.6e-2, all others ≤ 2e-16). The text after the table is wrong: it says CRM e_M = 1.17e-1
(now 8.8e-2) and RBF e_M = 3.15e-14 (now 4.8e-15). "Table ??" should be `\ref{tab:work_conservation}`.
The full section text is in `work_conservation/tex/work_conservation_section.tex`. The coupled-run
table `work_conservation/tables/wc_table3_coupled.tex` stays labelled SMOKE until the `operators` set has run.

### Table 5, Figs. 3-4 (Sec. 5)
* The preprint values (E = 3.4e9 / 2.6e10 Pa, nu = 0.35, 80 cycles) are not what the study runs:
  the wet first modes of those plates (1.10 / 0.40 Hz) lie below the 1.74 Hz forcing
  (`heathcote_validation/README.md`). The study presets are steel-like (E = 2e11 Pa, nu 0.3) with
  h = 1.00 / 3.53 mm, rho_s = 10 900 / 4 535 kg/m^3, and 14 cycles (3T ramp, 5T settle, 6T fit).
  **Open decision 1**: which plate properties go in the paper. Table 5 is generated from whatever is
  in `cases.yaml` (`python make_cases.py` after editing).
* Figs. 3-4 cannot be produced yet: every coupled Heathcote run longer than ~2 periods diverged (fluid
  instability, README "Known issue"). Run the `stability` set first.
* The figures are now one double-column figure each, panels (a) flexible and (b) inflexible, instead
  of two sub-figures. Fig. 3 draws Heathcote's digitised points as markers (no fitted curve) and a GCI
  band when the `resolution` set is complete.

### Table 6 + new time-complexity figure (Sec. 4.2 / 5.1)
* The preprint's Table 6 only lists the parameters and Sec. 5.1 is empty. The table now reports
  the measured wall time per step (mean ± 95 % CI over 3 repeats) and the fluid / structure / transfer
  shares for the 8 cases. The figure has (a) a stacked component bar per case and (b) the per-step
  fluid cost against the particle count with the fitted exponent and N log N / N^2 reference lines.

### Table 7, Fig. 5 (Sec. 6)
Least-squares orders, preprint → now:

| Quantity | Preprint | Now |
|---|---|---|
| scalar gen.-alpha | 1.99 | 1.99 |
| plate spatial L2 (u0, w, theta_y) | 3.53-3.90 | 3.58, 3.72, 3.73 |
| plate spatial H1 (w, theta) | 2.02, 2.79 | 2.05, 2.76 |
| plate temporal (u0, w, theta_y) | 2.10, 1.93, 2.00 | 2.10, 1.93, 2.00 |
| force e_w CRM, MC-CRM, RBF | 2.01, n.m. (1.36), 2.01 | 2.01, n.m. (1.36), 2.01 |
| force e_w **MC-CRM_l** | – | **2.01** |
| displacement LE CRM, RBF | 1.96, 2.99 | 1.96, 2.99 |
| displacement LE **P2 trace** | – | **2.99** (identical to RBF: both exact for the target geometry) |
| rVPM spatial (u, omega) | 1.57, 1.48 | **1.11, 1.02** (finest pair 1.31, 1.25) |
| rVPM temporal | 3.00, 3.00 | 3.00, 3.00 |
| coupled Γ, F, CP geom., edge geom. | 2.31, 2.18, 1.99, 2.07 | **2.22, 2.13, 1.70, 1.99** (r = 1, 2, 4, 8) |
| coupled plate (w, theta_y, u0) | 1.42, 2.22, 2.45 | **1.17, 1.69, 2.23** |
| coupled particles (CP, grid u, grid omega) | 0.84, 0.68, 0.60 | **0.89, 0.74, 0.67** |
| controls: prescribed Γ / no surface velocity | 2.31 / 0.69 | 2.31 / 0.69 |

Text changes in Sec. 6.2:
* the two-way coupled study now uses **r = 1, 2, 4, 8** (the control cases r = 1, 2, 4);
* the free-space rVPM spatial study uses l_p = 30 → 7.5 mm over **5 levels** and its orders are
  1.11 / 1.02 (finest pair 1.31 / 1.25), not 1.57 / 1.48 and finest 1.85 / 1.80;
* "plate spatial L2 3.53-3.90": the range is now 3.58-3.86 (incl. theta_x);
* add MC-CRM_l (2.01) and the P2-trace geometry (2.99).

Fig. 5 keeps the preprint's 2×2 layout with the order in each legend entry; panel (b) adds MC-CRM_l
and the P2 trace; panel (c) uses l_p/l_p0 on the x axis (the order is measured against l_p); panel (d)
has the fourth level.

### Appendix A (revision plan P5 / item 23): conv_* sets replace Figs. 6-9
* Table 8 now lists the refinement levels of `conv_dt`, `conv_dt_fixed_sigma`, `conv_nspan`, `conv_pps`,
  `conv_solid_mesh` (r = 2) and of the `physical_stiffness` study (E = 1, 3, 10, 30 GPa; the 30 GPa case
  is now part of the set instead of a reuse of `paper_dt/dt_0.001`).
* Table A1: observed order, Richardson extrapolate and GCI_fine of mean C_L, C_D, tip deflection and f_1.
  Fig. A1: relative error vs h/h_finest with the formal slope. Table A2: the E study.
* The legacy reproduction below is kept (`parameter_sweeps/run.sh paper_legacy`), but the notebook draws
  Figs. 6-9 / Table 8b only if those sets exist.

### (legacy) Table 8, Figs. 6-9 (Appendix A.1 of the preprint)
* The sets `paper_dt`, `paper_nspan` and `paper_pps` reproduce the preprint cases exactly: dt 0.05, 0.01
  and 0.001 s (+ 0.0005 s for the spanwise mean), N_span 20/110/200, 1/2/3 particles/step, T = 1.5 s.
  They are not run yet.
* Improvements over the preprint figures:
  * Fig. 6 overlays the dt = 0.0005 s reference in each panel.
  * Fig. 8 adds the N_span = 80 baseline, which is free because it is `paper_dt/dt_0.001`.
  * Every spanwise mean uses the window t* ∈ [50, 100], shaded in the time histories.
  * Fig. 9 fixes the panel (d) label: C̄_d, not C̄_D.
* The new Table 8b lists the mean C_L, mean C_D, mean and peak tip deflection, and f_1 for every case,
  so the text's convergence claims can quote numbers.

### Tables 9-11 (Appendices A.4, B)
* **Table 9** is now filled for the coupled MMS:
  * grid 16×9×7 nodes, so h_r = 0.050 m;
  * σ_min = 0.038 / 0.027 / 0.019 / 0.014 m;
  * 552 / 1472 / 4224 / 11752 particles, all free (no bound particles in the reconstruction).
  * **Inconsistency:** Eq. (73) requires h_r ≤ σ_min/3, but h_r/σ_min = 1.3-3.7. Either change the
    text to describe the coarse probe grid actually used (the errors are point-wise ℓ2 norms on
    fixed nodes, not quadrature of a resolved field), or refine `coupled.grid.nodes` in
    `mms/mms_config.yaml` and rerun the coupled MMS. Meeting the criterion at r = 8 needs
    h_r ≈ 4.5 mm, i.e. about 170×80×60 nodes.
* **Table 10** has no data: the MMS keeps no particle states, so the base/refined-grid comparison
  needs a hook that re-evaluates one level on two grids. Remove the table or ask for that hook.
* **Table 11** values match the preprint (α_m, α_f = 0.4211, 0.4737). The caption now says that the
  plate spatial study uses Θ(y) = θ0[1 − cos(πy/2b)], so the target is not P2-exact, while the coupled
  study uses Θ = θ0(y/b)² and the temporal study a P2-exact bending field. Eq. (52) should mention this.

### New in the revision (TODO.md section 4)
* **Heathcote (P0):** fluid fix = inner fixed-point iteration on Gamma (`inner_gamma_iterations`, Aitken),
  applied to the paper sets by `heathcote_validation/run.sh paper` via `--override` (`HC_FIX`, default
  `inner5`); candidates and the 6T confirmation are reported in Table 5c. Fig. 4 is reduced to kG 0.5, 0.9,
  1.3 and 1.82 by default (`HC_FIG4=full` for all). New: phase-lag figure, ramp figure, Tables 5b/5c.
* **Flutter (P1):** `studies/flutter/` U-sweep + linear p-k. The homogeneous plate diverges (U_D ≈ 20 m/s)
  before it flutters (≈ 58 m/s); the figure/table report divergence, torsion damping and the post-critical
  response. A true flutter/LCO case needs a chordwise mass offset or an external benchmark.
* **Transfer:** RBF on the P2 trace (`rbf_source_space: p2_trace`) in Table 4, Table 7 and the MMS.
* **Cost (P3):** Table 6b exponents from the scaling sets only.
* **MMS (P4):** coupled levels r = 1, 2, 4, 8 for all three variants.
* **MMS, finite rotations (new):** the paper MMS now also verifies the geometrically exact plate
  (`rotation_model: finite`). Before this, it used only the small-rotation model at theta0 = 0.02 rad, so
  it did not verify the finite model. The `finite_rotations/verify.py` MMS builds its source from the
  production forms themselves, so it checks convergence but not the transcription.
  * Structural: spatial (static, rotations up to 1.2 rad) and temporal (successive-dt differences;
    Omega = 4e4 rad/s, no damping, so that the director rotary inertia carries ~15 % of the
    rotation-equation source).
  * Coupled: variant `two_way_finite`, rotations up to 0.64 rad.
  * The source is an independent transcription: energy derivative, Rodrigues director, exact d_tt.
  * Each run writes term-visibility ratios, i.e. the share of the source that only the finite terms
    produce.
  * Outputs: new rows in Table 7, new blocks in Table 9, a note in Table 11, new Fig. 5b
    (`fig5b_mms_finite`).
  * Command: `studies/mms/run.sh finite` (or `paper`).
  * Paper text to update: Sec. 6-7 (the MMS covers both rotation models); the finite-rotation section
    can cite Table 7 / Fig. 5b.

## Decisions for the authors before the long runs
1. Heathcote plate properties: keep the study presets, or something else? (Table 5, Figs. 3-4.)
2. Production transfer operator: MC-CRM / CRM (current default) or MC-CRM_l / P2 trace?
   * Run the work-conservation `operators` set first; it is designed to decide this.
   * The choice changes Table 3 and every coupled result (time complexity, sweeps, Heathcote).
3. Rotation model: `rotation_model: small` stays the production default.
4. Tables 9-10: change the text, or refine the grid / add the hook.
5. Heathcote fluid fix (`HC_FIX`, default the inner Gamma iteration with relaxation 1.0) and Fig. 4 extent
   (`HC_FIG4`, default reduced).
6. Flutter case: report divergence of the homogeneous plate, or add a mass offset / external benchmark.
7. Cost claim: add a mesh-based reference run (revision plan P3) or drop "lower cost".
