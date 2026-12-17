# VarFlExI: experiments run and results for the paper (status 2026-12-14)

This report lists every study and what it found, and says which items go in the paper. It covers the
results as they are in the repository on 2026-12-14, after the last `studies/paper/run.sh` (all
Heathcote cases rerun with generalized-α ρ∞ = 0).

The paper figures and tables are in `studies/paper/figures/` and `studies/paper/tables/`.
`tables/paper_results_report.md` lists each one as written or skipped.

Labels used below:

| label | meaning |
|---|---|
| **MAIN** | goes in the main text |
| **APPENDIX** | goes in an appendix |
| **TEXT** | not a table or figure; one or two sentences in the text |
| **OPTIONAL** | your call; the paper is complete without it |
| **DROP** | do not put in the paper |
| **MISSING** | the paper needs it, but the runs have not been done |

---

## 1. Overview

**Figure set (figure revision, drawn by `paper_figures.py`, called from `paper_results.py`; caption drafts in `manuscript_figures.tex`):**

| figure | file | content |
|---|---|---|
| 1 | `fig1_interface` | meshes, load map T_F (production MC-CRM_ℓ weights), geometry map G |
| 2 | `fig2_time_step` | one staggered step, time levels as in the code |
| 3 | `fig3_work_conservation` | work defect, twist / bending / force-MMS, 3 pairs (CRM/CRM, MC-CRM_ℓ/CRM, RBF/RBF), non-matching |
| 4 | `fig4_mms_components` | plate space, plate time, transfer, rVPM space |
| 5 | `fig5_mms_coupled` | coupled MMS: interface, plate, particle fields |
| 6 | `fig6_heathcote_history` | tip history at k_G 1.82 (replaces fig3_heathcote_tip_history) |
| 7 | `fig7_heathcote_sweep` | R and phase lag vs k_G (replaces fig4 + fig4b) |
| 8 | `fig8_divergence` | V–f, static twist, twist histories (replaces fig_flutter) |
| A.1 | `figures/sweeps/sweep_*` (11 files) | baseline histories (1x2), N_span solutions (1x3), dt / particles start-up (1x2), errors vs refinement (2x2) |


| # | study | what was run | headline result | paper items | decision |
|---|---|---|---|---|---|
| 1 | Baseline configuration | – | production settings: MC-CRM$_\ell$ loads / CRM geometry, ρ∞ 0.9, dt 1 ms, 80 stations, 50×150 plate | Table 3 | **MAIN** |
| 2 | Code verification (MMS) | plate, integrator, transfer operators, rVPM, coupled solver at r = 1, 2, 4, 8; negative control; finite-rotation plate | every component converges at or near its design order; the negative control fails as it should | Table 7, Fig. 5, Fig. 5b, Table 9, Table 11 | **MAIN** (Tables 9, 11: **APPENDIX**) |
| 3 | Finite-rotation plate checks | 12 standalone and coupled checks | 12 of 12 pass; the small- and finite-rotation plates differ by 4 % in tip deflection at 0.75 rad tip rotation | finite-rotation gate table | **APPENDIX** (or MAIN if the finite plate is a claimed contribution) |
| 4 | Work conservation at the interface | offline checks of 3 operator pairs (CRM/CRM, RBF/RBF, MC-CRM$_\ell$/CRM); refinement study; 3 coupled runs, 500 steps each | MC-CRM$_\ell$ conserves force and moment to round-off, and its work defect falls at order 2. CRM does not conserve moment, and its twist work defect stays at 0.5 | operator conservation; work defect refinement; force-transfer consistency; coupled energy balance | conservation: **MAIN**; others: **MAIN** or **APPENDIX** |
| 5 | Convergence of the coupled solution | 4 refinement sets (dt, N_span, particles per step, plate mesh), 13 cases | numerical uncertainty (GCI) ≤ 0.66 % for every quantity; N_span is the largest source | Table 8, Table A1, Fig. A1 (errors), Fig. A2 (solutions) | **APPENDIX** |
| 6 | Aeroelastic instability | linear p-k analysis + 8 coupled runs at U = 8 to 40 m/s | coupled solver: stable at 16 m/s, diverges at 20 m/s; p-k predicts divergence at 19.8 m/s and flutter only at 58 m/s | flutter table, flutter figure | **MAIN** |
| 7 | Heathcote validation | 22 coupled runs: 2 plates × 10 k_G + 2 resolution levels | inflexible plate: R within 3.1 %, lag within 1.8°. Flexible plate: matches up to k_G 0.9, then R too high and lag too low (+13 % and −10° at k_G 1.82) | Table 5, 5b, 5c, Figs. 3, 4, 4b | **MAIN** |
| 8 | Computational cost | **not run** | – | Table 6, Table 6b, cost figure | **MISSING** |
| 9 | Stiffness study (E = 1 to 30 GPa) | **not run** | – | Table A2 | **MISSING** if the abstract keeps its claim of a structural-property study; otherwise **DROP** |
| 10 | Reconstruction grid check | no data (the MMS does not save particle states) | – | Table 10 | **DROP** |
| 11 | Legacy preprint sweeps | not run; replaced by study 5 | – | preprint Figs. 6–9, Table 8b | **DROP** |

---

## 2. Study by study

### 2.1 Baseline configuration: Table 3 (MAIN)

`tables/table3_baseline.tex`. The table is the clamped flexible wing that studies 4–6 start from.

| parameter | value |
|---|---|
| flow | U∞ = 8 m/s, α = 8°, ρ_f = 1.0 kg/m³ |
| wing | span b = 0.8 m, chord 0.12 m, h/c = 0.12 |
| plate material | E = 30 GPa, ν_s = 0.35, ρ_s = 1600 kg/m³; Rayleigh damping η_m 0.8 s⁻¹, η_k 1e-4 s |
| integrator | generalized-α ρ∞ = 0.9, so α_m = 0.4211 and α_f = 0.4737 |
| discretisation | 50×150 plate, 80×1 panels, dt 1 ms, 1 particle per step, t_tot 5 s |
| transfer | MC-CRM$_\ell$ (loads) / CRM (geometry); small-rotation plate |

**Text to change from the preprint:**
- **Eq. (30):** state the Chung–Hulbert relations α_m = (2ρ∞−1)/(ρ∞+1) and α_f = ρ∞/(ρ∞+1). The preprint gives α_m 0.1 and α_f 0.2, which are wrong.
- **Transfer:** the production load transfer is now MC-CRM$_\ell$, because MC-CRM fails its convergence test (2.2, 2.4).
- **Heathcote setting:** say that Heathcote uses ρ∞ = 0 (2.7).

### 2.2 Code verification, MMS: Table 7, Figs. 4 and 5 (MAIN); Tables 9 and 11 (APPENDIX)

Source: `mms/results/MMS_REPORT.md`. The coupled run with MC-CRM$_\ell$ is reported in `mms/results/line_mccrm/MMS_REPORT.md`.

Least-squares observed orders over all levels:

| component | expected | observed | verdict |
|---|---|---|---|
| self-tests (Jacobians, divergence, Julia/Python agreement) | round-off | 1e-10 to 1e-16 | 11/11 PASS (TEXT, one sentence) |
| scalar generalized-α | 2 | 1.99 | PASS |
| plate, spatial L² (u₀, w, θ_x, θ_y) | 3 | 3.58, 3.72, 3.86, 3.73 | PASS |
| plate, spatial H¹ (w, θ) | 2 | 2.05, 2.76 | PASS |
| plate, temporal (u₀, w, θ_y) | 2 | 2.10, 1.93, 2.00 | w, θ_y PASS; **u₀ flagged** (see note 1) |
| force transfer, plate response e_w: CRM, MC-CRM$_\ell$, RBF, RBF on P2 trace | 2 | 2.01 for all four | PASS |
| force transfer, MC-CRM (former production) | 2 | pairs 2.59, 2.44, **−1.32** (fit 1.36) | **FAIL** (reason for the switch to MC-CRM$_\ell$) |
| displacement transfer, leading edge: CRM; RBF, P2 trace, RBF on P2 trace | 2 | 1.96; 2.99 for the other three | PASS |
| rVPM free space, spatial (u, ω) | 1.5 | 1.11, 1.02 (finest pair 1.31, 1.25) | PASS (see note 2) |
| rVPM, temporal (RK3) | 3 | 3.00, 3.00 | PASS |
| coupled two-way, r = 1, 2, 4, 8 (Γ, F, CP geometry, edge geometry) | 1 | 2.22, 2.13, 1.70, 1.99 | PASS |
| coupled two-way: plate (w, θ_y, u₀) | 1 | 1.17, 1.69, 2.23 (CRM run; finest pair 0.50, 0.53) | **see note 3** |
| coupled two-way: particle fields (CP velocity, grid u, grid ω) | 1 | 0.89, 0.74, 0.67 | PASS (see note 2) |
| prescribed-structure control (Γ) | 1 | 2.22 | PASS |
| negative control: surface velocity omitted (Γ) | must stall | 0.43 (stalls near 1 % error) | stalls, as it should; this shows the fluid sees the plate velocity |
| finite-rotation plate, spatial L² (u₀, w, θ_x, θ_y), rotations up to 1.21 rad | 3 | 3.70, 3.73, 3.90, 3.79 | PASS |
| finite-rotation plate, spatial H¹ (w, θ) | 2 | 2.06, 2.76 | PASS |
| finite-rotation plate, temporal (successive-dt differences) | 2 | 2.01, 2.00, 2.00, 1.99 | PASS |
| coupled two-way, finite rotations (Γ, F; plate w, θ_x, θ_y, u₀) | 1 | 1.28, 1.46; 1.85, 2.35, 2.25, 1.99 | PASS |

**Notes for the text:**
1. **Plate temporal u₀.** The least-squares order is 2.10, but the pairwise orders fall to 1.22 on the finest pair, so the report marks it FAIL. u₀ is the in-plane displacement and is very small in this test, so the finest level is probably at the error floor. Either say so, or quote w and θ_y only.
2. **rVPM spatial orders.** The observed orders (1.0–1.3 for the free-space field, 0.7–0.9 for the coupled particle fields) are below the nominal 1.5. They are still rising as the grid is refined. State that the asymptotic range is reached only on the finest levels. In Fig. 5(d), the grid-velocity error is also large in size (about 60 % at r = 1, 12 % at r = 8) compared with the other coupled quantities (0.01–1 %). It is measured on the coarse fixed probe grid (note 4), which should be said where Fig. 5(d) is discussed.
3. **Coupled plate rows (decision needed).** Table 7's coupled rows come from the **CRM** run, where the plate w and θ_y orders drop to about 0.5 on the finest pair. The coupled MMS with the production **MC-CRM$_\ell$** transfer has also finished (`mms/results/line_mccrm/`). There, every quantity passes: plate w, θ_x, θ_y, u₀ = 1.27, 1.79, 1.51, 2.21; Γ 2.22; F 2.13; CP geometry 1.71; edge geometry 1.97. **Recommended:** report the MC-CRM$_\ell$ run in Table 7, because it is the production transfer. Table 7 currently still shows the CRM run; switching it needs a change in `paper_results.py`.
4. **Table 9 inconsistency (still open).** Eq. (73) requires h_r ≤ σ_min/3. The coupled MMS uses h_r = 0.05 m, so h_r/σ_min = 1.3–3.7. Either reword the text to describe the coarse fixed probe grid that is actually used (point-wise errors on fixed nodes), or refine the grid and rerun. Rewording is the cheaper option.
5. **Table 11.** The values match the preprint. Its caption now describes the three target fields and the finite-rotation MMS. Eq. (52) should say the same.

### 2.3 Finite-rotation plate: gate table (APPENDIX)

`tables/table_finite_rotation_gate.tex`, 12/12 pass.

| check | result |
|---|---|
| rigid-rotation patch (0.5–3 rad) | strains 1e-13, energy 1e-27 |
| objectivity under a superposed 1 rad rotation | orders 3.9–4.0 (small-rotation model: 2.8) |
| rotated cantilever, body-frame response | difference reaches the discretisation level |
| roll-up to a full circle | orders 3.2, 4.1 |
| large-rotation cantilever (Sze et al. 2004) | tip w 6.6991 vs elastica 6.6996 at ny = 40 |
| spatial MMS | L² order ~3.1, H¹ order 2.0 |
| temporal MMS | order 2.0 |
| Newton | Taylor-test slope 2.00; quadratic convergence |
| transfer with finite rotations | rigid rotation conserved to round-off |
| coupled run with tip rotation 0.75 rad | finite and small-rotation tip w differ by **4.06 %** |
| coupled run at small deflection | finite = small to 4 digits (tip w 7.979e-2 vs 7.984e-2 m) |

**For the text:** the 4 % figure bounds the error of the default small-rotation plate at 0.75 rad. Use it where the flutter and Heathcote cases bend a lot (2.6).

### 2.4 Work conservation (MAIN; refinement, consistency, coupled tables MAIN or APPENDIX)

Only three pairs (loads / geometry) are in the study: CRM/CRM, RBF/RBF and MC-CRM$_\ell$/CRM (production).
Paper tables (`studies/paper/tables/`):
* `table_wc_operator_conservation`;
* `table_wc_work_defect_refinement`;
* `table_wc_force_transfer_consistency`;
* `table_wc_coupled_energy_balance`.

**Operator conservation (Table 3 mesh, elliptic load).**

| loads / geometry | e_F | e_M | e_W rigid | e_W bend | e_W twist |
|---|---|---|---|---|---|
| CRM / CRM | 8.5e-15 | **8.8e-2** | **1.6e-2** | 2.3e-4 | **0.50** |
| RBF / RBF | 7.2e-16 | 4.8e-15 | <1e-16 | 2.5e-4 | 9.4e-6 |
| **MC-CRM$_\ell$ / CRM (production)** | 8.8e-16 | 5.3e-16 | 1.9e-16 | 2.5e-4 | 5.3e-5 |

**Work defect under refinement, n_span 80 → 160.**
- Bending: order 2.0 for all three pairs.
- Twist:
  - CRM stays at 0.50 (order 0).
  - MC-CRM$_\ell$ / CRM: order 2.00 on matched and non-matching meshes.
  - RBF / RBF: order 2.00 on matched meshes and 2.67 on non-matching ones, where μ/(ch) ≈ 1e-2 and the rate is not clean.

**Force-transfer consistency (MMS).**

| operator | e_w (n_span 64) | order |
|---|---|---|
| CRM | 8.6e-5 | 2.00 |
| MC-CRM$_\ell$ | 7.0e-5 | 2.00 (aligned and cut) |
| RBF | 3.5e-5 | 2.00 (aligned); cut non-monotone (2.00, 0.75, 2.76) |

**Coupled energy balance** (Table 3 discretisation, 499 intervals). The cumulative defect is the absolute value.

| loads / geometry | median e_W^k | abs. cumulative defect | mean e_M |
|---|---|---|---|
| CRM / CRM | 2.0e-3 | 5.9e-5 | **7.4e-2** |
| MC-CRM$_\ell$ / CRM | 2.3e-3 | 7.4e-5 | 1.5e-15 |
| RBF / RBF | 2.3e-3 | 7.5e-5 | 1.4e-15 |

Status: **provisional**. These runs were made at revision 708ee1cd (2026-12-08/09), before the 2026-12-12 code changes. Rerun them with `cd studies/work_conservation && ./run.sh paper`.

**For the text:**
- The coupled energy balance does not distinguish the operators.
- The moment error, and a clean second-order rate on every mesh without a support radius, justify MC-CRM$_\ell$.
- MC-CRM$_\ell$ is **not** uniformly more accurate than RBF: RBF has the smaller MMS error constant.
- One mesh and 0.5 s is a coupled comparison, not a convergence study.
- The no-transpose result is conditional: exact for rigid modes when T_F conserves force and moment, and second order under H1–H5.
- In the text after the conservation table, change CRM e_M 1.17e-1 → 8.8e-2 and RBF e_M 3.15e-14 → 4.8e-15. Replace "Table ??" with `\ref{tab:work_conservation}`.

### 2.5 Convergence of the coupled solution: Table 8, Tables A1/A1b, the eleven `figures/sweeps/` files (APPENDIX)

Since 2026-12-17 the formal order of the time step is 1 (`conv_dt`, staggered exchange, first order in time; it was 2). It enters only where the convergence is oscillatory (C_L, tip deflection), where it triples their GCI. Figs. A1/A2 were replaced by eleven single-axes files drawn by `sweep_figures.py` (fig:sweep_baseline, fig:sweep_nspan, fig:sweep_transients, fig:sweep_errors); new tables `tabA1_convergence` and `tabA1b_baseline_error`. The numbers below are those of the current tables.

The Table 3 wing was started impulsively and run for 1 s, refining one quantity at a time with r = 2. Shared values on the baseline level:

| quantity | baseline value |
|---|---|
| mean C_L | 0.609 |
| mean C_D | 0.01756 |
| mean tip deflection | s_tip/c = 1.047e-3, i.e. 0.126 mm |
| first frequency f₁ | 15.90 Hz |

GCI_fine (%) on the three finest levels:

| refined quantity | C_L | C_D | tip defl. | f₁ | observed behaviour |
|---|---|---|---|---|---|
| dt (4 → 0.5 ms) | 0.48 | 0.26 | 0.31 | 0.07 | C_L and tip oscillatory (formal p = 1 used); C_D p 1.4; f₁ p 1.3 |
| N_span (20 → 160) | **0.56** | 0.27 | **0.66** | 0.003 | monotone, p 0.90–0.96 (formal 1): in the asymptotic range |
| particles per step (1, 2, 4) | 0.08 | 0.09 | 0.15 | 0.001 | oscillatory, changes at the 0.1 % level |
| plate mesh (13×38 → 100×300) | 8e-5 | 3e-4 | 3e-5 | 1e-4 | negligible |

Error of the **baseline level itself** (Table 3 values, against the Richardson extrapolate; `tabA1b_baseline_error`, signed there):

| refined quantity | C_L | C_D | tip defl. |
|---|---|---|---|
| N_span (80 vs extrapolated) | 0.87 % | 0.41 % | 1.03 % |
| dt (1 ms vs extrapolated) | 0.76 % | 0.57 % | 0.49 % |
| particles per step (p = 1) | 0.07 % | 0.08 % | 0.35 % |
| plate mesh (50×150) | < 0.001 % | < 0.001 % | < 0.001 % |

**For the text:**
- GCI_fine is the uncertainty of the *finest* level (N_span 160, dt 0.5 ms). The production runs use the baseline (N_span 80, dt 1 ms), whose error is about 1 % in C_L and tip deflection, mainly from N_span. Quote both: "the finest levels are converged to below 0.7 %; the Table 3 discretisation carries about 1 %".
- N_span dominates the uncertainty, and it converges at its formal first order (clean slope-1 lines in `sweep_error_nspan`).
- Particles per step and plate mesh are converged at the baseline; their error curves are non-monotone only because the changes are at the 0.1 % (particles) and 1e-6 (mesh) level.
- The "oscillatory" and "divergent" labels (the plate-mesh C_D) occur only where the changes are at or below 0.3 %. State that the formal order is used there (`tabA1_convergence` writes "formal").

**The solution figures.** `sweep_nspan_{tip,cl,sectional_cl}` show the N_span solutions over the averaging window (the parameter that dominates the uncertainty); `sweep_dt_tip` and `sweep_pps_tip` show only the start-up transients; `sweep_baseline_{tip,cl}` show the full Table 3 histories with the averaging window and the fitted static deflection. The plate-mesh solutions overlap at print size and have no history figure. Show the solutions first, then the errors (`sweep_error_*`).

What the solutions show (worth one sentence each in the text):
- **dt:** only Δt = 4 ms stands apart in the means (C_L about 1.2 % high, larger drag peaks near the tips). The start-up oscillation amplitude is not converged in Δt (peak-to-peak in the window 0.93, 0.70, 0.40, 0.24 ×1e-3 c for 4 → 0.5 ms; it follows the depth of the C_L dip after the impulsive start, 0.51 → 0.09), but its decay is (log decrement 0.073–0.077). At 4 ms the 16 Hz plate mode gets only 16 steps per period. The other three levels lie on top of each other.
- **N_span:** N_span = 20 is visibly off (C_L 0.623 vs 0.610, larger tip deflection, C_l too high near the tips). 40, 80 and 160 differ by under 1 %, and the converging differences are visible only in the zoom.
- **Particles per step:** the means agree within 0.3 %. However, p = 4 has a larger start-up transient (tip deflection up to 1.7e-3 c vs 1.35e-3 c) that has not fully decayed in the window, and its C_L wiggles at t* < 15. Note this if you quote p = 4.
- **Plate mesh:** all four levels coincide.
- **Start-up oscillation:** the oscillation in every tip history is the first plate mode (15.9 Hz) excited by the impulsive start. It decays slowly, so the means are taken over t* 40 to 66.7, where its amplitude is ±20 %. The mean over whole periods is still well defined; Table A1 uses it.
- **y/b axis:** the spanwise loads are symmetric about y/b = 0.5. The fluid model treats the wing as an isolated wing with two free tips, while the plate is clamped at y = 0. If the paper describes the case as a half-wing clamped at a symmetry plane, this is a modelling statement to check. The preprint figures had the same shape.

**Not run:** `conv_dt_fixed_sigma` (optional) and `physical_stiffness` (Table A2, see 3).

### 2.6 Aeroelastic instability: flutter table and Fig. 8 `fig8_divergence` (MAIN)

Setup: the Table 3 plate softened to E = 2e7 Pa, at AoA 2°. The coupled runs use 24 stations, a 12×48 plate, dt 2 ms and 3 s.

**Linear p-k analysis** (Theodorsen strip theory on the plate modes):
- **divergence at 19.8 m/s**;
- flutter only at 58.2 m/s (5.9 Hz), so divergence comes first;
- in-vacuo modes 0.41, 2.57 Hz (bending) and 5.06 Hz (torsion).

**Coupled U-sweep:**

| U (m/s) | static tip twist | static tip w | torsion f | torsion ζ | regime |
|---|---|---|---|---|---|
| 8 | 0.42° | 58 mm | 4.79 Hz | 0.052 | stable |
| 12 | 1.15° | 173 mm | 4.35 Hz | 0.103 | stable |
| 16 | 2.58° | 448 mm | 2.36 Hz | 0.243 | stable |
| 20 | twist grows to 13.7° | – | – | – | divergent |
| 24 | twist grows to 42° | – | – | – | divergent |
| 28, 32, 40 | – | – | – | – | solver stops after divergence (keep; they show the post-critical behaviour) |

**For the text:**
- The coupled solver brackets divergence between 16 and 20 m/s, which agrees with p-k (19.8 m/s).
- The torsion frequency falls towards zero as U rises (4.8 → 2.4 Hz), the signature of divergence.
- **The 16 m/s case is not settled at 3 s.** In Fig. (a) its twist still creeps up from 1 s to 3 s and ends at 3.33°, while the damped-sinusoid fit gives a "static" 2.58°. The fit therefore underestimates θ_s at 16 m/s.
  - This is why the Southwell estimate in the caption (24.8 m/s) is too high. With the final value 3.33° instead, the same 3-point Southwell fit gives **21.2 m/s**, close to p-k (19.8) and inside the observed bracket.
  - Options: run U = 16 longer (e.g. 6 s) and refit, or use the final value, or drop Southwell from the caption.
- **Figure fixes (panels b, c):**
  - (b) The cross at 24 m/s plots the *final* twist (0.8°). That run peaked at 42° and fell back, so the cross wrongly suggests a small twist. Plot the maximum |θ| for the divergent cases, or leave them out.
  - (c) The rVPM points at 20 m/s (ζ 0.44) and 24 m/s (ζ −1.0) are fit artefacts: a damped sinusoid cannot fit a divergent, non-oscillating response. Plot only 8–16 m/s.
  - (c) The p-k bending curve sitting at ζ = 1 above 16 m/s means that root has become non-oscillatory (frequency 0), which is the p-k picture of divergence. Say this in the caption, or the plateau looks like an error.
- p-k torsion damping (0.1 at 16 m/s) is lower than the rVPM value (0.24). Strip theory and rVPM differ in the aerodynamic damping; the onset speeds agree.
- **Caveat to address:** at 16 m/s the static tip deflection is 448 mm, 56 % of the span. That is beyond the moderate-rotation range in which the small-rotation plate was checked; 2.3 found a 4 % difference at 0.75 rad. Either say that the post-critical amplitudes are indicative only, or rerun U = 16 and 20 with `rotation_model: finite` (2 cases, a few hours).
- This homogeneous plate diverges; it does not flutter. A true flutter or limit-cycle case would need a chordwise mass offset. The paper should claim an aeroelastic instability (divergence), not flutter.

### 2.7 Heathcote validation: Table 5, 5b, 5c, Figs. 6 and 7 (MAIN)

Experiment: Heathcote, Wang & Gursul (2008). Two plates, heaved at the root in water at 0.3 m/s (Re 30 000), with k_G from 0.3 to 1.9.

**Model choices the text must state:**
- **Plate stiffness is calibrated.** Heathcote gives no modulus, so each plate's E was fitted to the measured response (one parameter per plate):
  - flexible plate: E = 200 GPa, h 1.00 mm (the fit gives 195 GPa, i.e. the steel sheet);
  - inflexible plate: E = 1.85e10 Pa, h 3.53 mm (the rods alone would be 11× too stiff).
  
  The fit used a one-mode model, not the coupled solver. Even so, the agreement in R is not fully independent of the data, and the text must say this.
- **Discretisation:** 40 stations, 10×120 plate, dt 5 ms, a 1T ramp, 8 cycles at k_G 1.82 (fit over 2).
- **Two stability settings that differ from the baseline:**
  1. **`vpm_relaxation: pedrizzetti`.** With the corrected scheme, a particle next to the bound vortex grew without bound.
  2. **Generalized-α ρ∞ = 0, instead of 0.9.** It damps an under-resolved 18.4 Hz plate mode that the staggered coupling otherwise slowly amplifies (net damping about −1 %). Runs longer than about 5 s blew up without it.
     - Cost: 0.008 % numerical damping at the forcing frequency.
     - Effect at k_G 1.82: R +0.15 % and lag +0.09° compared with ρ∞ 0.9.
     - Raising η_k was tried and rejected: R −30 %.
  
  One paragraph plus these numbers is enough (TEXT). The full test log is in `heathcote_validation/README.md` and does not go in the paper.

**Results (Table 5b; Figs. 4, 4b).** R = a_tip/a_root; lag = phase of the tip behind the root.

| k_G | flexible R sim / exp (error) | flexible lag sim / exp | inflexible R error | inflexible lag error |
|---|---|---|---|---|
| 0.3 | 1.011 / 1.015 (−0.4 %) | 2.6° / 2.2° | +0.2 % | +0.1° |
| 0.5 | 1.034 / 1.031 (+0.2 %) | 3.9° / 3.9° | +0.1 % | +0.3° |
| 0.7 | 1.075 / 1.062 (+1.2 %) | 5.2° / 5.5° | +0.3 % | +0.1° |
| 0.9 | 1.136 / 1.103 (+2.9 %) | 6.6° / 7.3° | +0.6 % | +0.0° |
| 1.1 | 1.222 / 1.164 (+5.0 %) | 7.9° / 9.0° | +1.0 % | −0.1° |
| 1.3 | 1.338 / 1.251 (+6.9 %) | 9.6° / 11.5° | +1.5 % | −0.5° |
| 1.5 | 1.494 / 1.374 (+8.8 %) | 11.6° / 15.4° | +2.0 % | −0.8° |
| 1.7 | 1.702 / 1.513 (+12.5 %) | 14.1° / 20.5° | +2.6 % | −1.4° |
| 1.82 | 1.864 / 1.643 (+13.4 %) | 16.0° / 26.1° | +3.1 % | −1.8° |
| 1.9 | 1.984 / – | 17.5° / – | – | – |

**Fig. 6 (tip history at k_G 1.82).** The inflexible plate's history lies on the experiment. The flexible plate has the right shape and phase sign, but the amplitude is too large and the lag too small.

**Table 5c (resolution check, flexible plate, k_G 1.82).** N_span and the plate mesh were refined together (r = 2):
- R = 1.865 against an extrapolated 1.865, GCI 0.003 % (p 5.3);
- lag 15.85° against 15.84°, GCI 0.06 %.

The flexible-plate discrepancy is therefore not a resolution error.

**Suggested wording:**
- The coupled solver reproduces the stiff plate over the whole range, and the flexible plate up to k_G ≈ 0.9 (R within 3 %, lag within 0.8°).
- Above k_G 1 it increasingly over-predicts the tip amplitude and under-predicts the lag (+13 %, −10° at k_G 1.82), with negligible numerical uncertainty.
- **Both errors point the same way: the simulated plate is too lightly damped.** For a base-excited plate below resonance, more damping lowers the amplitude ratio and raises the lag. Fitting the one-mode model used for the calibration (tip/root = 1 + 1.566 r²/(1 − r² + 2iζr)) to each (R, lag) pair gives:

  | case | wet frequency | effective damping ratio ζ |
  |---|---|---|
  | flexible, k_G 1.82, experiment | 2.45 Hz | 0.54 |
  | flexible, k_G 1.82, simulation | 2.69 Hz | 0.29 |
  | flexible, k_G 1.5, experiment / simulation | 2.53 / 2.63 Hz | 0.68 / 0.42 |
  | inflexible, k_G 1.82, experiment / simulation | 5.17 / 5.31 Hz | 1.0 / 0.53 |

  The frequencies agree within 4–10 %, but the simulation has roughly **half the damping** of the experiment, for both plates. The inflexible plate hides it because its response is far from resonance, so damping barely changes R. (The one-mode ζ is ill-conditioned at low k_G, where R ≈ 1, so use only the high-k_G values.) This is an interpretation, but it is consistent across both plates and suits the Discussion.
- Candidate sources of the missing damping, not tested, so present them as hypotheses:
  - unmodelled structural damping of the PDMS/steel composite (the Rayleigh coefficients are not measured);
  - the homogeneous-plate model of a layered wing;
  - separated flow at the large tip velocities, which the lifting-line model does not represent;
  - the one-mode calibration.

**Not done:** thrust coefficient vs experiment. Heathcote also measured thrust. The README lists "amplitude, phase and thrust" as the validation targets, but there is no thrust table. Either add a thrust comparison (the forces are in the results) or remove the claim.

**Cosmetics, optional:**
- Table 5b prints "± 0.000" because the GCI is below 0.001.
- ~~The Fig. 3 legend has an entry for a GCI band that is too thin to see.~~ Done: Fig. 6 has no GCI band.
- The CSV flag "Fig. 3 window shorter than 2 periods" on the sweep cases is misleading. It does not appear in the .tex.

### 2.8 Computational cost: Table 6, Table 6b, cost figure (MISSING)

`time_complexity/` has not been run. In the preprint, Sec. 5.1 is empty and Table 6 lists only the inputs. The study measures:
- wall time per step, split into fluid, plate, transfer and communication;
- fitted cost exponents.

**Needed** if the paper keeps any cost or "lower cost" claim. It takes about 10–15 h on an otherwise idle machine (`cd time_complexity && ./run.sh paper --cpu-list 2-5`). Otherwise remove Sec. 5.1 and the cost claims.

---

## 3. Items not in the paper

| item | what it is | decision |
|---|---|---|
| Table A2, `physical_stiffness` (E = 1, 3, 10, 30 GPa) | effect of plate stiffness on the Table 3 wing | **MISSING or DROP**: the abstract mentions a structural-property study; run it (4 cases of about 3–4 h each, the same length as the Appendix A cases) or remove the claim |
| Table 10 (reconstruction grid refinement) | needs a new MMS hook that saves particle states | **DROP** the table, and say that the errors are evaluated on a fixed probe grid (see 2.2, note 4) |
| Figs. 6–9, Table 8b (preprint Appendix A.1) | old one-at-a-time sweeps | **DROP**, replaced by Table A1 / Fig. A1 |
| MMS self-tests, the legacy DOF-map rows, the MC-CRM$_\ell$-p1 operator | diagnostics | **DROP** (one sentence on the self-tests at most) |
| Heathcote stability tests (corrected Pedrizzetti, inner Γ iteration, strength cap, η_k 3.5e-4, ρ∞ 0) | how the stability fixes were found | **TEXT** only (2.7) |
| Heathcote `legacy_properties` (preprint Table 5 plates, E 3.4e9 / 2.6e10) | their wet first mode lies below the forcing frequency, so they cannot match the experiment | **TEXT**: one sentence explaining why the preprint's plate properties were replaced |
| Flutter U-sweep with the old MC-CRM transfer | superseded by the MC-CRM$_\ell$ rerun | **DROP** (results deleted) |
| Work-conservation smoke run, older Heathcote runs | pipeline checks and superseded runs | **DROP** (deleted) |

---

## 4. To do before submission, in priority order

1. **Computational cost:** run `time_complexity`, or remove Sec. 5.1 and the cost claims.
2. **Stiffness study:** run `physical_stiffness` (Table A2), or remove the claim from the abstract.
3. ~~**Table 7 coupled rows:** switch to the MC-CRM$_\ell$ coupled MMS.~~ Done in the figure revision. The two-way and prescribed rows now use line_mccrm; the negative-control and finite-rotation rows are labelled "CRM loads" (only CRM runs exist).
4. ~~**Caption git hashes.**~~ Done: `paper_results.py` strips them when copying (`strip_git`).
5. **Divergence (Fig. 8 and flutter table):** the figure is fixed: no Southwell, arrows for 20/24 m/s, no damping panel. Still open: U = 16 has not settled (fit 2.58° vs final 3.33°). Run it longer, or quote its final twist; the Southwell value in the table caption is then 21.2 m/s, not 24.8. The fitted columns of `flutter_sweep.csv` are filled for the divergent cases; decide before changing `flutter_analysis.py`. The p-k torsion and mode-1 branches merge from 18 m/s (mode tracking).
6. **Flutter, large deflection:** state that the 16–20 m/s amplitudes are beyond the small-rotation range, or rerun those 2 cases with the finite-rotation plate.
7. **Text updates from this report:**
   - Eq. (30) (2.1);
   - the CRM and RBF e_M values in the text after the operator-conservation table (2.4);
   - Table 9 / Eq. (73) wording (2.2, note 4);
   - Heathcote calibration and stability paragraph (2.7);
   - thrust claim (2.7);
   - "divergence", not "flutter" (2.6).
8. **Cosmetics, optional:** the Table 5b "± 0.000" and the CSV flag.

Older status files are out of date. These describe the state before the runs and should not be trusted:
- `studies/paper/RESULTS_STATUS.md` (2026-12-05);
- `studies/RESULTS_INDEX.md` (2026-12-06);
- the "Status" lines in `studies/STUDIES_OVERVIEW.md`.

This report replaces them for the paper.
