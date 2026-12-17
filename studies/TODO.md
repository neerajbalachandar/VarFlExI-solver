# Technical TODOs before updating paper claims

This file is an implementation and verification checklist.  A completed item
means the code, automated checks, and the stated reruns are complete; it does
not mean that a result from an earlier working tree can be reused.
THE CURRENT TODO is focused on improving MC-CRM (our proposal) over other force transfer methods. also present a proper comparison numerically with metrics in work conservation. also show analytically that without adjoint we still hold good transfer. I want proper metrics and analytical numbers so the work conservation section is locked once the improvement in MC-CRM is done. also what about geometry transfer? 
## 1. Make the CRM-family transfer consistent

### Decision for the current work-conservation path

Use **MC-CRM+\(\mu\)** as the CRM-family work-conservation candidate on
non-matching meshes:

```yaml
force_transfer_mode: crm
crm_moment_conservative: true
crm_mixed_moment_constraint: true
displacement_transfer_mode: crm
```

The extra mixed-moment constraint is

\[
  \sum_i w_{ia}(x_i-x_a)(y_i-y_a)=0,
\]

for every aerodynamic force point \(a\).  It restores the expected
second-order twist-work behaviour on non-matching meshes.  It does **not** by
itself establish force-transfer consistency: the present MC-CRM force MMS
still stalls at about \(10^{-3}\).  Do not update the paper's MC-CRM row as
``better than Wendland RBF'' until the gates below pass.

**Update (Dec 2026).** The plateau is explained and fixed (Sec. 1.1, 1.2): the
consistent line operator MC-CRM\(_\ell\) supersedes MC-CRM+\(\mu\) as the candidate.

```yaml
force_transfer_mode: line_mccrm      # MC-CRM_l: line load on the quarter-chord, P2 trace
displacement_transfer_mode: crm      # 1-D CRM LE/TE edge transfer
```

MC-CRM\(_\ell\) has \(\mu=0\) by construction and converges at order 2.00 in the
force MMS on aligned and cut meshes.

**Decision (2026-12-14).** The work-conservation study keeps only three pairs:
CRM/CRM, RBF/RBF and MC-CRM\(_\ell\)/CRM (production).  MC-CRM, MC-CRM+\(\mu\),
line P1, RBF-P2 and the P2-trace geometry are dropped from that study.  The items
below that mention them are history.  MC-CRM\(_\ell\) is **not** claimed to be
uniformly more accurate than Wendland-C2 RBF.  Evidence:
`studies/work_conservation/README.md` and `WORK_CONSERVATION_TODO.md`.

### 1.1 Diagnose the present plateau before replacing the operator

- [x] Preserve the present `mc_crm` and `mc_crm_mixed` MMS rows as regression
  baselines; do not overwrite their raw results.
  *Status (done):* `studies/mms/results/transfer_regression_baseline_c0637089/` (not overwritten); new runs match it to <= 7e-11 relative; `mc_crm_mixed` added as an MMS mode.
- [x] Run the force MMS at at least two chord/span refinement alignments so a
  force point lying on a structural line is distinguished from a force point
  inside a cut cell.
  *Status (done):* `verification/mms_2/study_transfer_diagnostics.py`: aligned (nx = n/2, ny = 2n) and cut (nx = n/2+1, ny = 2.37n) meshes, n_span 8-64.
- [x] Record, per level and panel: active support size, clamped-weight fraction,
  mixed moment, force-point position in the containing cell, and the separate
  response errors in \(u\), \(w\), and \(\theta\).
  *Status (done):* `studies/mms/results/transfer_diagnostics/diag_stencils.csv` (support, negative/clamped weights, mu/(ch), chordwise second moment, x_a cell fractions) and `diag_force.csv` (e_u, e_w, e_theta).
- [x] Confirm whether the plateau originates in (a) per-panel constrained P1
  weights, (b) vertex-only insertion into the P2 plate, or (c) the definition
  of the manufactured line-load reference.  Document the answer in the MMS
  report before changing the production default.
  *Status (done):* (a) confirmed, (b) and (c) ruled out; see `studies/mms/results/transfer_diagnostics/DIAGNOSIS.md`. The MC-CRM stencils keep a chordwise second moment of about 0.036 c^2: a chord-distributed load with the right resultant and first moment, not the line force.

### 1.2 Implement a consistent physical line-load transfer

The target is not a better least-squares correction of the old panel weights.
The physical Kutta--Joukowski force acts on the bound-vortex line at
\(\eta=1/4\).  Build the structural right-hand side from that line directly:

\[
  b_i = \sum_a \int_{\Gamma_a} N_i(x,y)\,p_a(y)\,\mathrm{d}s,
\]

where \(\Gamma_a\) is the force-line segment for fluid panel \(a\), \(p_a\)
is its reconstructed force density, and \(N_i\) are the structural interface
shape functions.

- [x] Add a new explicitly named transfer mode, for example
  `force_transfer_mode: line_mccrm`; keep existing `crm` bitwise unchanged.
  *Status (done):* `force_transfer_mode: line_mccrm` (`coupling/utils/line_transfer.py`); the `crm` path is unchanged (regression test + MMS baseline).
- [x] Reconstruct the load as a piecewise-constant density on each fluid span
  segment from its panel resultant, unless a higher-order fluid load is
  available and documented.
  *Status (done):* constant density per span segment; affine only if x_a is off the segment midpoint (centroid at x_a, fails loudly if the density would change sign).
- [x] Integrate that density along the true quarter-chord line using adequate
  quadrature for the tapered/swept geometry.
  *Status (done):* exact segment/cell common refinement (each sub-interval integrated in one cell, coverage checked), 3-point Gauss (exact for P2 x affine), endpoints from x_LE(y) + eta c(y).
- [x] Assemble the load against the **P2 trace DOFs**, including mid-edge DOFs.
  The current vertex-only load path must not be silently reused.
  *Status (done):* coordinate-matched P2 trace (vertices + edge midpoints) for u_x, u_y, w; matches an independent dolfin facet assembly to 2e-15 (`coupling/tests/test_line_transfer.py`).
- [x] Verify analytically and numerically that the assembled line load preserves
  resultant force and first moment about the physical force points to round-off.
  *Status (done):* analytically: P2 partition of unity and quadratic reproduction (`studies/work_conservation/tex/appendix_interface_work.tex`); numerically: e_F, e_M <= 5e-15.
- [x] If non-negative weights are retained as a requirement, state feasibility
  limits and fail loudly.  Do not sacrifice polynomial reproduction merely to
  preserve non-negativity without reporting it.
  *Status (done):* non-negativity is not imposed for MC-CRM_l; 18-40 % of P2 weights are negative and this is reported (operator stats, section text).
- [x] Keep the MC-CRM+\(\mu\) mixed-moment diagnostic for comparison; it is a
  useful work-quality diagnostic even if the new line operator supersedes it.
  *Status (done):* kept as an operator, MMS mode and table row; mu/(ch) reported in Table 2.

### 1.3 Required verification gate after every transfer change

- [x] Run `cd studies/mms && ./run.sh transfer`.
  *Status (done):* done; line_mccrm and line_mccrm_p1 converge at order 2.00 (w, theta, u); trace geometry at 3.00.
- [x] Run `cd studies/work_conservation && ./run.sh operator`.
  *Status (done):* done (all families, levels 10-160 + Table 3 mesh, Julia replica 9.6e-17).
- [ ] Run the coupled work-conservation smoke set, then the Table-3
  `operators` set after smoke passes.
  *Status (provisional):* the Table 3 `operators` set has 3 cases (CRM/CRM, RBF/RBF,
  MC-CRM_l/CRM; n_span 80, 50x150 plate, dt 1e-3 s, 0.5 s / 500 steps). They ran on
  2026-12-08/09 at revision 708ee1cd, and the table is reproduced from those archived
  histories.  For publication, rerun at the current revision:
  `cd studies/work_conservation && ./run.sh paper` (~2 h per case; COMMANDS.md).
- [x] Compare against CRM and Wendland-C2 RBF.  Exclude the
  retired Shepard-type filter from new runs, figures, tables, and paper claims.
  *Status (done):* done; the Shepard filter is removed from runs, figures and tables.
- [ ] Require all of the following before claiming the new CRM-family method is
  better than Wendland-C2 RBF:
  - force and moment residuals at round-off;
  - second-order-or-better force-transfer MMS response at the finest two
    refinement pairs, without a plateau;
  - second-order twist-work convergence on matched **and** non-matching meshes;
  - geometry error at force points no worse than the selected geometry map;
  - coupled cumulative work defect no worse than Wendland-C2 for the same case;
  - no unacceptable conditioning, negative-weight, setup-time, or P2-DOF
    insertion regression.
  *Status (closed: claim not made):* MC-CRM_l passes the conservation, MMS-order and
  twist-order items.  The coupled cumulative defect is comparable, not lower (7.4e-5
  against 7.5e-5 for RBF, 5.9e-5 for CRM), and RBF has the smaller MMS error constant.
  The paper therefore does not claim that MC-CRM_l is better than Wendland-C2 RBF.
- [x] Regenerate the work-conservation LaTeX tables only after the gate passes.
  Until then, use `table4_transfer_core.tex` as a conservation comparison and
  state that Wendland-C2 has the stronger demonstrated force consistency.
  *Status (done):* `tables/wc_operator_conservation`, `wc_work_defect_refinement`,
  `wc_force_transfer_consistency`, `wc_coupled_energy_balance` (provenance in `summary.json`).

### 1.4 Rewrite the manuscript work-conservation section from definitions and measurements

`studies/work_conservation/tables/work_conservation_todo.tex` is currently not
publication-ready.  It mixes the obsolete adjoint identity with the actual
fluid geometry, omits the definitions of the bending/twist tests, calls a
numerical table a proof, and does not distinguish conservation from
consistency.  Replace it; do not patch individual sentences.

- [x] Begin from the two actual operators in the code: load transfer
  \(f=T_FF\), and fluid geometry \(\delta x=G\delta q\).  Define the measured
  defect \(D=F^T(G-T_F^T)\delta q\).  State explicitly that the former
  expression \((T_F^T\delta q)^TF=\delta q^TT_FF\) is an identity and is not
  reported as work conservation.
  *Status (done):* `studies/work_conservation/tex/work_conservation_section.tex`.
- [x] Define every reported metric beside its normalisation: \(e_F\), full
  \(e_M\), pitching \(e_{M_y}\), static \(e_W\), geometry RMS at force points,
  and coupled per-step/cumulative defects.  State that static
  \(e_W=|D|/\sum_a\|F_a\|U_a\), while the coupled per-step diagnostic uses
  \(|W_f-W_s|/\max(|W_f|,|W_s|)\); they are not interchangeable.
  *Status (done):* same file, paragraph Metrics.
- [x] Define the actual prescribed fields used by the operator study:
  \(w_{\rm bend}(y)=0.05[(y/b)^2-(y/b)^3/3]\) and
  \(w_{\rm twist}(x,y)=-(x-c/2)0.05\sin(\pi y/(2b))\), together with the
  elliptic force used in those rows.  Say that they are static operator tests,
  not finite-rotation structural solutions.
  *Status (done):* same file and the Table 1 caption.
- [x] Replace the current single comparison table with three tables:
  1. **Conservation and actual work on the Table-3 mesh:** load/geometry,
     \(e_F\), \(e_M\), \(e_{M_y}\), \(e_W^{\rm rigid}\),
     \(e_W^{\rm bend}\), \(e_W^{\rm twist}\), and force-point geometry RMS.
  2. **Refinement evidence:** matched and non-matching values and observed
     orders for bending and twist, plus the mixed moment
     \(\mu/(ch)\).  This is where MC-CRM versus MC-CRM+\(\mu\) is decided.
  3. **Coupled evidence:** number of intervals, median/max interval defect,
     final cumulative defect, mean force/moment residuals, and CP geometry
     error.  Generate it only from completed coupled runs.
  *Status (done):* `wc_operator_conservation`, `wc_work_defect_refinement` and `wc_coupled_energy_balance`, generated by `analysis/work_conservation_analysis.py` (the coupled table comes from the `operators` set).
- [x] Put force-transfer MMS response error and observed order in a fourth,
  separate **consistency** table.  A method may conserve resultant force and
  moment but still be inconsistent; do not call MC-CRM better than RBF while
  its MMS plateau remains.
  *Status (done):* `wc_force_transfer_consistency.tex` (aligned and cut meshes).
- [x] Do not bold the numerically smallest value without stating its meaning.
  In particular, a small bend defect does not establish twist behaviour, and
  a small identity residual establishes nothing about the actual geometry.
  *Status (done):* no bolding; the cancellation in single-pair numbers is discussed in the text.
- [x] Replace the present short ``proof'' with a complete appendix derivation,
  or cite it only as a proposition until that derivation is independently
  reviewed.  The derivation must: (i) state every assumption; (ii) derive the
  rigid-motion result from force and moment conservation line by line;
  (iii) derive the smooth-field statement using a Taylor expansion and bound
  its remainder; (iv) identify the mixed moment \(\mu\) term; and (v) state
  the excluded chordwise-camber case.  Numerical tables verify assumptions and
  predictions; they never prove the theorem.
  *Status (done):* `tex/appendix_interface_work.tex`: H1-H5, Lemma, Proposition 1 with converse, Proposition 2 with an exact Taylor remainder bound, the mu term, and the camber exclusion; independent review still recommended.
- [x] Remove the retired Shepard-type filter from future comparisons, captions,
  figures, and manuscript discussion.  It is not a candidate production method.
  *Status (done):* done.
- [x] Regenerate all numbers and write the exact git revision/configuration in
  each caption.  Do not retain current illustrative numbers after changing an
  operator.
  *Status (done):* done (captions); rerun after any operator change.

### 1.5 CG2/P2 support for CRM load transfer

CG2 support is feasible and is required for a genuinely P2-consistent load
path, but replacing `CG1` by `CG2` in one line is not sufficient.  The plate
unknowns are already CG2 (`solid/utils/reisner_mindlin_model.py`), whereas the
current CRM load operator deliberately uses a separate CG1 force space and
inserts loads only at vertex-associated interface DOFs.

- [x] Decide between (a) a quadratic-area CRM projection
  \(C_{ia}=|P_a|^{-1}\int_{P_a}N_i^{\rm CG2}\,dA\), and (b) the preferred
  physical quarter-chord line integral in Sec. 1.2.  Option (a) improves the
  pressure representation but does not by itself represent a line load at
  quarter chord.
  *Status (done):* (b) chosen: the physical quarter-chord line integral.
- [x] Build a CG2 interface DOF coordinate map, including edge-midpoint DOFs,
  and match it to each mixed-space component DOF by coordinate.  Never reuse
  the CG1 node IDs to index CG2 vectors.
  *Status (done):* `line_transfer.p2_trace`.
- [x] Generalise common-refinement integration to evaluate CG2 basis functions
  over each overlap polygon (or implement the line quadrature directly), with
  quadrature sufficient for the degree used.
  *Status (done):* line quadrature implemented directly.
- [ ] Generalise force insertion, displacement extraction, force/moment audits,
  RBF source points, and all MMS references to the same declared trace space.
  *Status (done, 2026-12-05):* force insertion, audits and geometry (`displacement_transfer_mode: trace`) use the
  declared trace. RBF source points: new coupling key `rbf_source_space: cg1 | p2_trace` (default `cg1`, bitwise
  unchanged); with `p2_trace` the Wendland-C2 RBF interpolates from and assembles onto the P2 trace DOFs incl.
  mid-edge DOFs (MMS: force order 2.00, displacement order 3.00; operator verification and the force/displacement
  MMS carry the new `rbf_p2` mode; tests `test_rbf_cg1_path_unchanged`, `test_rbf_p2_trace`). The plain CRM/MC-CRM
  path stays on CG1 by design (the `crm` production path must stay bitwise unchanged).
- [x] Add CG1-versus-CG2 regression tests: partition of unity, affine
  reproduction, resultant/moment conservation, correct midpoint-DOF loading,
  and the force-transfer MMS convergence gate.
  *Status (done):* `coupling/tests/test_line_transfer.py` (6 tests incl. the RBF P2-trace pair, all pass) + MMS gate.

## 2. Finite rotations for the Reissner--Mindlin plate

The current plate formulation must be audited as a small-rotation/slope
formulation before making any finite-rotation claim.  This is a separate
feature from the transfer work and must not be mixed into its verification.

**Status (2026-12-05).** All 2.1–2.3 items are implemented and verified. Design and
results: `studies/finite_rotations/DESIGN.md` (§6); gate table
`studies/finite_rotations/tables/finite_rotation_gate.md` (11/11 pass).
* 2.1: `DESIGN.md` §1–§3. Simo–Fox director plate, exponential map of an in-plane
  rotation vector, total-Lagrangian P2 rotation field, exact UFL tangent.
* 2.2: `solid/utils/finite_rotation.py` (7 unit tests in `solid/tests/test_finite_rotation.py`);
  `rotation_model: small | finite` and `rotary_inertia` in `solid_params.yaml`, recorded in
  `coupling_run_metadata.json`. Fluid geometry comes from the mid-surface displacement
  (CRM/RBF/P2 trace), and there is no director reconstruction. There is no restart path in the solver.
* 2.3:
  * Patch: strains ≤ 1.2e-13.
  * Objectivity: energy change 2.6e-9 at n = 32, order 4. Body-frame difference 4.5e-9 at ny = 64.
  * Roll-up to a full circle: error/L 1.8e-3, order ~4.
  * Sze et al. end-shear cantilever: w 6.6991 vs 6.6996.
  * Spatial MMS: L2 order ~3.1, H1 order 2.00. Temporal MMS: order 2.0. (This MMS builds its source
    from the production forms, so it shows convergence but not a correct transcription.)
  * Paper MMS with finite rotations (`studies/mms`, `rotation_model: finite`):
    * Independent transcription: the energy derivative of psi(E, kappa, gamma), the Rodrigues director
      and the exact d_tt. It agrees with the production forms to 1e-15 at the exact state.
    * Probe (coarse levels): spatial L2 ~3.8 and H1 2.0 at rotations up to 1.2 rad; temporal order 2.0
      (successive differences; Omega = 4e4 rad/s, undamped, rotary inertia 15 % of the theta source).
    * Coupled two_way_finite r = 1: completes.
    * To run: `studies/mms/run.sh finite`.
  * Taylor slopes 2.000; Newton is quadratic.
  * Transfer at finite rigid rotations: e_W ≤ 7e-15 for the conserving operators (CRM up to 0.25).
  * Coupled smoke and flexible: small and finite both complete and agree to 0.06 %.
* Open:
  * The coupled cases reach only 0.13 rad. A coupled run in the finite-rotation range (> 0.5 rad) has not been made.
  * The production default stays `small` until you decide (last item).

### 2.1 Formulation decision and design document

- [x] Write a short design note identifying the present kinematic variables,
  rotation convention, shear strain, curvature strain, and current tangent in
  `solid/utils/reisner_mindlin_model.py` and the nonlinear solve in
  `solid/structural_solver.py`.
- [x] Choose and document one finite-rotation formulation before coding:
  director-based Reissner--Mindlin kinematics with a rotation vector and
  exponential map, or an equivalent objectively updated orthonormal director
  triad.  Define the sign convention and reference-to-current map.
- [x] Specify how rotations are interpolated and updated at finite elements;
  do not linearly average rotation matrices or directors without re-normalising.
- [x] Derive the residual and a consistent Newton tangent.  If an approximate
  tangent is intentionally used first, state it and use line search/load
  continuation until the consistent tangent is implemented.

### 2.2 Implementation

- [x] Add finite-rotation utilities (exponential map, logarithm map, skew
  operator, safe small-angle series) with unit tests near zero and near large
  angles.
- [x] Replace the small-angle director update in the Reissner--Mindlin model
  with the chosen objective update.  Preserve the current small-deflection path
  behind an explicit configuration switch until verification is complete.
- [x] Update all strain, curvature, internal-force, mass/inertia, boundary
  condition, output, restart, and coupling-geometry paths that assume three
  infinitesimal rotation components.
- [x] Ensure the fluid geometry is derived from the updated plate configuration
  and not from a duplicated small-rotation reconstruction.
- [x] Add configuration metadata recording the finite-rotation formulation and
  switch used by every run.

### 2.3 Verification gate

- [x] Rigid-body rotation patch tests: zero strain/internal force and invariant
  energy for large rotations about all axes.
- [x] Objectivity test: superpose a rigid finite rotation on a deformed plate;
  strain energy and body-frame response must be unchanged.
- [x] Constant-curvature/cylindrical-bending benchmark with an analytic or
  independently verified reference.
- [x] Large-rotation cantilever benchmark from the literature, comparing tip
  displacement, tip orientation, and load--deflection curve.
- [x] Temporal and spatial MMS or equivalent convergence tests for the new
  nonlinear residual/tangent.
- [x] Newton verification: residual reduction, tangent directional-derivative
  check, and mesh/time refinement under finite rotations.
- [x] Rerun transfer/work tests with a deformation large enough to exercise
  finite rotations; confirm force-point geometry and interface work metrics use
  the updated configuration.
- [ ] Do not replace the production small-rotation default or revise paper
  claims until all benchmarks and coupled smoke cases pass.
  *Status (open, decision for the authors):* the verification gate passes 11/11 and the coupled smoke cases pass.
  New set `coupled_finite_range` (small vs finite, E = 5e6, 1.2 s, tip rotation > 0.5 rad) exercises the
  finite-rotation range in a coupled run; run with `cd studies/finite_rotations && ./run.sh paper` (gate item
  "coupled run in the finite-rotation range" stays open until it completes). The production default stays
  `rotation_model: small`.

## 3. Paper reporting rule

- [x] Use the actual work defect
  \(D=F^T(G-T_F^T)\delta q\), not the former transpose identity.
- [x] Report force residual, full moment residual, pitching-moment residual,
  rigid/bending/twist work defects, and force-point geometry RMS separately.
- [x] Put force-transfer MMS error and observed order in a separate consistency
  table; conservation alone is not consistency.
- [x] Use the analytical statement in
  `studies/work_conservation/tables/work_conservation_claim.tex`: exact for
  rigid modes, conditional \(O(h^2)\) for smooth bending/twist, and not a
  universal work-conservation claim.

*Status (done in the generated text, 2026-12-05):*
* `studies/work_conservation/tex/work_conservation_section.tex` defines D = Fᵀ(G − T_Fᵀ)δq (Eq. 1).
* `wc_operator_conservation` reports e_F, e_M, pitching residual, rigid/bending/twist defects and force-point geometry RMS separately.
* `wc_force_transfer_consistency` holds the MMS error and orders.
* The claim (exact for rigid modes, conditional O(h²), not universal) is the enumerated statement in the section. `tables/work_conservation_claim.tex` was folded into it and removed.
* These rules apply to the manuscript itself once that text is pasted in.

## 4. CMAME revision plan items (code done; runs pending)

All runs are in `studies/COMMANDS.md`, section "P. Paper revision: every run in one go". The paper figures and tables are written only by `studies/paper/run.sh`.

- [x] **P0, Heathcote fluid stability.**
  - Code: inner fixed-point iteration on Gamma with Aitken relaxation, in `fluid/src/inner_gamma.jl`.
  - Fluid keys `inner_gamma_*`, off by default; with K = 0 FLOWUnsteady's own solve runs unchanged.
  - Candidates `stab_inner5_r1.0` and `_dt0.0025` are in the `stability` set; the 6T confirmation is in `stability_confirm`.
  - `run.sh paper` applies the fix with `--override` (`HC_FIX`); `baseline/` is not edited.
  - New sets:
    - `ramp` (ramp independence);
    - `sphere_sensitivity` (wake truncation);
    - reduced Fig. 4 (kG 0.5, 0.9, 1.3 and 1.82).
  - Paper outputs:
    - Fig. 4b, phase lag (the Heathcote Fig. 5b comparison);
    - the ramp figure;
    - Table 5b, R and phase vs experiment with GCI bands;
    - Table 5c, numerical checks.
- [ ] **Open decision.** The Heathcote plate properties: Table 1 of the paper could not be accessed, so the presets are approximate (heathcote README).
- [x] **P1, aeroelastic instability.**
  - New `studies/flutter/`: a U-sweep of a softened Table 3 plate (E = 2e7) plus an independent linear p-k analysis.
  - Finding: the homogeneous plate diverges before it flutters (U_D ≈ 20 m/s, U_F ≈ 58 m/s).
  - Paper outputs: `fig_flutter` and `table_flutter`.
- [ ] **Open decision.** A true flutter/LCO case needs a chordwise mass offset or an external benchmark (flutter README).
- [x] **P2, consistent line-load MC-CRM and RBF on the P2 trace.** Implemented with its gate (section 1). The coupled Table 3 comparison (3 pairs) is provisional and should be rerun at the current revision.
- [x] **P3, cost.** `time_complexity/run.sh paper` runs the scaling sets. The paper gets Table 6b (exponents) from the scaling sets only, never from smoke.
  - [ ] **Open decision.** The mesh-based reference run, e.g. OpenFOAM + preCICE, does not exist; otherwise drop the "lower cost" claim.
- [x] **P4, coupled MMS at r = 1, 2, 4, 8.** Set in `mms_config.yaml` for all three variants.
- [x] **P5, Appendix A.**
  - The `conv_*` refinement sets with GCI replace the legacy `paper_*` sweeps, which contained the unresolved dt = 0.05 s case.
  - The `physical_stiffness` set now contains its own E = 30 GPa case, instead of reusing `paper_dt`.
  - Paper outputs: Table 8 (levels), Table A1 (GCI), Fig. A1, Table A2.
