# Technical TODOs before updating paper claims

This file is an implementation and verification checklist.  A completed item
means the code, automated checks, and the stated reruns are complete; it does
not mean that a result from an earlier working tree can be reused.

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

### 1.1 Diagnose the present plateau before replacing the operator

- [ ] Preserve the present `mc_crm` and `mc_crm_mixed` MMS rows as regression
  baselines; do not overwrite their raw results.
- [ ] Run the force MMS at at least two chord/span refinement alignments so a
  force point lying on a structural line is distinguished from a force point
  inside a cut cell.
- [ ] Record, per level and panel: active support size, clamped-weight fraction,
  mixed moment, force-point position in the containing cell, and the separate
  response errors in \(u\), \(w\), and \(\theta\).
- [ ] Confirm whether the plateau originates in (a) per-panel constrained P1
  weights, (b) vertex-only insertion into the P2 plate, or (c) the definition
  of the manufactured line-load reference.  Document the answer in the MMS
  report before changing the production default.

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

- [ ] Add a new explicitly named transfer mode, for example
  `force_transfer_mode: line_mccrm`; keep existing `crm` bitwise unchanged.
- [ ] Reconstruct the load as a piecewise-constant density on each fluid span
  segment from its panel resultant, unless a higher-order fluid load is
  available and documented.
- [ ] Integrate that density along the true quarter-chord line using adequate
  quadrature for the tapered/swept geometry.
- [ ] Assemble the load against the **P2 trace DOFs**, including mid-edge DOFs.
  The current vertex-only load path must not be silently reused.
- [ ] Verify analytically and numerically that the assembled line load preserves
  resultant force and first moment about the physical force points to round-off.
- [ ] If non-negative weights are retained as a requirement, state feasibility
  limits and fail loudly.  Do not sacrifice polynomial reproduction merely to
  preserve non-negativity without reporting it.
- [ ] Keep the MC-CRM+\(\mu\) mixed-moment diagnostic for comparison; it is a
  useful work-quality diagnostic even if the new line operator supersedes it.

### 1.3 Required verification gate after every transfer change

- [ ] Run `cd studies/mms && ./run.sh transfer`.
- [ ] Run `cd studies/work_conservation && ./run.sh operator`.
- [ ] Run the coupled work-conservation smoke set, then the Table-3
  `operators` set after smoke passes.
- [ ] Compare against CRM, MC-CRM+\(\mu\), Wendland-C2 RBF, and legacy Shepard.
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
- [ ] Regenerate the work-conservation LaTeX tables only after the gate passes.
  Until then, use `table4_transfer_core.tex` as a conservation comparison and
  state that Wendland-C2 has the stronger demonstrated force consistency.

## 2. Finite rotations for the Reissner--Mindlin plate

The current plate formulation must be audited as a small-rotation/slope
formulation before making any finite-rotation claim.  This is a separate
feature from the transfer work and must not be mixed into its verification.

### 2.1 Formulation decision and design document

- [ ] Write a short design note identifying the present kinematic variables,
  rotation convention, shear strain, curvature strain, and current tangent in
  `solid/utils/reisner_mindlin_model.py` and the nonlinear solve in
  `solid/structural_solver.py`.
- [ ] Choose and document one finite-rotation formulation before coding:
  director-based Reissner--Mindlin kinematics with a rotation vector and
  exponential map, or an equivalent objectively updated orthonormal director
  triad.  Define the sign convention and reference-to-current map.
- [ ] Specify how rotations are interpolated and updated at finite elements;
  do not linearly average rotation matrices or directors without re-normalising.
- [ ] Derive the residual and a consistent Newton tangent.  If an approximate
  tangent is intentionally used first, state it and use line search/load
  continuation until the consistent tangent is implemented.

### 2.2 Implementation

- [ ] Add finite-rotation utilities (exponential map, logarithm map, skew
  operator, safe small-angle series) with unit tests near zero and near large
  angles.
- [ ] Replace the small-angle director update in the Reissner--Mindlin model
  with the chosen objective update.  Preserve the current small-deflection path
  behind an explicit configuration switch until verification is complete.
- [ ] Update all strain, curvature, internal-force, mass/inertia, boundary
  condition, output, restart, and coupling-geometry paths that assume three
  infinitesimal rotation components.
- [ ] Ensure the fluid geometry is derived from the updated plate configuration
  and not from a duplicated small-rotation reconstruction.
- [ ] Add configuration metadata recording the finite-rotation formulation and
  switch used by every run.

### 2.3 Verification gate

- [ ] Rigid-body rotation patch tests: zero strain/internal force and invariant
  energy for large rotations about all axes.
- [ ] Objectivity test: superpose a rigid finite rotation on a deformed plate;
  strain energy and body-frame response must be unchanged.
- [ ] Constant-curvature/cylindrical-bending benchmark with an analytic or
  independently verified reference.
- [ ] Large-rotation cantilever benchmark from the literature, comparing tip
  displacement, tip orientation, and load--deflection curve.
- [ ] Temporal and spatial MMS or equivalent convergence tests for the new
  nonlinear residual/tangent.
- [ ] Newton verification: residual reduction, tangent directional-derivative
  check, and mesh/time refinement under finite rotations.
- [ ] Rerun transfer/work tests with a deformation large enough to exercise
  finite rotations; confirm force-point geometry and interface work metrics use
  the updated configuration.
- [ ] Do not replace the production small-rotation default or revise paper
  claims until all benchmarks and coupled smoke cases pass.

## 3. Paper reporting rule

- [ ] Use the actual work defect
  \(D=F^T(G-T_F^T)\delta q\), not the former transpose identity.
- [ ] Report force residual, full moment residual, pitching-moment residual,
  rigid/bending/twist work defects, and force-point geometry RMS separately.
- [ ] Put force-transfer MMS error and observed order in a separate consistency
  table; conservation alone is not consistency.
- [ ] Use the analytical statement in
  `studies/work_conservation/tables/work_conservation_claim.tex`: exact for
  rigid modes, conditional \(O(h^2)\) for smooth bending/twist, and not a
  universal work-conservation claim.
