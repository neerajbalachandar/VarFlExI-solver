# Interface work conservation without a transpose relation (Sec. 3.3-3.5, 4.1, Table 4)

VarFlExI sends the loads to the plate with one operator, $f = T_F F$ (CRM, MC-CRM or
RBF), and moves the fluid with a **different** operator $G$ (1-D CRM or RBF to the
LE/TE stations, then the fluid's station-to-node interpolation and bound-vortex
placement). It does not use $G = T_F^{\mathsf T}$ (van Schie et al. 2023), because the
transpose gives one displacement per panel at the force point, while the lifting
surface needs LE, TE and control point (a one-to-many reconstruction the transpose
does not define). The old "work conservation" metric was the adjoint identity
$(T_F^{\mathsf T}\delta q)\cdot F = \delta q\cdot T_F F$, which is round-off for any
operator and never saw $G$ (audit F14). This study replaces it with the defect of
the geometry the fluid actually uses,

$$D = \delta W_f - \delta W_s = F^{\mathsf T}(G - T_F^{\mathsf T})\,\delta q ,$$

proves when it vanishes or converges (`THEORY.md`), verifies that numerically on the
production operators (offline, no fluid run), and measures it in coupled runs.

```
./run.sh operator            # offline verification -> results/operator/   (~5 min, one Julia call)
./run.sh coupled             # coupled smoke set (4 operator pairs, ~15 min)
./run.sh coupled --set operators --resume   # Table 3 discretisation, 1.5 s, ~2 h per case (not run yet)
./run.sh --analyse-only      # figures/ + tables/ from whatever results exist
./run.sh all                 # operator + smoke + analysis
```

`analysis/work_conservation_analysis.ipynb` runs the same functions as the script
interactively (executed copy committed with outputs).

## Files

| file | content |
|---|---|
| `THEORY.md` | Lemma 1 (force+moment conservation ⇔ affine reproduction of $T_F^{\mathsf T}$), Theorem 1 (rigid modes, exact), Corollary 1 ($e_F$, $e_M$ = rigid work defects), Lemma 2 + Theorem 2 (deformations, $O(h^2)$ under stated hypotheses), time-discrete statement for the coupled runs. LaTeX-ready. |
| `operator_verification.py` | builds the production `CouplingTransfer` operators as matrices for n_span = 10…160 (matched `ny = 2 n_span`, non-matching `ny ≈ 2.37 n_span`, and the Table 3 50×150 plate at n_span 80), applies $G$ through a Python replica of `fluid/src/geom_update.jl` + `geom_receiver.jl`, and evaluates every (force op × geometry op × mode × load). Self-checks the extracted matrices against the production `apply_*` methods. |
| `fluid_geometry_check.jl` | applies one displacement through the production Julia geometry code on a FLOWVLM wing and returns the horseshoe AB midpoints (the replica check). |
| `cases.yaml` | coupled sets `smoke` (n_span 16, 8×32 plate, 40 steps of 4 ms; CRM/CRM, MC-CRM/CRM, RBF/RBF, RBF/CRM; ports 9201-9204) and `operators` (Table 3 discretisation, 1.5 s; the same four plus MC-CRM+μ/CRM; ports 9205-9209). |
| `analysis/` | `work_conservation_analysis.py` (+ notebook) |
| `figures/` | (a) `rigid_mode_defect`, (b) `deformation_convergence_{matched,nonmatching}`, (c) `accuracy_vs_conservation`, (d) `coupled_energy_defect` (PDF + PNG) |
| `tables/` | `table4_transfer.tex` (replacement for paper Table 4), `observed_orders.tex`, `coupled_smoke.tex`, `stencil_moments.csv`, `summary.json` |

## Metrics

* $e_W = |D| / \sum_a |F_a|\,U_a$, with $U_a$ the largest displacement of panel $a$ (LE, TE, force point). This is defined for every mode. `e_W_paper` $=|D|/\max(|\delta W_f|,|\delta W_s|)$ is also written but is ill-conditioned when a mode does almost no work at the force points (for example a twist about the bound vortex, or pitch about the quarter chord).
* operator defect $\|(G - T_F^{\mathsf T})\delta q\|$ and geometry error $\|G\delta q - \delta u(x_a)\|$ at the force points (RMS, relative); `transpose_geom_err_rel` is the same for $T_F^{\mathsf T}$.
* $e_F$, $e_M$: paper Eqs. (47)-(49) (moment about the global origin); `r_M{x,y,z}` components and `e_My_chord` (pitching residual about the root quarter chord / $|\sum F_z| c$, audit F46).
* `e_W_identity_adjoint`: the former metric. It is reported only to show it is round-off for every operator and is **not** a conservation measure.
* Coupled runs (`results/<set>/<case>/results/coupling/interface_energy_history.csv`): per interval $W_f^k = F^k\cdot(X^{k+1}-X^k)$ (the force sent times the motion of the fluid's own force points), $W_s^k = f^k\cdot\Delta q^k$ (from the solid's global vectors), `relative_defect` = $|W_f^k-W_s^k|/\max(|W_f^k|,|W_s^k|)$, `relative_defect_gross`, and the cumulative sums. `work_solid_applied_load_J` is the work of the extrapolated generalized-α load (a time-integration term, not a transfer defect). $e_F$, $e_M$ and the CP geometry error come from `coupling_history.csv`.

## Results (offline: `results/operator/`, coupled: `results/smoke/`)

**Replica.** The Python $G$ matches the production Julia code on a FLOWVLM wing to
1.2e-16 m (displacements up to 7.8e-3 m, n_span 40). The reference force points and
station/node positions agree to 3e-16 m. The extracted operator matrices match the
production `apply_force_transfer` / `apply_geometry_transfer` to ≤ 6.7e-16.

**(a) Rigid modes (Theorem 1).** Maximum $e_W$ over 3 translations, 3 rotations, all
levels and both mesh families, random loads:

| loads / geometry | CRM | RBF | $T_F^{\mathsf T}$ |
|---|---|---|---|
| CRM | 7.9e-2 (pitch) | 7.9e-2 | 1e-16 |
| MC-CRM | 8.8e-16 | 1.0e-16 | 6e-17 |
| MC-CRM+μ (opt-in) | 8.8e-16 | – | 9e-17 |
| RBF (F15) | 9.2e-16 | 1.4e-16 | 1.8e-16 |
| Shepard (pre-F15) | 1.1e-2 | 1.1e-2 | 7e-17 |

The 1-D CRM edge operator now integrates exactly on the LE/TE line. It used to sit
$10^{-6}c$ inside the edge (`edge_eval_xi_eps`), which left a 1.6e-7 rigid-rotation
defect for every CRM-geometry pair. The builder now checks that every segment is
covered (column sum = segment length to 1e-10). Corollary 1 ($D = -\theta\cdot r_M$)
holds to 7e-16 relative.

**(b) Deformations (Theorem 2).** Observed order of $e_W$, n_span 80→160 (mean of the
last two pairs in brackets), elliptic load:

| | bending | twist (mid-chord) | MMS plate target | camber |
|---|---|---|---|---|
| MC-CRM / CRM, matched | 1.98 | 1.98 | 1.99 | $e_W \approx 0.8$ (no convergence) |
| MC-CRM / CRM, non-matching | 2.00 | **1.31 (1.69)** | **1.40 (1.62)** | ≈ 0.8 |
| MC-CRM+μ / CRM, matched | 1.98 | 1.99 | 2.10 | ≈ 0.8 |
| MC-CRM+μ / CRM, non-matching | 2.00 | **2.03 (2.01)** | **1.95 (2.04)** | ≈ 0.8 |
| RBF / RBF, matched | 1.98 | 2.00 | exact (force points on nodes) | ≈ 1.0 |
| RBF / RBF, non-matching | 1.87 | 2.67 | 3.69 | ≈ 1.0 |
| CRM / CRM | 1.98 | $e_W \approx 0.50$ (no convergence) | 0.33 | ≈ 0.9 |

* Plain MC-CRM on non-matching meshes: the mixed moment $\mu_a=\sum w(x-x_a)(y-y_a)$ stays at about 0.8 % of $c\,h$ instead of decaying like $h^2$ (`stencil_moments.csv`; matched: $3.9\times10^{-3}\to3.4\times10^{-4}$ of $c h$). Hypothesis (A3) of Theorem 2 fails, so the twist defect tends to first order.
* The opt-in constraint `crm_mixed_moment_constraint: true` (MC-CRM+μ) gives $\mu_a = 0$ to 1e-16, and second order is restored on every mesh.
  * The four constraints were feasible with $w\ge0$ for every panel at every level and on the Table 3 plate (0 fallback panels).
  * The clamped-weight fraction is unchanged (25-33 %).
  * Transpose geometry error for the twist mode, non-matching, n_span 160: 9.9e-6 vs 1.4e-4 without the constraint.
  * Table 3 plate: 4.5e-5 vs 3.7e-4.
  * On matched meshes the constraint is not needed and the plain MC-CRM constant is slightly smaller.
* RBF converges only once the support radius is fixed (0.03 m for n_span ≥ 80). On coarse meshes the radius is enlarged to 3h (stationary regime), where compactly supported RBF interpolation saturates. This is visible as the n_span 20-40 plateau.
* Camber is not representable by one chordwise panel (model limit). The structure does work on it that the fluid geometry cannot exchange.

**(c) Accuracy vs conservation.** The transpose gives $e_W \le 10^{-16}$. Its geometry
error at the force points is $O(1)$ for CRM (twist: 100 %) and 1e-5…4e-3 for MC-CRM,
and it defines no LE/TE. The separate $G$ has geometry error $O(h^2)$ at all chord
stations (twist, Table 3 mesh: 1.2e-4) and work defect of the same order. On the
Table 3 discretisation (`table4_transfer.tex`): $e_F$ ≤ 1e-14 for all operators; $e_M$:
CRM 8.8e-2 ($e_{M_y}$ = 0.25, the $c/4$ lever arm), MC-CRM 4e-16, RBF 4.8e-15,
Shepard 8.7e-6; $e_W$ bending ≈ 2e-4, twist 2.0e-5 (MC-CRM/CRM), 3.8e-5 (MC-CRM+μ/CRM)
vs 0.50 (CRM/CRM).

**(d) Coupled smoke** (n_span 16, 8×32 plate, 40 × 4 ms, `tables/coupled_smoke.tex`). All
four pairs completed. Per-interval relative defect: median 0.9-1.8e-3, max 6e-3…2e-2
(at zero crossings of the work). Cumulative relative defect after 0.16 s: 1.6e-4
(RBF/RBF) to 3.4e-4 (RBF/CRM). $e_F$ ≤ 3e-15 for every pair; $e_M$: CRM 7.4e-2, the
others ≤ 3e-16. The early response is dominated by spanwise bending, for which plain
CRM also conserves to $O(h^2)$, so CRM/CRM is not worse than MC-CRM/CRM here. Its $O(1)$
defect appears only for pitch or twist (Theorem 1, Corollary 1). The magnitude is
consistent with the offline bending defect at n_span 16-20 (2-3e-3). The adjoint
identity in the metadata is 3e-16…2e-15 for every case.

The smoke runs predate the exact-edge change (CRM geometry offset $10^{-6}c$; effect
about $10^{-7}$ relative) and do not include MC-CRM+μ.

**Not run.** The `operators` set (Table 3 discretisation, 1.5 s, about 2 h per case;
five pairs including `mccrm_mixed_crm`). Run it with `./run.sh coupled --set operators --resume`,
then `./run.sh --analyse-only`.

**`mccrm_mixed_crm` needs a solid change.** `solid/structural_solver.py` must pass
`crm_mixed_moment_constraint` to `CouplingTransfer` and report it in its force-transfer
diagnostic. Until it does, the coupler stops that case at step 1 with an explicit error
rather than running plain MC-CRM under the wrong label.
