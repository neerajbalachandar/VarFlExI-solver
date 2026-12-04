# Interface work conservation without a transpose relation (Sec. 3.3-3.5, 4.1, Table 4)

VarFlExI sends the loads to the plate with one operator, $f = T_F F$ (CRM, MC-CRM,
MC-CRM+$\mu$, the consistent line operator MC-CRM$_\ell$ = `line_mccrm`, or the
Wendland-C2 RBF), and moves the fluid with a **different** operator $G$ (1-D CRM, RBF
or exact P2-trace evaluation at the LE/TE stations, then the fluid's station-to-node
interpolation and bound-vortex placement). It does not use $G = T_F^{\mathsf T}$ (van Schie et al. 2023), because the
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
./run.sh coupled             # coupled smoke set (8 operator pairs, ~25 min)
./run.sh coupled --set operators --resume   # Table 3 discretisation, 1.5 s, ~2 h per case, 8 cases (not run yet)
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
| `cases.yaml` | coupled sets `smoke` (n_span 16, 8×32 plate, 40 steps of 4 ms) and `operators` (Table 3 discretisation, 1.5 s), each with the pairs CRM/CRM, MC-CRM/CRM, RBF/RBF, RBF/CRM, MC-CRM+μ/CRM, MC-CRM$_\ell$/CRM, MC-CRM$_\ell$/RBF, MC-CRM$_\ell$/P2 trace. |
| `tex/` | manuscript section `work_conservation_section.tex` (definitions, metrics, results, geometry transfer) and the complete derivation `appendix_interface_work.tex` (assumptions H1-H5, rigid-motion proposition with converse, smooth-field proposition with explicit Taylor remainder bound, the mixed-moment term, the camber exclusion, time-discrete balance). |
| `analysis/` | `work_conservation_analysis.py` (+ notebook) |
| `figures/` | (a) `rigid_mode_defect`, (b) `deformation_convergence_{matched,nonmatching}`, (c) `accuracy_vs_conservation`, (d) `coupled_energy_defect`, (e) `force_consistency` (MMS, aligned and cut meshes) (PDF + PNG) |
| `tables/` | `wc_table1_conservation` (Table 3 mesh), `wc_table2_refinement` (orders, $\mu/(ch)$), `wc_table3_coupled` (completed coupled runs; labelled SMOKE until the `operators` set exists), `wc_table4_consistency` (force MMS, reads `studies/mms/results/transfer{,_diagnostics}`); `.tex` + `.csv`; `observed_orders.csv`, `stencil_moments.csv`, `summary.json`. Captions carry the git revision. |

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

**Current results** (regenerated with `./run.sh operator`, `cd ../mms && ./run.sh transfer`, the MMS plateau diagnosis and the coupled smoke set; full tables in `tables/wc_table*.csv`, captions carry the git revision):

* **Conservation, Table 3 mesh** (`wc_table1`).
  * $e_F,e_M\le5\times10^{-15}$ and rigid-mode $e_W\le2\times10^{-16}$ for MC-CRM, MC-CRM+μ, MC-CRM$_\ell$ and RBF, with every geometry map.
  * Plain CRM: $e_M=8.8\times10^{-2}$, $e_{M_y}=0.250$ (= 1/4, derived), twist $e_W=0.50$.
* **Refinement** (`wc_table2`). Bending is second order for all operators. Twist order on non-matching meshes:

  | operator pair | order |
  |---|---|
  | MC-CRM | 1.31 |
  | MC-CRM+μ | 2.03 |
  | MC-CRM$_\ell$ / CRM | 2.00 |
  | MC-CRM$_\ell$ / P2 trace | 2.00 |
  | RBF / RBF | 2.67 |
  | MC-CRM$_\ell$ / RBF | 0.16 (non-monotone, RBF geometry) |

  The MC-CRM defect minus the predicted mixed-moment term $D_\mu$ equals the MC-CRM+μ defect ($9.81$ vs $9.85\times10^{-6}$ at n_span 160).
* **Consistency** (`wc_table4`, `../mms/results/transfer_diagnostics/DIAGNOSIS.md`). Force MMS at n_span 64:

  | operator | error | order |
  |---|---|---|
  | MC-CRM, MC-CRM+μ | $3.9$–$4.0\times10^{-4}$ | −1.3 to −1.6 (divergent at the finest pair) |
  | MC-CRM$_\ell$ | $7.0\times10^{-5}$ | 2.00 on aligned and cut meshes |
  | RBF, aligned | $3.5\times10^{-5}$ | 2.00 |
  | RBF, cut | $5.7\times10^{-5}$ | non-monotone (2.00, 0.75, 2.76) |

  The cause of the MC-CRM failure is the chordwise spread of the constrained panel stencils (second moment ≈ 0.036 c², constant). It is not the vertex-only insertion (the P1 line converges at 2.00) and not the reference (two independent references agree to 1e-3 of the error).
* **Coupled smoke** (`wc_table3`, labelled SMOKE). Cumulative relative defect after 0.16 s:

  | loads / geometry | defect |
  |---|---|
  | MC-CRM$_\ell$ / P2 trace | 3.7e-5 |
  | MC-CRM$_\ell$ / RBF | 3.7e-5 |
  | RBF / RBF | 1.6e-4 |
  | MC-CRM$_\ell$ / CRM | 2.2e-4 |
  | CRM / CRM | 2.2e-4 |
  | MC-CRM / CRM | 2.7e-4 |
  | RBF / CRM | 3.4e-4 |

* **Setup time** (n_span 160, non-matching): MC-CRM$_\ell$ 0.8 s, MC-CRM 8.4 s, RBF 237 s. 18-40 % of the P2 line weights are negative (expected for consistent quadratic loads; reported, not suppressed).
* **Regression.** The CRM / MC-CRM / RBF MMS rows match the preserved baseline (`../mms/results/transfer_regression_baseline_*`) to ≤ 7e-11 relative (solver round-off). `coupling/tests/test_line_transfer.py` passes: partition of unity, affine/quadratic reproduction, force and moment conservation, P2 edge-midpoint loading against an independent dolfin facet assembly, exact trace geometry, and the unchanged `crm` path.

**Recommended pair:** `force_transfer_mode: line_mccrm`, `displacement_transfer_mode: trace`. It passes every gate item of `studies/TODO.md` §1.3 except the Table 3 `operators` coupled set, which has not been run. The production default in `config/` and in `studies/common/baseline/` is unchanged until that set confirms it.

**Not run.** The `operators` set (Table 3 discretisation, 1.5 s, about 2 h per case, 8 pairs). Run it with `./run.sh coupled --set operators --resume`, then `./run.sh --analyse-only`. `tables/wc_table3_coupled.tex` then switches from the smoke set to it automatically.
