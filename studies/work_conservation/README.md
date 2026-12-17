# Interface work conservation without a transpose relation (Sec. 3.3-3.5, 4.1)

VarFlExI sends the loads to the plate with one operator, $f = T_F F$, and moves the fluid
with a **different** operator $G$ (the LE/TE station transfer, then the fluid's
station-to-node interpolation and bound-vortex placement). It does not use
$G = T_F^{\mathsf T}$ (van Schie et al. 2023): the transpose gives one displacement per
panel at the force point, while the lifting surface needs LE, TE and control point, a
one-to-many reconstruction the transpose does not define. The old "work conservation"
metric was the adjoint identity $(T_F^{\mathsf T}\delta q)\cdot F = \delta q\cdot T_F F$.
That identity is round-off for any operator and never involves $G$ (audit F14). This
study replaces it with the defect of the geometry the fluid actually uses,

$$D = \delta W_f - \delta W_s = F^{\mathsf T}(G - T_F^{\mathsf T})\,\delta q ,$$

It proves when $D$ vanishes or converges (`THEORY.md`, `tex/appendix_interface_work.tex`),
verifies that numerically on the production operators (offline, no fluid run) and
measures it in coupled runs.

**Operator pairs (loads / geometry).** The study uses only these three:

| case | loads $T_F$ | geometry $G$ | role |
|---|---|---|---|
| `crm_crm` | plain CRM (`crm_moment_conservative: false`) | 1-D CRM LE/TE edge transfer | baseline |
| `rbf_rbf` | conservative Wendland-C2 RBF ($H^{\mathsf T}$) | RBF interpolant ($H$) | literature (van Schie et al.) |
| `line_mccrm_crm` | MC-CRM$_\ell$ (`line_mccrm`): consistent line load on the quarter-chord segment, P2 trace DOFs | 1-D CRM LE/TE edge transfer | **production** |

## Commands

```
./run.sh operator               # offline verification -> results/operator/          (~4 min, one Julia call)
./run.sh coupled                # coupled smoke set (3 pairs, n_span 16, 40 steps)  (~10 min)
./run.sh paper                  # operator + coupled set `operators` + analysis    (3 cases x ~2 h)
./run.sh paper --shard 0/3 --port 9601   # same, split over three terminals (shards 1/3, 2/3 with ports 9602, 9603)
./run.sh --analyse-only         # tables/ from results/ (default --sets operators)
./run.sh all                    # operator + smoke + analysis
```

The `operators` set uses the Table 3 discretisation: n_span 80, a 50×150 plate,
dt = 1e-3 s, 0.5 s = 500 steps per case. `./run.sh paper` adds `fluid.sphere_factor 2.5`
and `fluid.nsteps_save 500`. It runs with `--resume`, so it skips completed cases. To
force a fresh run, move `results/operators/` aside first.

`analysis/work_conservation_analysis.ipynb` runs the same functions as the script
interactively.

## Files

| file | content |
|---|---|
| `THEORY.md` | Lemma 1 (force+moment conservation ⇔ affine reproduction of $T_F^{\mathsf T}$), Theorem 1 (rigid modes, exact), Corollary 1 ($e_F$, $e_M$ = rigid work defects), Lemma 2 + Theorem 2 (deformations, $O(h^2)$ under stated hypotheses), time-discrete statement for the coupled runs. |
| `operator_verification.py` | Builds the three pairs' production `CouplingTransfer` operators as matrices for n_span = 10…160 (matched `ny = 2 n_span`, non-matching `ny ≈ 2.37 n_span`, and the Table 3 50×150 plate at n_span 80). Applies $G$ through a Python replica of `fluid/src/geom_update.jl` + `geom_receiver.jl` and evaluates every (pair × mode × load). Self-checks the extracted matrices against the production `apply_*` methods. |
| `fluid_geometry_check.jl` | Applies one displacement through the production Julia geometry code on a FLOWVLM wing and returns the horseshoe AB midpoints (the replica check). |
| `cases.yaml` | Coupled sets `smoke` (n_span 16, 8×32 plate, 40 steps of 4 ms) and `operators` (paper; Table 3 discretisation, 0.5 s), each with the three pairs. |
| `tex/` | Manuscript section `work_conservation_section.tex` and the derivation `appendix_interface_work.tex` (assumptions H1-H5, rigid-motion proposition with converse, smooth-field proposition, mixed-moment term, camber exclusion, time-discrete balance). |
| `analysis/` | `work_conservation_analysis.py` (+ notebook). |
| `tables/` | see below. |
| `figures/` | diagnostic figures, only with `VARFLEXI_DIAGNOSTICS=1` (the paper figure is `studies/paper/figures/fig3_work_conservation`). |

### Tables (`tables/`, `.tex` + `.csv`)

| file | content | manuscript label |
|---|---|---|
| `wc_operator_conservation` | $e_F$, $e_M$, $e_{M_y}$, static $e_W$ (rigid, bending, twist) and force-point geometry error on the Table 3 mesh | `tab:wc_conservation` |
| `wc_work_defect_refinement` | $e_W$ bending/twist at n_span 160 and observed orders, matched and non-matching; $\mu/(ch)$, $\sigma_x^2/c^2$ | `tab:wc_refinement` |
| `wc_force_transfer_consistency` | force-transfer MMS error and order; aligned/cut diagnostic (reads `../mms/results/transfer{,_diagnostics}`) | `tab:wc_consistency` |
| `wc_coupled_energy_balance` (`.tex`) / `coupled_operators.csv` | coupled per-interval and absolute cumulative interface defect, mean $e_F$, $e_M$, CP geometry error | `tab:wc_coupled` |

Also written: `observed_orders.csv`, `stencil_moments.csv` and `summary.json` (provenance: git revision and run dates).

## Metrics

* $e_W = |D| / \sum_a |F_a|\,U_a$, with $U_a$ the largest displacement of panel $a$ (LE, TE, force point). This is defined for every mode. `e_W_paper` $=|D|/\max(|\delta W_f|,|\delta W_s|)$ is also written. It is ill-conditioned when a mode does almost no work at the force points (for example a twist about the bound vortex).
* Operator defect $\|(G - T_F^{\mathsf T})\delta q\|$ and geometry error $\|G\delta q - \delta u(x_a)\|$ at the force points (RMS, relative).
* $e_F$, $e_M$: paper Eqs. (47)-(49) (moment about the global origin), plus `r_M{x,y,z}` and `e_My_chord` (pitching residual about the root quarter chord / $|\sum F_z| c$, audit F46).
* `e_W_identity_adjoint`: the former metric. It is reported only to show that it is round-off for every operator; it is **not** a conservation measure.
* Coupled runs (`results/operators/<case>/results/coupling/interface_energy_history.csv`):
  * per interval $W_f^k = F^k\cdot(X^{k+1}-X^k)$ (the force sent times the motion of the fluid's own force points) and $W_s^k = f^k\cdot\Delta q^k$;
  * $e_W^k = |W_f^k-W_s^k|/\max(|W_f^k|,|W_s^k|)$;
  * cumulative: **published** `abs_cum_relative_defect` $=|\sum_k(W_f^k-W_s^k)|/\sum_k\sum_a|F_a^k||\Delta X_a^k|$. The signed value `signed_cum_relative_defect` is kept in `coupled_operators.csv` as a diagnostic.
  * $e_F$, $e_M$ and the CP geometry error come from `coupling_history.csv`. `work_solid_applied_load_J` is the work of the extrapolated generalized-α load: a time-integration term, not a transfer defect.

## Results

Offline results are in `results/operator/`; coupled results are in `results/operators/` (raw histories gitignored).

**Replica.**
* The Python $G$ matches the production Julia code on a FLOWVLM wing to 1e-16 m (displacements up to 7.8e-3 m, n_span 40).
* The extracted operator matrices match the production `apply_force_transfer` / `apply_geometry_transfer` to ≤ 3.2e-16 (adjointness ≤ 7.6e-14).

**Conservation, Table 3 mesh** (`wc_operator_conservation`).

| loads / geometry | $e_F$ | $e_M$ | $e_{M_y}$ | $e_W$ rigid | $e_W$ bend | $e_W$ twist |
|---|---|---|---|---|---|---|
| CRM / CRM | 8.5e-15 | 8.8e-2 | 0.250 | 1.6e-2 | 2.3e-4 | 0.50 |
| RBF / RBF | 7.2e-16 | 4.8e-15 | 8.3e-16 | <1e-16 | 2.5e-4 | 9.4e-6 |
| MC-CRM$_\ell$ / CRM | 8.8e-16 | 5.3e-16 | 3.2e-16 | 1.9e-16 | 2.5e-4 | 5.3e-5 |

**Refinement** (`wc_work_defect_refinement`).
* Bending is second order for all three pairs.
* Twist order (n_span 80 → 160):

  | pair | matched | non-matching |
  |---|---|---|
  | CRM / CRM | 0.00 (defect stays 0.50) | 0.00 |
  | RBF / RBF | 2.00 | 2.67 ($\mu/(ch)\approx10^{-2}$, not a clean rate) |
  | MC-CRM$_\ell$ / CRM | 2.00 | 2.00 ($\mu=0$ by construction) |

* At n_span 160 the twist defects of MC-CRM$_\ell$ and RBF are the same size (1.3e-5 and 1.2–1.5e-5).

**Consistency** (`wc_force_transfer_consistency`). Force MMS at n_span 64:

| operator | MMS error | order | aligned | cut |
|---|---|---|---|---|
| CRM | 8.6e-5 | 2.00 | – | – |
| RBF | 3.5e-5 | 2.00 | 3.5e-5 (2.00) | 5.7e-5 (non-monotone: 2.00, 0.75, 2.76) |
| MC-CRM$_\ell$ | 7.0e-5 | 2.00 | 7.0e-5 (2.00) | 7.0e-5 (2.00) |

**Coupled energy balance** (`wc_coupled_energy_balance`). 499 intervals, Table 3 discretisation, 0.5 s:

| loads / geometry | median $e_W^k$ | max $e_W^k$ | abs. cumulative | mean $e_M$ |
|---|---|---|---|---|
| CRM / CRM | 2.0e-3 | 0.17 | 5.9e-5 | 7.4e-2 |
| MC-CRM$_\ell$ / CRM | 2.3e-3 | 0.20 | 7.4e-5 | 1.5e-15 |
| RBF / RBF | 2.3e-3 | 0.17 | 7.5e-5 | 1.4e-15 |

The coupled energy balance does not separate the pairs; the moment residual does.

**Setup time** (n_span 160, non-matching): MC-CRM$_\ell$ 0.6 s, CRM 5.2 s, RBF 188 s. Between 18 % and 39 % of the P2 line weights are negative; this is expected for consistent quadratic loads and is reported, not suppressed.

**Claims and their limits.**
* MC-CRM$_\ell$ is **not** uniformly more accurate than RBF. RBF has the smaller MMS error constant and a comparable twist defect. MC-CRM$_\ell$ gives exact force/moment conservation and a clean second-order rate on both mesh families, without a support radius, at a fraction of the setup cost.
* The coupled set is one mesh and one 0.5 s window: a comparison of the pairs, not a convergence study.
* The no-transpose result is conditional. It is exact for rigid motions only when $T_F$ conserves force and moment, and second order for smooth deformations only under H1–H5. Plain CRM violates H2 and has an $O(1)$ twist defect.

**Status of the coupled table.**
* Provisional: it was reproduced from archived histories.
* The three runs used the same config, apart from transfer modes and port (sphere_factor 2.5, nsteps_save 500, 0.5 s / 500 steps, 499 intervals each).
* They ran on 2026-12-08/09 at revision 708ee1cd, before the 2026-12-12 code changes. For publication, rerun with `./run.sh paper` (see the commands above) and regenerate with `./run.sh --analyse-only`.
