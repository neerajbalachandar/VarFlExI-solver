# Work-conservation cleanup and publication gate

This is the local action list for the work-conservation study.

**Decision (author):** the study keeps exactly three pairs (loads / geometry):

1. `CRM / CRM`: the non-moment-conservative baseline.
2. `RBF / RBF`: the Wendland-C2 conservative baseline.
3. `line_mccrm / CRM`: MC-CRM_l, the **production** pair.

Everything else has been removed from `operator_verification.py`, the analysis, the tables, the
docs and the results of this folder: MC-CRM, MC-CRM+mu, line P1, RBF-P2, the P2-trace geometry,
the transpose-geometry columns, RBF/CRM and line/RBF. It is not a diagnostic control any more.
The production pair stays `line_mccrm / CRM`; `line_mccrm / trace` is dropped.

## Table names

| old | new file (`tables/`) | label |
|---|---|---|
| Table 4 / `wc_table1_conservation` | `wc_operator_conservation` | `tab:wc_conservation` |
| Table 4b / `wc_table2_refinement` | `wc_work_defect_refinement` | `tab:wc_refinement` |
| Table 4c / `wc_table4_consistency` | `wc_force_transfer_consistency` | `tab:wc_consistency` |
| Table 4d / `wc_table3_coupled` | `wc_coupled_energy_balance` (+ `coupled_operators.csv`) | `tab:wc_coupled` |

In the paper pipeline (`studies/paper/tables/`) they are `table_wc_operator_conservation`,
`table_wc_work_defect_refinement`, `table_wc_force_transfer_consistency` and
`table_wc_coupled_energy_balance`.

## Immediate corrections

- [x] Cumulative metric. The table publishes `abs_cum_relative_defect`
  $=|\sum_k(W_f^k-W_s^k)|/\sum_k\sum_a|F_a^k||\Delta X_a^k|$, matching the caption.
  `coupled_operators.csv` also keeps `signed_cum_relative_defect` (diagnostic) and
  `cum_gross_work_J`.
- [x] Raw histories. They are present locally (gitignored) in
  `results/operators/{crm_crm,rbf_rbf,line_mccrm_crm}/results/coupling/`:
  `interface_energy_history.csv` has 499 intervals and `coupling_history.csv` 500 steps.
- [x] `./run.sh --analyse-only` reran from those histories after the metric fix.
- [x] `tables/coupled_operators.tex` is deleted and no longer generated; `coupled_operators.csv` is kept.

## Documentation/configuration cleanup

- [x] `README.md`, `run.sh`, the `cases.yaml` comments, `studies/TODO.md`, `studies/COMMANDS.md`,
  `studies/STUDIES_OVERVIEW.md` and `studies/RESULTS_INDEX.md` now agree on the campaign:
  three cases, `n_span=80`, a 50x150 plate, `dt=1e-3 s`, 0.5 s / 500 steps.
- [x] Stale statements removed: 8/9 pairs, 1.5 s, "not run yet", old port lists.
- [x] Status wording. The coupled table is **provisional**: reproduced from archived histories of
  revision 708ee1cd (2026-12-08/09), from before the 2026-12-12 code changes. After the rerun
  below, mark it "reproduced".

## Author decisions (settled)

- [x] Production pair: `line_mccrm / CRM`.
- [x] Paper claim. MC-CRM_l conserves force and moment to round-off and converges at second order
  on aligned and cut meshes without a support radius. It is **not** uniformly more accurate than
  Wendland-C2 RBF: RBF has the smaller MMS error constant and a comparable twist defect.
- [x] Coupled record. One mesh and 0.5 s is a coupled comparison, not coupled convergence; the
  section text says so.

## Evidence still required before publication

- [x] The three cases have matching configuration: they differ only in the transfer modes and the
  port. All use sphere_factor 2.5, nsteps_save 500, 0.5 s / 500 steps and 499 intervals, and the
  histories are archived locally.
- [x] Force/moment points. The coupled $e_F$, $e_M$ compare the aerodynamic force targets (c/4)
  with the nodal loads at the nodes of each operator: CG1 force DOFs for CRM, P2 load points for
  MC-CRM_l, interface nodes for RBF.
- [x] Coupled table checked after the sign fix. The absolute cumulative defect is 5.9e-5 (CRM),
  7.4e-5 (MC-CRM_l) and 7.5e-5 (RBF), with median $e_W^k$ 2.0-2.3e-3. No winner is declared from
  the energy balance; the separating metric is the moment residual (mean $e_M$ 7.4e-2 for CRM,
  1e-15 for the others).
- [x] The manuscript says the no-transpose result is conditional: exact for rigid modes when
  $T_F$ conserves force and moment, and second order under H1-H5
  (`tex/work_conservation_section.tex`).
- [ ] Rerun the three coupled cases at the current code revision (`./run.sh paper`, see
  `README.md`), then run `./run.sh --analyse-only` and `cd ../paper && ./run.sh`.
- [ ] Independent review of the derivation (`tex/appendix_interface_work.tex`).

## Facts to preserve

- MC-CRM_l converges at second order in the MMS response on aligned and cut meshes, with
  round-off force/moment residuals in the offline checks.
- Plain CRM has $e_{M_y}=1/4$ and an O(1) twist work defect.
- The Shepard filter is retired and must not re-enter comparisons.
