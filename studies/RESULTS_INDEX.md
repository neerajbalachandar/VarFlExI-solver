# Where the results are (status 2026-12-06)

Each study writes its outputs inside its own folder:

- `results/` — raw solver output;
- `tables/` — the study's own analysis tables;
- `figures/` — diagnostic figures, written only with `VARFLEXI_DIAGNOSTICS=1`.

The paper figures and tables are written only by `paper/run.sh`, into `paper/figures/` and `paper/tables/`. `paper/tables/paper_results_report.md` lists every paper item as written or skipped, and why.

The smoke-test outputs were removed on 2026-12-06. After a new smoke test, run `./clean_smoke.sh --yes` to remove them again; without `--yes` it only lists what it would remove.

## Layout

Coupled runs always go to `<study>/results/<set>/<case>/`. Each case folder holds:

- `config/` — the three flat configs actually used;
- `run_manifest.yaml` — status, git revision, CLI overrides;
- `run.log`;
- `results/{fluid,solid,coupling}/` — solver output.

| study | in `results/` now | written by | paper items |
|---|---|---|---|
| `mms/` | `structural/`, `transfer/`, `transfer_diagnostics/`, `vpm/`, `coupled/<variant>/level_<r>/`, `selftest/`, `MMS_REPORT.md`, `logs/`; `transfer_regression_baseline_c0637089/` (frozen reference, do not overwrite); to run: `structural/*_finite*`, `coupled/two_way_finite/` | `mms/run.sh paper` (`finite` for the finite-rotation parts) | Table 7, Fig. 5, Fig. 5b, Tables 9, 11 |
| `work_conservation/` | `operator/` (offline operator verification, 3 pairs), `logs/`, `operators/{crm_crm,rbf_rbf,line_mccrm_crm}/` (Table 3 discretisation, 0.5 s / 500 steps, revision 708ee1cd; provisional, rerun pending) | `work_conservation/run.sh paper` | operator conservation, work defect refinement, force-transfer consistency, coupled energy balance (`work_conservation/tables/wc_*`) |
| `finite_rotations/` | `verify/` (patch, objectivity, roll-up, cantilever, MMS, Newton CSVs + `summary.json`), `coupled_smoke/`, `coupled_flexible/` (gate items), `logs/`; to run: `coupled_finite_range/` | `finite_rotations/run.sh paper` (`verify` for `verify/`) | finite-rotation gate table |
| `flutter/` | `linear_pk/` (p-k roots and summary); to run: `u_sweep/U<speed>/` | `flutter/run.sh paper` | flutter figure and table |
| `heathcote_validation/` | empty; to run: `stability/`, `stability_confirm/`, `fig3_kg182/`, `resolution/`, `ramp/`, `sphere_sensitivity/`, `fig4_kg_sweep/` | `heathcote_validation/run.sh all` | Table 5, 5b, 5c, Figs. 3, 4, 4b, ramp |
| `parameter_sweeps/` | empty; to run: `conv_dt/`, `conv_dt_fixed_sigma/`, `conv_nspan/`, `conv_pps/`, `conv_solid_mesh/`, `physical_stiffness/` | `parameter_sweeps/run.sh paper` | Table 8, A1, A2, Fig. A1 |
| `time_complexity/` | empty; to run: `paper_table6/`, `scaling_*/`, `particle_growth/` (each with `benchmark_runs.csv`) | `time_complexity/run.sh paper` | Table 6, 6b, cost figure |

Notes:

- `finite_rotations/results/coupled_smoke` is kept on purpose. It is the "small vs finite at small deflection" item of the verification gate, not a pipeline smoke test. `finite_rotations/run.sh paper` re-runs it in minutes.
- `logs/` folders hold the console logs of earlier manual runs. Current runs write their log into each case folder (`run.log`).

The commands and ports are in `COMMANDS.md`, section P. The status of every paper item is in `paper/RESULTS_STATUS.md`.
