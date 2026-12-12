# VarFlExI studies (CMAME submission)

Each folder reproduces one part of the paper. Run its `run.sh`; results and
figures are written inside the folder.

| folder | paper section | what it runs |
|---|---|---|
| `work_conservation/` | Sec. 3.3-3.5, 4.1 (Table 4) | offline operator verification of interface work conservation without a transpose relation (proof + convergence), plus coupled runs with CRM / MC-CRM / RBF |
| `time_complexity/` | Sec. 4.2 / 5.1 (Table 6) | timed coupled runs, per-component cost and empirical scaling exponents |
| `heathcote_validation/` | Sec. 5 (Table 5, Figs. 3-4) | Heathcote et al. (2008) heaving plates through the production solver (`run.sh`) |
| `mms/` | Sec. 6-7 (Tables 7-12, Fig. 5) | method of manufactured solutions (`verification/mms_2`) |
| `parameter_sweeps/` | Appendix A.1 (Table 13, Figs. 6-9) | dt, N_span, particles/step and structural-mesh sensitivity with observed order / GCI |

`COMMANDS.md` lists the commands in paper order. `STUDIES_OVERVIEW.md` explains every study in plain words
(question, cases, paper outputs, status) and gives the remaining runs in order.

## Conventions shared by every study

* **Baseline.** `common/baseline/` holds the three solver configs at the paper's
  Table 3 values. A study never edits it; each case = baseline + the updates listed
  in the study's `cases.yaml`. (The repository `config/` is not used by the studies.)
* **Case files.** `cases.yaml` lists named *sets* of cases. Each case is
  `{name, fluid: {...}, solid: {...}, coupling: {...}, notes: {...}}` with flat keys of the
  three config files (see `common/run_study.py`).
* **Runner.** `python ../common/run_study.py --set <set> [--dry-run|--resume|--only <glob>]`
  writes `results/<set>/<case>/{config/, run_manifest.yaml, run.log, results/}` and launches the
  repository `run.sh` with `VARFLEXI_CONFIG_DIR=results/<set>/<case>/config`. Cases run one
  after another (one coupling port). `--resume` skips cases whose manifest says `completed`.
* **Outputs of a case** (`results/<set>/<case>/results/`):
  `coupling/coupling_history.csv`, `coupling/interface_energy_history.csv`,
  `coupling/coupling_run_metadata.json`, `solid/solid_v18_diagnostics.csv`,
  `solid/solid_state_history.csv`, `fluid/<run_name>_coupling_diagnostics.csv`,
  `fluid/<run_name>_aerodynamic_station_history.csv`.
* **Analysis.** Each study has `analysis/` with a notebook (and a script version that
  `run.sh --analyse-only` executes headlessly). Figures go to `figures/` as vector PDF
  (+ PNG preview) in the CMAME/Elsevier style of `common/varflexi_post.py`
  (90 mm single / 190 mm double column, Type-42 fonts, colour-blind palette). LaTeX
  tables go to `tables/`.
* **Environment.** `common/env.sh` activates `fenics-env`, puts Julia's OpenSSL first on
  `LD_LIBRARY_PATH` and pins the BLAS/Julia thread counts.
