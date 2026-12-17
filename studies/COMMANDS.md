# Commands to regenerate every result of the paper, in order

All commands are run from the repository root unless stated. Every study writes
`results/`, `figures/` (vector PDF + PNG preview) and `tables/` (LaTeX) inside
its own folder. Nothing here touches `config/`.

Wall times are single-thread estimates on this 12-core workstation, from the
smoke and calibration runs. Coupled runs cannot share a coupling port, so two
processes at the same time need different `--port` values (see step 0.3).

---

## 0. Before anything else (≈ 30 min)

### 0.1 Environment
```bash
source studies/common/env.sh          # activates fenics-env, Julia OpenSSL fix, 1 thread for BLAS/Julia
python -c "import dolfin, yaml; print(dolfin.__version__)"      # 2019.1.0
julia --project=.. -e 'using FLOWUnsteady'                      # loads without error
```

### 0.2 Smoke tests of every study (each a few minutes; run them one after another)
They check the full pipeline: configs → run.sh → outputs → analysis → figures.
Smoke figures are not saved; `cd studies/paper && ./run.sh --smoke /tmp/paper_smoke` draws every paper figure from the smoke sets (watermarked) to test the plotting.
```bash
cd studies/mms                  && ./run.sh selftest && ./run.sh scalar        && cd ../..
cd studies/work_conservation    && ./run.sh all                                && cd ../..   # operator + smoke + analysis
cd studies/time_complexity      && ./run.sh                                    && cd ../..   # default = smoke
cd studies/parameter_sweeps     && ./run.sh --set smoke && ./run.sh --analyse-only --sets smoke && cd ../..
cd studies/heathcote_validation && ./run.sh --set smoke && ./run.sh --analyse-only && cd ../..
studies/clean_smoke.sh --yes     # then remove every smoke output again (results, smoke-only tables)
```
Where every result lives: `studies/RESULTS_INDEX.md`.

### 0.3 Running cases in parallel
`run_study.py` runs the cases of a set one after another. To use more cores,
start several shards in separate terminals, each with its own port:
```bash
./run.sh --set fig4_kg_sweep --shard 0/4 --port 9501 --resume
./run.sh --set fig4_kg_sweep --shard 1/4 --port 9502 --resume
./run.sh --set fig4_kg_sweep --shard 2/4 --port 9503 --resume
./run.sh --set fig4_kg_sweep --shard 3/4 --port 9504 --resume
```
`--resume` skips completed cases, so an interrupted set can be restarted with the
same command. Do **not** run anything else while `time_complexity` is running.

Disk: only ~9 GB are free on this machine. The solid writes field files (XDMF/VTU, ~5 MB per step at 50×150) every
`field_output_every` steps. The study baselines set a stride; the analyses read
only CSV files.

---

## P. Paper revision: every run in one go (CMAME revision plan; TODO.md section 4)

Each study has a `paper` target. All targets are resumable (`--resume`), so the same command restarts an interrupted run. Then `studies/paper/run.sh` writes **all** paper figures and tables, and nothing else:

- figures: `studies/paper/figures/*.pdf|png`;
- tables: `studies/paper/tables/*.tex|csv`;
- `tables/paper_results_report.md` lists every item as written or skipped, with the reason.

Study analyses save figures only with `VARFLEXI_DIAGNOSTICS=1`.

Coupling ports must be unique among processes running at the same time. The ports below never collide (MMS picks free ports itself).

Machine: 12 cores, 62 GB. Keep the concurrent coupled processes at 10 or fewer, with 1 thread each (`env.sh` sets that).

```bash
source studies/common/env.sh

# ---- Phase A: verification and short runs (~3-4 h; one after another, or each in its own terminal)
cd studies/mms               && ./run.sh paper            && cd ../..  # P4 + RBF-P2 + finite rotations: selftest, structural (small
                                                                       #   and finite rotations), transfer (incl. rbf_p2), diagnostics, vpm,
                                                                       #   coupled r = 1,2,4,8 x 4 variants incl. two_way_finite (~4-5 h)
# (if the rest of the MMS is already done: cd studies/mms && ./run.sh finite   # finite-rotation parts only, ~1.5-2 h)
cd studies/finite_rotations  && ./run.sh paper            && cd ../..  # coupled smoke/flexible/finite-range (6 cases, ~1 h) + gate table
cd studies/flutter           && ./run.sh pk               && cd ../..  # linear p-k (~1 min)

# ---- Phase A2 (2026-12-08): coupled MMS with the production line_mccrm transfer (~1.5 h)
cd studies/mms && ./run.sh coupled_line && cd ../..

# ---- Phase B: work conservation, flutter, Appendix A (all at the same time; 8 processes)
# B2 work conservation: Table 3 coupled `operators` set = crm_crm, rbf_rbf, line_mccrm_crm (0.5 s each)
cd studies/work_conservation
SKIP_OPV=1 ./run.sh paper --only crm_crm        --port 9601   # without SKIP_OPV=1: first ~4 min offline operator check
SKIP_OPV=1 ./run.sh paper --only rbf_rbf        --port 9602
SKIP_OPV=1 ./run.sh paper --only line_mccrm_crm --port 9603
# B4 aeroelastic U-sweep with line_mccrm (remove the old MC-CRM results/u_sweep first)
cd studies/flutter
./run.sh paper --shard 0/2 --port 9801
./run.sh paper --shard 1/2 --port 9802
# B3 Appendix A: conv_dt, conv_nspan, conv_pps, conv_solid_mesh
cd studies/parameter_sweeps
./run.sh paper --shard 0/3 --port 9311 --balance
./run.sh paper --shard 1/3 --port 9312 --balance
./run.sh paper --shard 2/3 --port 9313 --balance
./run.sh --analyse-only                   # after all three shards finished

# ---- Phase C: Heathcote validation (22 cases: Fig. 3, k_G sweep, resolution; ~9 h on 6 slices)
cd studies/heathcote_validation
./run.sh paper --shard 0/6 --port 9501 --balance
./run.sh paper --shard 1/6 --port 9502 --balance
./run.sh paper --shard 2/6 --port 9503 --balance
./run.sh paper --shard 3/6 --port 9504 --balance
./run.sh paper --shard 4/6 --port 9505 --balance
./run.sh paper --shard 5/6 --port 9506 --balance
./run.sh --analyse-only                   # after all six slices finished
cd ../..

# ---- Phase D: cost, ONLY WHEN ASKED, on an otherwise idle machine, after validation
# cd studies/time_complexity && ./run.sh paper --cpu-list 2-5 && cd ../..   # Table 6, Table 6b (~10-15 h)

# ---- Phase E: every paper figure and table
cd studies/paper && ./run.sh              # executes paper_results.ipynb; see tables/paper_results_report.md
```

`--balance` assigns the cases to shards by estimated cost, longest first, instead of taking every N-th case. The Heathcote `paper` target uses it internally. All shards of one target must get the same arguments apart from `--shard` and `--port`.

Failed cases do not stop a target (`--keep-going`). Flutter speeds that failed are not rerun on restart (`--skip-failed`): their failure is the result.

The `paper` targets run the study analysis at the end of each shard, so the last shard to finish leaves the complete tables. `./run.sh --analyse-only` in any study recomputes them from `results/`.

The work-conservation and finite-rotation `paper` targets re-run the operator verification and the gate analysis; both are cheap.

**Wall time** (single thread per process; estimates from the smoke and calibration runs):

| run | cases | single process | as sharded above |
|---|---|---|---|
| A: MMS `paper` | 4 studies, coupled r = 8 x 4 variants | ~4-5 h | – |
| A: MMS `finite` (only the finite-rotation parts) | plate spatial + temporal, coupled two_way_finite r = 1-8 | ~1.5-2 h | – |
| A: finite rotations `paper` | 6 | ~1 h | – |
| C: Heathcote `paper` (fig3_kg182 2 + fig4_kg_sweep 18 + resolution 2; 1T ramp, 1-2 fitted periods) | 22 | ~55 h | ~9 h on 6 slices |
| A2: MMS `coupled_line` | 2 variants x r = 1-8 | ~1.5 h | – |
| B2: work conservation `operators` (0.5 s each) | 3 | ~6 h | ~2 h, 3 in parallel |
| B3: `conv_*` (wake cut ~3 spans behind the wing) | 12 + shared | ~45 h | ~16 h on 3 shards |
| B4: flutter `u_sweep` | 8 | ~8 h | ~4 h on 2 shards |
| D: time complexity (only when asked) | – | ~10-15 h | – |
| E: paper notebook | – | ~2 min | – |

- Heathcote times: the `--balance` planner assumes 0.7 ms per particle; the December 2026 smoke tests measured ~0.17 ms (heathcote README "Wall time").

**Decisions that change what is run** (defaults in brackets):

- Heathcote fluid stability: `vpm_relaxation: pedrizzetti` in the Heathcote baseline (README "Fluid stability").
- Heathcote 18 Hz plate-mode growth (cases > ~5 s blew up): fixed with generalized-alpha alpha_inf 0.0 in baseline/solid_params.yaml (R at kG 1.82 +0.15 %, lag +0.09 deg); eta_k 3.5e-4 was tried and rejected (R -30 %). README "Fluid stability", second issue.
- Heathcote plate properties: calibrated on Heathcote Fig. 5 (flexible E = 200 GPa, inflexible E = 1.85e10 Pa; README).
- Production transfer operator: line_mccrm loads + CRM geometry (both baselines; MC-CRM fails the finest transfer MMS level).
- `rotation_model` [small].
- Flutter case: the homogeneous plate diverges first; see the flutter README.

---

## 1. Paper Sec. 3.3–3.5 and 4.1: interface work and load-transfer consistency
Order matters: the consistency table reads the MMS transfer results.
```bash
cd studies/mms
./run.sh transfer                                    # force/displacement transfer MMS incl. line_mccrm, mc_crm_mixed, trace (~5 min)
cd ../..
python verification/mms_2/study_transfer_diagnostics.py \
       --config studies/mms/mms_config.yaml \
       --out studies/mms/results/transfer_diagnostics   # MC-CRM plateau diagnosis, aligned + cut meshes (~15 min) -> DIAGNOSIS.md
python coupling/tests/test_line_transfer.py         # regression tests of the line operator and trace geometry (~1 min)
cd studies/work_conservation
./run.sh operator                          # offline verification, 3 pairs (CRM/CRM, RBF/RBF, MC-CRM_l/CRM) x mesh families (~4 min)
./run.sh coupled --set smoke --resume      # 3 pairs, small case (~10 min)
./run.sh paper                             # 3 coupled runs at the Table 3 discretisation (n_span 80, 50x150, dt 1e-3 s,
                                           # 0.5 s = 500 steps; ~2 h each; split with --shard I/3 --port P or --only <case>)
./run.sh --analyse-only                    # tables/wc_*.{tex,csv} (figures only with VARFLEXI_DIAGNOSTICS=1)
cd ../..
```
Paper material:
* `tex/work_conservation_section.tex`: the section (definitions, metrics, results, geometry transfer).
* `tex/appendix_interface_work.tex`: the full derivation.
* `tables/wc_operator_conservation.tex` (tab:wc_conservation), `wc_work_defect_refinement.tex` (tab:wc_refinement),
  `wc_force_transfer_consistency.tex` (tab:wc_consistency), `wc_coupled_energy_balance.tex` (tab:wc_coupled; data in `coupled_operators.csv`).

`./run.sh paper` uses `--resume`, which skips completed cases. To rerun the coupled set from scratch, first
`mv results/operators results/operators_708ee1cd`.  The coupled table is provisional until that rerun:
it is reproduced from the 2026-12-08/09 histories of revision 708ee1cd.

### 1b. Finite-rotation plate (TODO §2; feature switch, production default stays `rotation_model: small`)
```bash
cd studies/finite_rotations
./run.sh tests                              # rotation utilities: exp/log maps, series branch, UFL derivatives (~10 s)
./run.sh verify all                         # patch, objectivity, rollup, cantilever, mms_spatial, mms_temporal, newton (~10 min)
./run.sh coupled --set coupled_smoke --resume      # small vs finite, line_mccrm + trace (~10 min)
./run.sh coupled --set coupled_flexible --resume   # E = 3e7, larger deflection (~20 min)
./run.sh --analyse-only                     # tables/finite_rotation_gate.{md,tex,csv} (figures only with VARFLEXI_DIAGNOSTICS=1)
cd ../work_conservation && ./run.sh operator && ./run.sh --analyse-only   # finite modes frot_x/y/z, f_roll in the operator metrics
cd ../..
```
The gate table reads `studies/work_conservation/results/operator/metrics.csv`, so run
`operator` before the finite-rotation analysis to fill the transfer row. Design and results: `finite_rotations/DESIGN.md`.

## 2. Paper Sec. 4.2 / 5.1: computational time (Table 6)
Run on an otherwise idle machine; pin cores.
```bash
cd studies/time_complexity
./run.sh --set paper_table6 --set scaling_nspan --set scaling_solid_mesh --set scaling_pps --set particle_growth \
         --threads 1 --cpu-list 2-5 --resume      # ~14-15 h
./run.sh --analyse-only                            # component bars, log-log exponents with 95 % CI, cost vs particle count, memory
cd ../..
```

## 3. Paper Sec. 5: Heathcote et al. (2008) validation (Table 5, Figs. 3-4)
Runs through the production `run.sh` path (the separate validation solver files were removed).

The fluid instability at k_G 1.82 is resolved in the baseline (`vpm_relaxation: pedrizzetti`, README
"Fluid stability"). The paper run is 22 cases: `fig3_kg182` (2), `fig4_kg_sweep` (2 plates x 9 k_G), `resolution` (2).
```bash
cd studies/heathcote_validation
./run.sh paper --shard 0/6 --port 9501           # ... --shard 5/6 --port 9506, one terminal each
./run.sh --analyse-only
./run.sh --set legacy_properties --resume          # optional: why the published E values cannot be used
cd ../..
```
See `studies/heathcote_validation/README.md` for the plate properties and the cost of each set.

## 4. Paper Sec. 6-7: method of manufactured solutions (Tables 7-12, Fig. 5)
```bash
cd studies/mms
./run.sh all                                        # selftest, scalar, structural (small + finite rotations), transfer, vpm,
                                                    #   coupled (two_way, prescribed_structure, bc_without_surface_velocity,
                                                    #   two_way_finite; r = 1,2,4,8)
./run.sh finite                                     # finite rotations only (rotation_model finite): plate spatial + temporal
                                                    #   (~20 min) and coupled two_way_finite r = 1,2,4,8 (~1-1.5 h)
./run.sh coupled --levels 1,2,4,8 --variants two_way   # rerun only the two-way coupled levels
./run.sh --analyse-only                             # tables/table7..12_*.tex; Fig. 5 -> studies/paper/figures (paper notebook)
cd ../..
```

## 5. Appendix A.1: sensitivity and convergence (Table 13, Figs. 6-9)
```bash
cd studies/parameter_sweeps
# discretisation-convergence sets with observed order and GCI (default sets, ~160 h single-thread in total)
./run.sh --set conv_dt --resume              # runs the shared Table 3 case first; the other sets reuse it
./run.sh --set conv_dt_fixed_sigma --resume
./run.sh --set conv_nspan --resume
./run.sh --set conv_pps --resume
./run.sh --set conv_solid_mesh --resume
# reproductions of the published Table 13 values with the corrected code (optional, ~200 h)
./run.sh --set paper_dt --resume
./run.sh --set paper_nspan --resume
./run.sh --set paper_pps --resume
# optional physical parameter studies
./run.sh --set physical_stiffness --resume
./run.sh --set physical_vinf --resume
./run.sh --analyse-only                      # Figs. 6-9 equivalents, convergence plots, tables/*_gci.tex
cd ../..
```

---

## Suggested schedule
Use section P above: phase A (verification, done), phase B (work conservation x 2, Appendix A x 3,
flutter x 1, at the same time; ~2-2.5 days), phase C (time complexity, idle machine), phase D (Heathcote
validation x 6, ~1.5-3 days), then phase E (`cd studies/paper && ./run.sh`). Sections 1-5 are the per-study details.
