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

# ---- Phase B: long runs, all at the same time (separate terminals / tmux windows; 10 processes)
# B1 Heathcote (P0): stability candidates -> 6T confirmation -> analysis -> paper sets with the fix
#    (HC_FIX=inner5 default: --override fluid.inner_gamma_iterations=5 --override fluid.relaxation=1.0;
#     HC_FIG4=full for the whole 10-point Fig. 4 sweep instead of kG 0.5/0.9/1.3 + 1.82)
cd studies/heathcote_validation
./run.sh all --shard 0/4 --port 9501      # terminal 1
./run.sh all --shard 1/4 --port 9502      # terminal 2
./run.sh all --shard 2/4 --port 9503      # terminal 3
./run.sh all --shard 3/4 --port 9504      # terminal 4
#    (or in stages: ./run.sh stability ...; ./run.sh confirm ...; ./run.sh --analyse-only;
#     check tables/heathcote_stability_candidates.csv; ./run.sh paper ...)
# B2 work conservation (P2): operator verification (9 pairs incl. rbf_p2) + Table 3 coupled `operators` set
cd studies/work_conservation
./run.sh paper --shard 0/2 --port 9601 --balance   # terminal 5
./run.sh paper --shard 1/2 --port 9602 --balance   # terminal 6
# B3 Appendix A (P5): conv_dt, conv_dt_fixed_sigma, conv_nspan, conv_pps, conv_solid_mesh, physical_stiffness
cd studies/parameter_sweeps
./run.sh paper --shard 0/3 --port 9311 --balance   # terminal 7
./run.sh paper --shard 1/3 --port 9312 --balance   # terminal 8
./run.sh paper --shard 2/3 --port 9313 --balance   # terminal 9
./run.sh --analyse-only                   # after all three shards finished
# B4 aeroelastic U-sweep (P1)
cd studies/flutter
./run.sh paper --port 9801                # terminal 10 (8 cases; or --shard 0/2 + 1/2 on 9801/9802)

# ---- Phase C: cost (P3), on an otherwise idle machine, after phase B
cd studies/time_complexity && ./run.sh paper --cpu-list 2-5 && cd ../..   # Table 6, Table 6b, figure (~8-15 h)

# ---- Phase D: every paper figure and table
cd studies/paper && ./run.sh              # executes paper_results.ipynb; see tables/paper_results_report.md
```

`--balance` assigns the cases to shards by estimated cost, longest first, instead of taking every N-th case. It is used by the Heathcote targets internally. All shards of one target must get the same arguments apart from `--shard` and `--port`.

Failed cases do not stop a target (`--keep-going`). Stability candidates and flutter speeds that failed are not rerun on restart (`--skip-failed`): their failure is the result.

The `paper` targets run the study analysis at the end of each shard, so the last shard to finish leaves the complete tables. `./run.sh --analyse-only` in any study recomputes them from `results/`.

The work-conservation and finite-rotation `paper` targets re-run the operator verification and the gate analysis; both are cheap.

**Wall time** (single thread per process; estimates from the smoke and calibration runs):

| run | cases | single process | as sharded above |
|---|---|---|---|
| A: MMS `paper` | 4 studies, coupled r = 8 x 4 variants | ~4-5 h | – |
| A: MMS `finite` (only the finite-rotation parts) | plate spatial + temporal, coupled two_way_finite r = 1-8 | ~1.5-2 h | – |
| A: finite rotations `paper` | 6 | ~1 h | – |
| B1: Heathcote `stability` | 20 | ~27 h | ~7 h |
| B1: Heathcote `stability_confirm` | 2 | ~12 h | ~6 h |
| B1: Heathcote `fig3_kg182` | 2 | ~36 h | – |
| B1: Heathcote `resolution` | 3 | ~120 h (the fine level alone is ~105 h) | – |
| B1: Heathcote `ramp` | 3 | ~40 h | – |
| B1: Heathcote `sphere_sensitivity` | 1 | ~8 h | – |
| B1: Heathcote reduced Fig. 4 | 6 | ~270 h | – |
| B1: Heathcote total (stability + confirm + paper sets) | – | ~500 h | ~5.5 days (balanced: ~117 h of paper sets per shard) |
| B2: work conservation `operators` | 9 | ~100 h (10-15 h per case) | ~2-2.5 days |
| B3: `conv_*` + `physical_stiffness` | 18 | ~140 h | ~2 days |
| B4: flutter `u_sweep` | 8 | ~5-15 h | – |
| C: time complexity | – | ~8-15 h | – |
| D: paper notebook | – | ~2 min | – |

- The Heathcote paper-set times are the README figures at 0.7 ms per particle; the inner Gamma iteration adds a few per cent.
- The Heathcote paper sets start only after the shard's stability/confirm runs. The check of the fix's result is advisory: a warning is printed if `inner5_r1.0` has not passed in `tables/heathcote_stability_candidates.csv`.

**Decisions that change what is run** (defaults in brackets):

- Heathcote fluid fix [`HC_FIX=inner5`].
- Fig. 4 extent [`HC_FIG4=reduced`].
- Heathcote plate properties: approximate presets, see the heathcote README.
- Production transfer operator: decided from B2.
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
./run.sh operator                          # offline verification, all operators x geometry maps x mesh families (~15 min)
./run.sh coupled --set smoke --resume      # 8 operator pairs, small case (~25 min)
./run.sh coupled --set operators --resume  # 8 coupled runs at the Table 3 discretisation, 1.5 s each (~2 h each, ~16 h; shard with --shard/--port)
./run.sh --analyse-only                    # tables/wc_table1..4_*.tex (figures only with VARFLEXI_DIAGNOSTICS=1)
cd ../..
```
Paper material:
* `tex/work_conservation_section.tex`: the section (definitions, metrics, results, geometry transfer).
* `tex/appendix_interface_work.tex`: the full derivation.
* `tables/wc_table1_conservation.tex`, `wc_table2_refinement.tex`, `wc_table3_coupled.tex`, `wc_table4_consistency.tex`.

`wc_table3_coupled.tex` is labelled SMOKE until the `operators` set has completed.

### 1b. Finite-rotation plate (TODO §2; feature switch, production default stays `rotation_model: small`)
```bash
cd studies/finite_rotations
./run.sh tests                              # rotation utilities: exp/log maps, series branch, UFL derivatives (~10 s)
./run.sh verify all                         # patch, objectivity, rollup, cantilever, mms_spatial, mms_temporal, newton (~10 min)
./run.sh coupled --set coupled_smoke --resume      # small vs finite, line_mccrm + trace (~10 min)
./run.sh coupled --set coupled_flexible --resume   # E = 3e7, larger deflection (~20 min)
./run.sh --analyse-only                     # tables/finite_rotation_gate.{md,tex,csv} (figures only with VARFLEXI_DIAGNOSTICS=1)
cd ../work_conservation && ./run.sh operator && ./run.sh --analyse-only   # finite modes frot_x/y/z, f_roll in Table 1 metrics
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

**3a. First resolve the known fluid instability (required).** With the current
Heathcote baseline every coupled run above ~2 periods blew up (README, "Known
issue": a span-smooth period-2 oscillation of the bound circulation on the
upstroke when the plunge velocity reaches 0.3-1.0 U; worse at smaller dt).
Run the 16 candidate cases (8 settings × 2 repeats, ~1-2 h each on 4 shards):
```bash
cd studies/heathcote_validation
./run.sh --set stability --shard 0/4 --port 9601 --resume   # and shards 1/4, 2/4, 3/4 on ports 9602-9604
./run.sh --list | sed -n '/stability/,$p'                     # case names
grep -H '^status:' results/stability/*/run_manifest.yaml                        # completed / failed per case
```
Pass = both repeats complete 4T. Take the least-filtering passing setting,
confirm it at 6T (3T ramp) twice, write it into `baseline/` and report it as a
modelling parameter (README explains how to judge the runs and the phase cost of
Γ relaxation: 1.3° at r = 0.7, 3.1° at r = 0.5 at kG 1.82).

**3b. Then the validation sets:**
```bash
cd studies/heathcote_validation
./run.sh --set fig3_kg182 --resume                 # Fig. 3, both plates at kG = 1.82
./run.sh --set resolution --resume                 # numerical-uncertainty bars (GCI) for Fig. 3
./run.sh --set ramp --resume                       # ramp independence (answers the TODO in Sec. 5)
./run.sh --set fig4_kg_sweep --shard 0/4 --port 9501 --resume   # Fig. 4 + phase lag vs Heathcote Fig. 5(b); 4 shards
./run.sh --set legacy_properties --resume          # optional: why the published E values cannot be used
./run.sh --analyse-only
cd ../..
```
See `studies/heathcote_validation/README.md` for the plate properties (an open
decision) and the cost of each set.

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
Use section P above: phase A (verification, ~3-4 h), then phase B in 10 parallel processes (Heathcote
`all` x 4, work conservation x 2, Appendix A x 3, flutter x 1; ~5-6 days, bounded by the Heathcote
`resolution` fine level and kG 0.5), then phase C (time complexity, idle machine), then phase D
(`cd studies/paper && ./run.sh`). Sections 1-5 are the per-study details.
