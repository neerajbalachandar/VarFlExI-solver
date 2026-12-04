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
Smoke figures are watermarked or written to `figures/smoke/` and are **not results**.
```bash
cd studies/mms                  && ./run.sh selftest && ./run.sh scalar        && cd ../..
cd studies/work_conservation    && ./run.sh all                                && cd ../..   # operator + smoke + analysis
cd studies/time_complexity      && ./run.sh                                    && cd ../..   # default = smoke
cd studies/parameter_sweeps     && ./run.sh --set smoke && ./run.sh --analyse-only --sets smoke && cd ../..
cd studies/heathcote_validation && ./run.sh --set smoke && ./run.sh --analyse-only && cd ../..
```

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
./run.sh --analyse-only                    # figures/ (a)-(e), tables/wc_table1..4_*.tex
cd ../..
```
Paper material:
* `tex/work_conservation_section.tex`: the section (definitions, metrics, results, geometry transfer).
* `tex/appendix_interface_work.tex`: the full derivation.
* `tables/wc_table1_conservation.tex`, `wc_table2_refinement.tex`, `wc_table3_coupled.tex`, `wc_table4_consistency.tex`.
* `figures/`.

`wc_table3_coupled.tex` is labelled SMOKE until the `operators` set has completed.

### 1b. Finite-rotation plate (TODO §2; feature switch, production default stays `rotation_model: small`)
```bash
cd studies/finite_rotations
./run.sh tests                              # rotation utilities: exp/log maps, series branch, UFL derivatives (~10 s)
./run.sh verify all                         # patch, objectivity, rollup, cantilever, mms_spatial, mms_temporal, newton (~10 min)
./run.sh coupled --set coupled_smoke --resume      # small vs finite, line_mccrm + trace (~10 min)
./run.sh coupled --set coupled_flexible --resume   # E = 3e7, larger deflection (~20 min)
./run.sh --analyse-only                     # figures/finite_rotation_*.pdf, tables/finite_rotation_gate.{md,tex,csv}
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
./run.sh all                                        # selftest, scalar, structural, transfer, vpm, coupled (two_way r = 1,2,4,8; other variants r = 1,2,4)
./run.sh coupled --levels 1,2,4,8 --variants two_way   # rerun only the two-way coupled levels
./run.sh --analyse-only                             # figures/fig5_mms.pdf (+ fig5a-d), tables/table7..12_*.tex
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
1. Step 0 (smoke tests) — 30 min.
2. MMS (step 4) and the offline work-conservation proof (step 1, `operator`) — ~1 h. These verify the code before any physics result is used.
3. Time complexity (step 2) overnight on an idle machine — ~15 h.
4. Then, in parallel shards: Heathcote `fig3_kg182` + `resolution` + `ramp`, work-conservation `operators`, and the `conv_*` sweeps.
5. Heathcote `fig4_kg_sweep` last (the longest set).
6. `--analyse-only` in each folder; copy `figures/*.pdf` and `tables/*.tex` into the manuscript.
