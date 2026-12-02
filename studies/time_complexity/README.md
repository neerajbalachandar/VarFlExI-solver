# Time complexity (paper Sec. 4.2 / 5.1, Table 6)

Timed coupled runs of the production solver (repository `run.sh`) on the paper
baseline (`../common/baseline`, Table 3), with per-component, per-step costs,
start-up costs, memory and empirical scaling exponents.

```bash
./run.sh                                   # smoke set (~10 min) + analysis
./run.sh --set scaling_nspan --set scaling_pps --cpu-list 2-5
./run.sh --set all --resume                # everything (see wall times below)
./run.sh --analyse-only                    # figures/ + tables/ from results/
python benchmark.py --list                 # sets, repeats, warm-up
```

`run.sh` sources `../common/env.sh`, runs `benchmark.py` (options are passed
through) and then `analysis/time_complexity_analysis.py` (the notebook
`analysis/time_complexity_analysis.ipynb` is the same code).

## Protocol (what a reviewer can check)

* **Fixed threads.** Every run sets OMP/OpenBLAS/MKL/VECLIB/NUMEXPR/Julia threads
  to `--threads` (default 1, i.e. serial FMM, serial FEniCS/MUMPS); `--cpu-list`
  pins the three processes with `taskset`. Threads, CPU list, CPU model, Julia
  version and the load average before/after each run are stored in
  `benchmark_metadata.yaml` and `benchmark_runs.csv`; the analysis warns when a
  run started on a busy machine.
* **Repeats.** 3 per case (1 for the long `particle_growth` run, whose result is
  thousands of per-step points). Tables give the mean and the 95 % t-interval
  over repeats; fits use every repeat.
* **Warm-up excluded, start-up reported.** Steps `<= warmup_steps` (Julia JIT
  compilation of the first steps; 5-20 depending on the set) and the last step
  (no structure-to-fluid transfer) are excluded. Start-up is reported
  separately: `t_launch_to_first_step_s` (Julia package loading/compilation,
  FEniCS mesh/space setup, transfer-operator setup), the CRM/RBF operator setup
  times (`coupling_run_metadata.json`) and `t_warmup_steps_s`.
* **Disjoint components** of one coupled step (they sum to the coupler step wall
  time; columns of `coupling/coupling_history.csv`):

  | component | column | contents |
  |---|---|---|
  | fluid advance | `fluid_advance_between_callbacks_time` | FLOWUnsteady step: geometry hook, VLM solve, shedding, rVPM/FMM advance |
  | force extraction | `fluid_step_time` | VPM velocity at the control points, Kutta-Joukowski forces, payload |
  | solid Newton solve | `solid_solve_time` | generalized-alpha Newton (force_ramp_iters = 1 in the baseline) |
  | force transfer F->S | `force_transfer_apply_time` | CRM/RBF fluid -> plate |
  | geometry transfer S->F | `geometry_transfer_apply_time` | plate -> LE/TE stations |
  | solid output | `solid_io_time` | XDMF/PVD of the plate (every step) |
  | solid post-processing | `solid_step_time` - the four above | strain/stress projections, energies |
  | coupler / sockets | step wall - fluid advance - force extraction - `solid_step_time` | JSON exchange, coupler processing |

  The coupler's stage timers (`wait_for_*`, `server_*`) are kept as
  `mean_wait_*` columns. The VLM solve is not timed separately from the rVPM
  advance (no timer inside FLOWUnsteady's step; see "Solver change needed").
* **No output during timed steps.** `nsteps_save` = 1e6 for every case:
  FLOWUnsteady writes its VTK particle field inside the fluid advance, which
  would add O(N) I/O to the FMM cost. The plate output (every step) is timed
  separately.
* **Memory.** A background thread samples the proportional set size (PSS, from
  `/proc/<pid>/smaps_rollup`; RSS fallback) of the whole process tree every
  0.25 s, independent of solver output (`memory_samples.csv`, with the fluid
  (Julia) and Python shares, step and particle count). FLOWVPM preallocates
  max(4e5, 3 x estimated particles), so the fluid memory measures that capacity.
* **Solid setting.** `force_ramp_iters = 1` (baseline): one Newton load stage per
  step, bisection only on failure; the mean Newton iterations per step are in
  `benchmark_runs.csv`. With the previous 10 stages the solid cost per step was
  ~10x larger.

## Sets (`cases.yaml`)

| set | varies | fixed | steps (warm-up) | repeats | runs |
|---|---|---|---|---|---|
| `smoke` | n_span 20/40 (mesh 10x30); mesh 10x30/14x42 (n_span 20) | pps 1, dt 1e-3 | 30 (5) | 3 | 9 |
| `paper_table6` | published Table 6: dt {0.001, 0.010, 0.050}, N_span {20, 110, 200}, pps {1, 2, 3}, one at a time | Table 3 baseline (50x150, 152,005 DOF) | 100 (20) | 3 | 24 |
| `scaling_nspan` | n_span 20, 40, 80, 160, 320 (comm_nspan = n_span) | mesh 20x60 (24,805 DOF), pps 1 | 100 (20) | 3 | 15 |
| `scaling_solid_mesh` | nx x 3nx, nx = 10, 14, 20, 28, 40, 56, 80, 100 (6,405-604,005 DOF) | n_span 80, pps 1 | 60 (10) | 3 | 24 |
| `scaling_pps` | particles/step 1, 2, 4, 8 | n_span 80, mesh 20x60 | 100 (20) | 3 | 12 |
| `particle_growth` | N_p grows to ~1e5 (161 per step) | n_span 80, pps 1, mesh 20x60 | 600 (20) | 1 | 1 |

Ports: smoke 9401-9403, then one port per set (9411-9415); the cases of a set
run one after another.

**Why short runs.** The scaling quantity is the cost of one step at a known
size. Solid, transfer and VLM costs per step are stationary after the warm-up,
so 60-100 steps give the per-step mean with a standard error far below the
repeat-to-repeat spread. The only drifting cost is the rVPM/FMM advance, which
depends on the instantaneous particle count N_p (~ m(p+1) + p particles shed per
step); it is measured directly against N_p in `particle_growth` and in the
pooled per-step data of every set. A full 5 s run only repeats the same steps
at larger N_p. Caveats stated in the figures/tables: in `scaling_nspan` and
`scaling_pps` N_p grows with n_span and p, so their fluid exponents include the
particle-count growth; dt and p also change the core size sigma = lambda U dt / p
(the FMM is autotuned, `autotune_p/ncrit: true`).

## Estimated wall times (1 thread, idle i5-12400)

Measured on this machine (loaded by other jobs, load average 4-11, so
expect up to ~2x faster when idle): start-up (launch to first coupled step,
mostly Julia package loading/compilation) 35-47 s; fluid advance ~2.3e-4 s
per particle per step at 2e3-2e4 particles (4.9 s/step at 21,000 particles;
local exponent ~0.9-1.4), force extraction ~20 % of that; solid 0.15 s/step at
6,405 DOF, 3-5 s/step at 152,005 DOF (lead's measurement with
force_ramp_iters = 1); peak PSS 1.2-1.4 GB at n_span <= 80.
Calibration run (n_span 80, 10x30, 150 steps, N_p -> 24,000): 10.5 min.

| set | per run | total |
|---|---|---|
| `smoke` | ~1 min | ~10 min (measured: 9 runs in 11 min) |
| `paper_table6` | 6-17 min (solid 3-5 s/step dominates; nspan_200 / pps_3 longest) | ~5-6 h |
| `scaling_nspan` | 2 (n_span 20) ... 17 min (n_span 320) | ~2 h |
| `scaling_solid_mesh` | 0.5 (6k DOF) ... ~25 min (604k DOF, ~15-25 s/step + operator setup) | ~2.5 h |
| `scaling_pps` | 4 (p = 1) ... 18 min (p = 8) | ~2 h |
| `particle_growth` | ~2.5 h (fluid ~28 s/step at the end) | ~2.5 h |
| all | | ~14-15 h |

Extending `particle_growth` to 1000 steps (1.6e5 particles) costs ~6.5 h.

## Outputs

* `results/<set>/<case>_rep<k>/`: `config/`, `run_manifest.yaml` (git commit,
  realised values), `run.log`, `results/` (solver outputs), `memory_samples.csv`,
  `benchmark_metadata.yaml`, `benchmark_run.json`.
* `results/<set>/benchmark_runs.csv` (one row per repeat) and
  `benchmark_summary.csv` (mean / std / 95 % CI per case).
* `figures/`: `tc_components_<set>` (stacked per-component cost per step),
  `tc_scaling_<set>_<size>` (log-log cost vs N_span / DOF / particles per step,
  fitted exponents +- 95 % CI), `tc_fluid_cost_vs_particles` (per-step fluid cost
  vs instantaneous N_p with N log N and N^2 references), `tc_memory`,
  `tc_memory_trace`.
* `tables/`: `tc_exponents.tex` (fitted exponents, CI, R^2), `tc_component_costs.tex`
  (per-case step cost, component shares, start-up, peak memory), CSV versions.

## Solver change needed for a finer fluid split

`fluid_advance_between_callbacks_time` contains the VLM solve, shedding and the
rVPM/FMM advance together. Separating them needs timers inside FLOWUnsteady's
time step (`run_simulation` loop: `solve` vs. `vpm.nextstep`), e.g. through a
pre-/post-solve hook in `fluid/src/kinematic_hook.jl` that records `time_ns()`
and sends `vlm_solve_time` / `vpm_advance_time` in the force payload (coupler:
two more CSV columns). Not done here (fluid/ and coupling/ are outside this study).
