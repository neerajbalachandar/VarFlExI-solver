# The studies behind the paper: what each one does, why, and how to run it

This file explains every study folder in plain words. For the exact commands in run order see the end
of this file (and `COMMANDS.md` for more options); for the technical details see each folder's
`README.md`.

## Words used throughout

| word | meaning |
|---|---|
| **case** | one coupled simulation (fluid + plate + coupler) with one set of parameters |
| **set** | a named group of cases in a study's `cases.yaml` (e.g. `fig4_kg_sweep`) |
| **run.sh** | the script in each folder; `./run.sh paper` runs everything that study needs for the paper, then its analysis |
| **shard** (`--shard I/N`) | one slice of a study's case list. `--shard 0/4` ... `--shard 3/4` split the list into 4 slices; start each slice in its own terminal and 4 cases run at the same time |
| **`--balance`** | spread the long cases evenly over the slices (longest first), so all slices finish at about the same time |
| **port** (`--port P`) | each running case connects its three programs over a local network port; slices running at the same time need different port numbers |
| **`--resume`** | skip cases that already finished; every paper target uses it, so an interrupted command can simply be started again |
| **analysis** | turns the raw results into figures (`figures/`) and LaTeX tables (`tables/`); runs at the end of `./run.sh paper`, or alone with `./run.sh --analyse-only` |
| **smoke test** | a very short run that only checks that a pipeline works; never a paper result |

`studies/paper/run.sh` collects the figures and tables of all studies into `studies/paper/figures` and
`studies/paper/tables` and writes `tables/paper_results_report.md` (what is written, what is still missing).

---

## 1. `mms/`: method of manufactured solutions (code verification) — DONE, one run added

**Question.** Does the code solve its equations correctly, i.e. does the error shrink at the
theoretically expected rate when the mesh and time step are refined?

**How.** An exact solution is invented ("manufactured"), the matching source terms are added to the
equations, and the computed answer is compared with the exact one on finer and finer grids. Checked
separately: the time integrator, the plate (space and time), the force/displacement transfer operators,
the vortex-particle fluid (space and time), and the full coupled problem (r = 1, 2, 4, 8), plus a
negative control that must fail (surface velocity left out) and the finite-rotation plate.

**Transfer operator.** The offline transfer MMS shows MC-CRM (`mc_crm`, the former production load
transfer) losing its order at the finest level (2.6, 2.4, -1.3: FAIL), while the consistent line load
`line_mccrm` keeps order 2 (PASS). `line_mccrm` (loads) + CRM (geometry) is therefore the production
transfer of every study (common and Heathcote baselines, December 2026). The coupled MMS above ran with
plain CRM; `./run.sh coupled_line` repeats the coupled two_way and prescribed_structure variants with
`line_mccrm` (results/line_mccrm/, ~1.5 h).

**Paper.** Table 7 (observed orders), Fig. 5, Fig. 5b (finite rotations), Tables 9 and 11.

**Status.** Done and passing, except the `line_mccrm` coupled run (started 2026-12-08). One note for
the text: in the coupled two-way case the plate w and theta_y errors at the final time drop to order 0.5
on the finest pair; quote the least-squares or max-over-time orders (both pass).

## 2. `finite_rotations/`: large-rotation plate check — DONE

**Question.** Does the geometrically exact plate (`rotation_model: finite`) behave correctly for
large rotations, and does the default small-rotation plate stay valid in the paper's cases?

**How.** Standalone checks (cantilever, rigid-rotation objectivity, energy, Newton convergence,
roll-up) and coupled runs with both plate models up to 0.75 rad tip rotation.

**Paper.** Finite-rotation gate table (12/12 pass).

**Command.** none left.

## 3. `work_conservation/`: energy exchanged at the fluid-plate interface

**Question.** The loads are sent to the plate with one operator and the plate shape is sent back with
a different one. Is the work done by the fluid equal to the work received by the plate, and if not,
how big is the difference and does it vanish with refinement?

**How.** (a) `operator`: an offline check of each transfer operator, no fluid run — DONE.
(b) `operators`: 3 coupled runs at the paper discretisation (n_span 80, 50x150 plate, dt 1 ms), 0.5 s =
500 steps each: CRM/CRM, RBF/RBF and line MC-CRM/CRM (production). The defect settles within ~300 steps.

**Paper.** Operator conservation, work defect under refinement and force-transfer consistency
(`wc_operator_conservation`, `wc_work_defect_refinement`, `wc_force_transfer_consistency`): done.
Coupled energy balance (`wc_coupled_energy_balance`): provisional. It is reproduced from the archived
2026-12-08/09 runs (revision 708ee1cd); rerun at the current revision before submission. Only these
three pairs are in the study.

**Run time.** ~2 h per case, 3 in parallel.

## 4. `parameter_sweeps/`: convergence of the coupled solution (Appendix A)

**Question.** How much does the coupled answer (mean lift and drag, mean tip deflection, first
frequency) change with the time step, the number of spanwise wing stations, the particles released per
step and the plate mesh, and what is the resulting numerical uncertainty (GCI)?

**How.** The clamped flexible wing of paper Table 3 started impulsively in air (8 m/s), 1 s. One
quantity is refined per set; all others stay at Table 3 (dt 1 ms, 80 stations, 1 particle per step,
50x150 plate), and every set reuses that shared case:

| set | values (r = 2) |
|---|---|
| `conv_dt` | dt 4, 2, 1, 0.5 ms |
| `conv_nspan` | 20, 40, 80, 160 stations |
| `conv_pps` | 1, 2, 4 particles per step |
| `conv_solid_mesh` | 13x38, 25x75, 50x150, 100x300 |

Wake particles more than ~3 spans behind the wing are removed (run.sh, `SPHERE_FACTOR`).

**Paper.** Table 8 (levels, done), Table A1 and Fig. A1 — NOT RUN.

**Run time.** ~45 h single process, ~16 h on 3 slices.

## 5. `flutter/`: aeroelastic instability

**Question.** Does the coupled solver capture an aeroelastic instability, and at the speed an
independent linear analysis predicts?

**How.** (a) linear p-k analysis of a softened Table 3 plate — DONE (divergence at about 19.8 m/s,
flutter at about 58 m/s). (b) the same plate in the coupled solver at U = 8 ... 40 m/s (8 cases). Run
once with MC-CRM (stable 8-16 m/s, unstable 20-24, solver failure 28-40); to be RE-RUN with the
production line_mccrm transfer. No extra wake removal (low reduced frequency, the far wake matters).

**Paper.** Flutter table and figure.

**Run time.** about 8 h single process, ~4 h on 2 slices.

## 6. `time_complexity/`: computational cost — ON HOLD (run only when asked)

**Question.** How does the run time grow with the number of wing stations, particles and plate
elements, and which part of the solver costs most?

**How.** Timed runs (3 repeats each) of the paper case and of scaling sets, pinned to fixed CPU cores.
Reported: Table 6 = measured wall-clock time per coupled step split into fluid / plate solve /
transfers / communication; Table 6b = fitted exponents (cost proportional to size^a, 95 % interval).
Timing is only meaningful on an otherwise idle machine, so this runs alone, after validation.

**Run time.** about 10-15 h, machine otherwise idle.

## 7. `heathcote_validation/`: comparison with the experiment — NOT RUN (ready)

**Question.** Does the coupled solver reproduce the measured response of the heaving flexible plates
of Heathcote, Wang & Gursul (2008), "Effect of spanwise flexibility on flapping wing propulsion"?

**How.** A rectangular plate (chord 0.1 m, span 0.3 m) in water at 0.3 m/s is heaved at its root
(amplitude 0.175 chord; root w prescribed, root rotations clamped) at reduced frequency k_G. Two plates
(the highly flexible plate of the paper is not used):

| plate | model | E |
|---|---|---|
| flexible (PDMS + 1 mm steel sheet) | 1 mm plate | 200 GPa (steel; a fit to the measured amplitude/phase gives 195 GPa) |
| inflexible (nylon + two 8 mm steel rods) | 3.53 mm plate | 1.85e10 Pa, calibrated on the measured response (the rods alone would be 11x too stiff) |

Cases (22):

| set | cases | paper |
|---|---|---|
| `fig3_kg182` | 2: both plates at k_G 1.82 | Fig. 3: s/a_root vs t/T over two cycles (Heathcote Fig. 4) |
| `fig4_kg_sweep` | 18: k_G 0.3, 0.5, ..., 1.9 for each plate | Fig. 4: a_tip/a_root vs k_G (Heathcote Fig. 5a); phase lag vs k_G (Fig. 5b) |
| `resolution` | 2: flexible plate at k_G 1.82, half and double stations + plate mesh | error bar (GCI) of the k_G 1.82 result |

Each case: a 1-period start-up ramp (root starts from rest), then settling periods (at least one and
at least 2.5 s, so the plate transient and the start-up wake have gone), then the periods that are
plotted and fitted (2 at k_G 1.82, 1 in the sweep). The analysis compares the last period with the one
before it to show the response is periodic. 772-2095 steps per case (dt 5 ms).

**Fluid stability fix.** `vpm_relaxation: pedrizzetti` (README "Fluid stability").

**Run time.** ~55 h single process, ~9 h on 6 slices (longest case k_G 0.3, ~7 h).

---

## 8. `paper/`: collect everything

Not a study: `./run.sh` gathers all figures and tables and lists what is still missing in
`tables/paper_results_report.md`. Run it at the end (about 2 minutes).

---

## Remaining runs, in order (validation last; time complexity only when asked)

```bash
cd ~/FLOWUnsteady/VarFLEXI-rVPM-Fenics/studies && source common/env.sh

# 1. work conservation, 3 cases in parallel (~2 h)
(cd work_conservation && SKIP_OPV=1 ./run.sh paper --only crm_crm        --port 9601)
(cd work_conservation && SKIP_OPV=1 ./run.sh paper --only rbf_rbf        --port 9602)
(cd work_conservation && SKIP_OPV=1 ./run.sh paper --only line_mccrm_crm --port 9603)

# 2. flutter U-sweep with line_mccrm (old MC-CRM results removed first; ~4 h on 2 slices)
(cd flutter && ./run.sh paper --shard 0/2 --port 9801)
(cd flutter && ./run.sh paper --shard 1/2 --port 9802)

# 3. Appendix A sweeps (~16 h on 3 slices), then their analysis
(cd parameter_sweeps && ./run.sh paper --shard 0/3 --port 9311 --balance)
(cd parameter_sweeps && ./run.sh paper --shard 1/3 --port 9312 --balance)
(cd parameter_sweeps && ./run.sh paper --shard 2/3 --port 9313 --balance)
(cd parameter_sweeps && ./run.sh --analyse-only)

# 4. Heathcote validation, 22 cases (~9 h on 6 slices), then its analysis
(cd heathcote_validation && ./run.sh paper --shard 0/6 --port 9501 --balance)
(cd heathcote_validation && ./run.sh paper --shard 1/6 --port 9502 --balance)
(cd heathcote_validation && ./run.sh paper --shard 2/6 --port 9503 --balance)
(cd heathcote_validation && ./run.sh paper --shard 3/6 --port 9504 --balance)
(cd heathcote_validation && ./run.sh paper --shard 4/6 --port 9505 --balance)
(cd heathcote_validation && ./run.sh paper --shard 5/6 --port 9506 --balance)
(cd heathcote_validation && ./run.sh --analyse-only)

# 5. all paper figures and tables (~2 min)
(cd paper && ./run.sh)

# later, only when asked: time complexity, nothing else running (~10-15 h)
# (cd time_complexity && ./run.sh paper --cpu-list 2-5)
```
