# verification/resolution/: what it is, whether it runs, what is wrong

**Bottom line:** this folder is meant to be a parameter-sensitivity / mesh-independence study for the production coupled solver. It is not MMS: there is no exact solution, and every error is measured against the finest run that finished. Right now none of its three tools runs end-to-end on the current config. Even if they ran, the study has design faults, so its results would not support a convergence claim. No file was edited. All test runs used a scratch copy of the folder.

## 1. What it implements

Four tracked files. Nothing in the repo (README, scripts, notebooks, `run.sh`) calls them, so the folder is orphaned. Its git history is commits 27dedfcf, c5a4d106 and 1a3f507b.

**`analyze.py`** has two subcommands:
- **`audit`** (`calculate_scales`, lines 46-126) reads `config/{fluid,solid,coupling}_params.yaml`. It derives the length and time scales that matter when there is no Eulerian fluid grid:
  - dt = total_time / n_steps
  - structural element sizes h_s = chord/nx and span/ny
  - VLM span pitch = span/n_span; coupling pitch = span/comm_nspan
  - particle release spacing h_p = U·dt/pps and initial core σ = λ_vpm·U·dt/pps. This σ matches the solver (`fluid/src/setup.jl:23`).
  - Re, two advective/diffusive ratios C_p and Fo_p, the gust period
  - a cantilever-strip estimate of the first bending frequency, ω₁ = 1.875²·√(D/ρh)/L²
  - the generalized-alpha γ and β, and FLOWVLM/FLOWVPM versions parsed from a hard-coded `/home/dysco/FLOWUnsteady/Manifest.toml`

  It writes `results/current_scales.{json,csv}`, `RESOLUTION_ANALYSIS.md` (a long hard-coded narrative) and `resolution_scales.png` (a bar chart of the length scales).
- **`plan --study {structural,panels,particles,time,transfer,fmm} [--execute]`** (lines 222-306) writes one modified config set per case under `runs/<study>/<tag>/config/`, plus `runs/<study>/manifest.{csv,json}` with a SHA-256 of each case's configs. With `--execute` it runs `run.sh` for each case in turn, using `VARFLEXI_CONFIG_DIR`. Results go to `results/resolution_<study>/<tag>/`.

  | Study | What changes | Levels |
  |---|---|---|
  | time | n_steps ×{4, 2, 1, ½, ⅕, 1/10, 1/20}, with pps divided by the same factor | 7 |
  | structural | nx and ny ×{½, 1, 2} | 3 |
  | panels | fluid n_span ×{½, 1, 2} | 3 |
  | transfer | coupling comm_nspan ×{½, 1, 2} | 3 |
  | particles | pps ×{½, 1, 2} | 3 |
  | fmm | relative and absolute FMM tolerance ∈ {1e-2, 1e-3, 1e-4} | 3 |

**`collect.py --study X`** reads the manifest and each case's `solid/solid_v18_diagnostics.csv` and `fluid/<study>_<tag>_coupling_diagnostics.csv`.
- Per case: final and max tip displacement, the time integral of lift, runtime, and the max transfer and work errors.
- It takes the finest finished case as the reference. For every case it computes a relative L2-in-time error of the u_tip(t) and lift(t) histories (both interpolated onto a common time grid).
- It writes `convergence_results.{csv,json,png}`: a log-log plot of error against h or dt.

**`modal_analysis.py`** builds the production `SolidDomain` and `ReissnerMindlinModel`, assembles K (or the nonlinear tangent at an imposed sin⁴·sin⁴ deflection) and M, and solves the generalized eigenproblem with SLEPc. It writes `results/plate_modes.csv`. Its purpose is to replace the beam estimate with real FEM frequencies, but nothing reads its output.

**Intended objective:** show that tip displacement and lift do not depend on dt, plate mesh, VLM stations, coupling stations, particle resolution and FMM tolerance, and pick a sound baseline resolution. That is solution verification (discretisation-error estimation) for the production FSI case. MMS is code verification and is a different thing.

## 2. Does it run? No

| Command (fenics-env python) | Result |
|---|---|
| `analyze.py --help` | Works |
| `analyze.py audit` | **Crashes** at line 147: `TypeError: unsupported format string passed to NoneType.__format__`. Cause: `freestream_frequency_hz: 0.0` gives `gust_period_s = None` (line 61), which is then formatted with `:.6g` (line 169). The JSON and CSV are written first; the `.md` and `.png` never are. |
| `analyze.py plan --study <all 6>` | Writes the configs and manifests |
| `collect.py --study time` with synthetic outputs | Runs. `work_relative_error_max` is NaN for every case (finding 4). The reference case gets error 0.0. |
| `collect.py --study transfer` with synthetic outputs | **Crashes**: `KeyError: 'h_c_span_m'` at line 101 (finding 3) |
| `modal_analysis.py --nx 4 --ny 16` | **Crashes** at line 69: `SLEPcEigenSolver(K, M)` refuses plain `dolfin.Matrix`. It needs `PETScMatrix` (`assemble(..., tensor=PETScMatrix())`). |
| Scratch copy with only the PETSc fix | **Still fails**: "No finite positive structural modes converged" (0 converged) on both the 4×16 and production 15×80 meshes. Cause: the "smallest real" spectrum without shift-and-invert, on a singular M and a K whose bcs are applied to rows only (finding 9). |
| Scratch: symmetric bcs + shift-and-invert at target 0 | Converges. Production mesh, linear tangent: f = **1.515, 9.47, 12.03, 26.6, 37.2, 52.4 Hz** |

The beam estimate in `audit` is 1.576 Hz (period 0.635 s), so it is 4% above the FEM first mode. Mode 6 at 52 Hz gets only about 7.6 steps per period at dt = 2.5 ms. The "20 steps per shortest period" rule at line 181 looks only at the beam fundamental.

On `--execute`: the panels and transfer coarse/fine cases fail at fluid start-up (finding 1). The time study runs, but it does not hold what it claims to hold fixed (finding 2).

## 3. Errors, with evidence

1. **The panels and transfer studies cannot run: 4 of their 6 cases abort at start-up.**
   - The fluid takes its coupling station count from its own `n_span` (`fluid/src/FluidConfig.jl:174-178`).
   - The solid takes `comm_nspan` from the coupling config (`solid/structural_solver.py:161-172`) and sends it in the init message (line 515).
   - The fluid aborts if the two differ: `fluid/src/setup.jl:408-413`, "Spanwise mismatch at init".
   - `mutate_study` changes only one of them (`analyze.py:227-231`). The generated configs show panels with n_span 40/160 and comm_nspan 80; transfer with n_span 80 and comm_nspan 40/160.
   - VLM stations and coupling stations are one parameter in this code. `scripts/run_case.py:142-147` already keeps them in sync, so `scripts/solver/dy_fluid.py` works. The text at `analyze.py:189` and `:196`, which presents these as independent sweeps, is wrong.

2. **The time study changes particle resolution along with dt, despite saying it does not.**
   - `analyze.py:236` sets `pps = max(1, round(3/multiplier))`. For dt_quarter that gives 1 and for dt_half 2.
   - So h_p = 0.009375 m and σ = 0.01992 m in those two cases, against 0.0125 m and 0.02656 m in the other five (checked in the manifest).
   - The finest case, dt_quarter, is the reference. Every time error therefore includes a 25% change in particle spacing and core size.
   - The report at line 196 says integer factors are exact and "the manifest verifies this". Nothing checks it.
   - The wake-removal strength threshold `rmv_strength ∝ dt/pps` (`setup.jl:191`) also moves between cases, and the manifest does not record it.

3. **`collect.py` crashes for the transfer study.** The manifest written at `analyze.py:275-289` has no `h_c_span_m` or `comm_nspan` field. `collect.py:101` and the plot x-axis key at line 132 both read it, so the result is `KeyError` (reproduced).

4. **The work-conservation metric is always NaN.**
   - `collect.py:90` reads column `work_rel_error`. The solid CSV header (`structural_solver.py:1246-1247`) names it `incremental_work_relative_error`.
   - `row.get(column, "")` hides the missing column, so `work_relative_error_max` is NaN for every case with no warning (reproduced).

5. **The fluid lift history is labelled one step late.**
   - FLOWUnsteady calls the runtime function for i = 0..nsteps, and the first call is at T = 0.
   - The callback counts steps from 1 (`runtime_callback.jl:228`), and the CSV writes `time = step*dt` (`execute.jl:85`).
   - Existing output confirms it. `verification/mms/results/pipeline/coupled_smoke`: payload step 1 has `fluid_time_s = 0.0`, but `coupling_diagnostics.csv` row 1 says `time = 0.01`. The solid row 1 also says 0.01, but that is the real post-step time.
   - Effect: in `collect.py:112` each case's lift curve is shifted by its own dt. The difference from the reference picks up a spurious term of about (dt − dt_ref)·dL/dt, which is first order. Any observed time order for lift would be capped near 1.
   - This bug is in the fluid core, so it also affects any other script that lines fluid lift up against solid u_tip by time.

6. **No order of convergence is ever computed, and the metric cannot give one cleanly.**
   - `collect.py` only reports error against the finest finished case. There is no observed order p, no Richardson extrapolation, no GCI and no check that the levels are in the asymptotic range.
   - With r = 2 and the finest grid as "truth", the error is C·h^p·(1 − r⁻ᵖ…), which biases the slope. Three-level studies leave only two non-zero points.
   - The title says "estimated discretization difference" (line 141). It is a difference from the reference, not an error estimate.

7. **The plot and status labels make results look better than they are.**
   - The reference case has error 0. It is plotted at `max(0, 1e-16)` (`collect.py:139`), which stretches the log axis by about 12 decades and squashes the real points.
   - `comparison_status = "PASS"` (line 120) only means the calculation ran. No tolerance is checked.
   - When the reference norm is below 1e-14, the absolute-L2 fallback (line 49) goes on the same "relative error" axis with no marking.

8. **`collect.py` can accept failed or stale runs.**
   - `status = "COMPLETE"` needs only non-empty CSVs (line 81). It ignores the manifest `execution`/`returncode`, does not check the row count against `n_steps`, and does not gate on `config_snapshot_status` (line 75).
   - That status hashes the *plan-side* configs, not the snapshot `run.sh` writes into `results_root/config/`.
   - The fluid CSV is written only after a run finishes (`execute.jl:64`). So a case that fails at init (for example the panels/transfer cases in finding 1) leaves any older CSV in place, and that CSV is collected as COMPLETE.
   - With `--execute`, the manifest is written only after the whole study finishes (`analyze.py:299-305`). An interrupted study has no manifest, so `collect` refuses to run.

9. **`modal_analysis.py` eigen-setup is wrong.** Besides the Matrix type (lines 59/69):
   - `bc.apply(K)` (line 66) zeroes only rows, so K is not symmetric while the problem type is `gen_hermitian` (line 70).
   - "smallest real" without a spectral transform (line 71) does not converge: 0 eigenpairs in testing.
   - Non-positive or failed modes are dropped silently (line 78).
   - The `--transverse-amplitude` option takes a tangent about a sin⁴(πy/L) shape. That shape is zero at the tip and is not an equilibrium state, so the "nonlinear-tangent frequencies" have no physical meaning. Lx is also assumed to be root_chord with x starting at 0.
   - Modes are not classified as bending, torsion or in-plane.

10. **The audit narrative is stale or wrong for the current config.** All of this is hard-coded text in `analyze.py:147-205`.
    - It says core spreading with β = 1.5 is active (lines 104, 124, 177-179). The config has `viscous_scheme: none`, so the solver uses `vpm.Inviscid()` (`setup.jl:238-241`). When core spreading is on, β defaults to 1.0 through `VARFLEXI_CORE_SPREADING_BETA` (`setup.jl:234`). nu, Fo_p and Fo_σ therefore play no role in the wake.
    - Wake `strength_factors` and `core_radius_factors` both read the missing keys `min_factor`/`max_factor` (lines 123-124), so they come out `[None, None]`. The real keys are `strength_min_factor` and `sigma_min_factor` (`FluidConfig.jl:157-160`).
    - "The spectral-radius convention is not specified" (line 192) is out of date: the config has `alpha_inf: 0.9`. The γ and β values it computes do match `solid/utils/generalized_alpha_coefficients.py`.
    - "The active environment lacks `dolfin`" (line 202) is false; fenics-env has it.
    - It points to `verification/mms/fluid_components.jl` (line 179), which does not exist.
    - `C_p = U·dt/h_p` always equals pps, by definition.
    - `"subiterations": 1` is hard-coded (line 120).
    - The Manifest path is an absolute path to one machine (line 68).

11. **Smaller problems**
    - The structural coarse level uses `round(7.5) = 8` (Python rounds half to even), so nx goes 8→15→30, a non-uniform ratio. Only `h_s_span` is used on the x-axis.
    - The fmm study sets relative and absolute tolerance to the same number, mixing a dimensionless and a dimensional tolerance.
    - `runtime_s` adds solid solve and fluid step times but leaves out transfer and IO, and becomes NaN if any entry is NaN.
    - `--execute` uses `capture_output=True` with no timeout, so a multi-hour log sits in memory.

12. **Repo-wide note, for the main audit.** `lift = ΣF_z` and `drag = −ΣF_x` (`runtime_callback.jl:318-319`) are body-axis forces, while the freestream is at α = 5° (`freestream.jl:9`). Wind-axis lift would be F_z·cos α − F_x·sin α. Time and resolution comparisons are unaffected, but anything labelled lift or C_L against experiment is affected.

## 4. What a sound version needs

1. **Fix the plumbing.**
   - Handle `gust_period_s = None` in the audit text.
   - Add `h_c_span_m`/`comm_nspan` to the manifest.
   - Read `incremental_work_relative_error`.
   - Fix `modal_analysis`: `PETScMatrix`, symmetric bcs via `assemble_system` or bc on rows and columns of both matrices, and shift-and-invert at target 0. Check it against the scratch result f₁ ≈ 1.515 Hz.
2. **Make each study change one thing.**
   - Merge panels and transfer into one "span stations" study that sets n_span = comm_nspan, as `run_case.py` does.
   - Use refinement factors that keep h_p and σ exactly fixed in the time study: pps a multiple of 4, or move the time study to dt factors that divide the pps.
   - Assert this in the manifest rather than just writing it in the report.
   - Keep σ/h_p fixed in the particle study. It already is, through λ.
3. **Correct the time labels.**
   - Label the fluid rows with the actual callback time T, or drop the T = 0 row.
   - Compare at matching discrete times rather than by interpolating across different grids.
4. **Report a real convergence result.**
   - Use at least 3, better 4, levels with a constant ratio r.
   - Compute the observed order p = ln((f₃−f₂)/(f₂−f₁))/ln r, Richardson-extrapolated values and GCI.
   - Use scalar quantities of interest as well as history norms: peak or final tip deflection, mean lift over a window after the transient, the first FEM modal frequency.
   - Plot error against h with reference slopes, and leave out the reference point.
   - Report the expected orders: about 1 in time for explicit staggered coupling, even though the generalized-alpha integrator is second order and RK3 third.
5. **Gate the collection.** Require execution PASS, n_rows = n_steps, and the `run.sh` config snapshot hash to equal the plan hash. Invalidate stale outputs before re-running.
6. **Generate the report from facts.** Build the audit text from the actual config (viscous scheme, β, wake factors) and from `plate_modes.csv`, not from hard-coded prose. Pick dt from the highest FEM mode that matters, not the beam estimate.

## 5. Overlap with other parts of the repo

- **With MMS (`verification/mms_2`): little in code, but complementary in purpose.** MMS checks that the code solves its discretised equations with the right order, using a manufactured exact solution. Resolution is solution verification of the production case with no exact solution. Neither uses the other's code. The only link is the stale reference to `verification/mms/fluid_components.jl` (line 179).
- **With `scripts/solver/*.py` + `scripts/run_case.py`: heavy overlap.** `dt.py`, `pperstep.py`, `dy_fluid.py` and `dx_dy_solid.py` run the same dt / particles-per-step / span-stations / plate-mesh sweeps through `run_case.py`. That path keeps n_span and comm_nspan in sync, which `analyze.py plan` does not. Neither path computes an order of convergence. `dt.py` uses dt ∈ {0.05, 0.01, 0.001} without changing pps, so h_p and σ change with dt there too.
- **With `notebooks/convergence.py` and `notebooks/discretization_analysis.py`: overlap.** They are the plotting and analysis side of the `scripts/solver` sweeps: overlaid tip and C_L/C_D histories and span profiles. They read hard-coded external paths (`/media/dysco/New Volume/...`) and fall back to chord 0.12 m and U 8 m/s, which differ from the current config's 0.24 m and 15 m/s. They also report no order or GCI.
- **What only this folder adds:** the scale audit, the FMM-tolerance study, `modal_analysis.py`, config hashing, and an error-against-reference metric.

**For your decision:** if you keep the concept, the cleanest route is to merge it with `scripts/run_case.py` and the `notebooks/convergence.py` sweeps into one study with an observed order and GCI, keeping `modal_analysis.py` after fixing it. If you drop it, nothing else in the repo depends on it.
