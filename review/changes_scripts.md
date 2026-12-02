> **Superseded in part (Nov 2026):** see `review/CORRECTIONS_REPORT.md`. Files referred to here under `scripts/`, `notebooks/`, `coupling.py`, `fluid/fluid_validation_span_heave_viscous.jl` and `solid/elastodynamics_reisner_span*.py` were moved into `studies/` or removed.

# Changes to sweep, benchmark and analysis scripts

Scope: `scripts/run_case.py`, `scripts/solver/*.py`, `scripts/validation/{stiffness,Re,Sr,ramp}.py`, `scripts/plot_coupling_diagnostics.py`, `notebooks/{convergence,fluidfid_analysis,discretization_analysis,nonlinear_analysis}.py`, `notebooks/time_complexity_analysis.ipynb`. Nothing was committed. No full solver run was launched.

Consumers match the final core schema:
- coupler CSV with `fluid_time_s`, `solid_interval_end_s`, `coupler_step_wall_time`, `force_relative_increment` and wind-axis `cl`/`cd`;
- `interface_energy_history.csv`;
- `coupling_run_metadata.json` with `n_structural_dof`;
- JSONL rows with `lift_direction`/`drag_direction`.

Older result files still load, with a `warnings.warn` saying which fallback was used.

Tests are in `/tmp/claude-1000/-home-dysco-FLOWUnsteady-VarFLEXI-rVPM-Fenics/a38e28a3-8956-48ff-841f-9f508d73fe3a/scratchpad/scripts_tests/`:
- `test_flat_config.py` (79 checks);
- `test_julia_load.jl` (44 case directories plus 3 format cases);
- `test_consumers.py` (32 checks).

All pass. Every edited `.py` passes `python -m py_compile`, and every notebook code cell parses.

---

## F5 — sweep configs that the fluid parser cannot read

**Original.** `run_case.py` and `time_complexity.py` dumped configs with `yaml.safe_dump`, which writes lists in block style. They also rewrote `config/` in place and restored it afterwards (`snapshot_config_text`/`restore_config_text`).

**Problem.**
- Block lists became `""` in the old Julia parser, so `Float64.("")` crashed the fluid at startup.
- `default_flow_style=None` is not a fix: it writes a scalar-only mapping as `{...}`.
- An interrupted sweep could leave `config/` modified.
- PyYAML reads `E: 5.0e9` as the string `'5.0e9'`, so re-dumping it would write a quoted string.

**Change.** In `scripts/run_case.py`:
- **`ConfigLoader` (:72).** A SafeLoader with a YAML-1.2 float resolver. It reads `5.0e9` and `1e-5` as floats.
- **`FlatConfigDumper` (:88), `_represent_float` (:102), `normalize_flat_config` (:153).**
  - Writes a top-level block mapping, with lists in flow style.
  - Floats get an explicit dot and a signed exponent (`1.0e-16`, `1.0e+20`).
  - Raises on: nested mappings or lists, non-finite floats, numpy types (they are converted first), and strings containing `#`, quotes or newlines (or commas inside lists). The flat parser cannot read those back.
- **`dump_yaml` (:182).** After writing, it reloads the file with plain `yaml.safe_load`, which is what the solid and coupler use. It raises unless values *and types* match.
- **`prepare_case` (:405).**
  - Writes the per-case configs to `<run_dir>/config/`. `config/` is only read.
  - Output paths are absolute and inside `<run_dir>/results`.
- **`run_case` (:450).** Launches `bash run.sh` with `env={**os.environ, "VARFLEXI_CONFIG_DIR": <run_dir>/config}` through `run_and_tee(..., env=)` (:368).
  - The snapshot and restore functions were removed.
  - run.sh's own snapshot goes to `<run_dir>/results/config`, a different directory, so `shutil.copy2` never copies a file onto itself.
- **`scripts/solver/time_complexity.py`** uses the same `prepare_case` and launches with `VARFLEXI_CONFIG_DIR` (`fixed_env`, :263).

**Verification.**
- Every sweep was dry-run: dt, pperstep, dy_fluid, dx_dy_solid, crm_rbf, stiffness, Re and Sr on viscous/gusty baselines, `run_case.py --study all`, and `time_complexity.py`. That gives 44 case directories.
  - Each config reloads with `yaml.safe_load` with correct types.
  - No new keys appear, `n_span == comm_nspan`, and `E` is a float.
- The same 44 directories were loaded with the real `load_configs` (`julia --project=/home/dysco/FLOWUnsteady`, `FluidTypes.jl` + current `FluidConfig.jl`).
  - n_span, p, nu, nsteps, ttot, root_chord, gradient list, save path, gust frequency/amplitude and comm_nspan all match.
- The repo `config/` and a legacy `safe_dump` block-style set load. A `material: {E: ..}` mapping is rejected with file:line.
- Round-trip of `5e9, 1e-16, 1e20, 7e10, 1.5e-5, -2.5e-300` (and in lists) preserves values and types.

## F16 — sweep keys that no solver reads

**Original.**
- `apply_update` created any key, including nested `a.b` paths.
- `stiffness.py` wrote `material.E`.
- `Re.py` wrote `Re`.
- `Sr.py` and `ramp.py` were empty.
- `run_case` also wrote a fluid `n_span_comm` that no solver reads when `comm_nspan` is set.

**Problem.** All cases would run the baseline under different labels.

**Change.**
- **`run_case.py:206` `apply_update(..., group=)`** raises `KeyError` for dotted or unknown keys and `ValueError` for mapping values.
- **`apply_case_updates` (:269):**
  - The `n_span_comm` override was removed.
  - `comm_nspan` and `n_span` are kept in sync when only one is swept.
  - An inconsistent pair raises, because the fluid aborts on a mismatch.
- **Manifest (`prepare_case`).** `run_manifest.yaml` records:
  - `run_id` (uuid), creation time, git commit and dirty flag;
  - the launch env, the requested `updates`;
  - `realised`: values read back from the written files, with a raise if they differ;
  - `derived`: dt, release spacing U·dt/p, `sigma_vpm = lambda·U·dt/p`, σ/c, Re_c, n_span, (nx, ny) and the DOF formula.
- **`scripts/validation/stiffness.py`:** `solid_updates={"E": E}`.
- **`scripts/validation/Re.py`:**
  - Sets `nu = vinf·c_ref/Re` with `c_ref = (root+tip)/2`.
  - Exits with a message when `viscous_scheme` is none-like and `section_polar` is empty. That is the current baseline, so it refuses.
  - Warns when the scheme is inviscid but a polar is set.
- **`scripts/validation/Sr.py`:** implemented.
  - Sets `freestream_frequency_hz = St_c·vinf/c_ref` (the only periodic input, `freestream.jl`).
  - Refuses when `freestream_oscillation` is zero (the baseline), because the frequency then has no effect.
- **`scripts/validation/ramp.py`:** exits with an explanation.
  - There is no start-up ramp key.
  - The validation drivers hard-code `Tramp = 3/f`.
  - `force_ramp_iters` is a Newton load-continuation count, not a physical ramp.
- **`scripts/solver/dy_fluid.py`:** sets `comm_nspan` in coupling; `n_span_comm` was dropped.

**Verification.**
- `test_flat_config.py` checks that these all raise: dotted key, unknown `Re`, `reduced_frequency`, `n_span_comm`, and an inconsistent n_span/comm_nspan pair.
- Re.py and Sr.py refuse on the baseline. On a viscous baseline and a gusty baseline they write cases with the expected `nu` and frequency, and Julia reads them back.
- ramp.py, mms.py and tip_displacement.py exit non-zero with an explanation.

## F6 / F18 — time-complexity benchmark (`scripts/solver/time_complexity.py`)

**Original.**
- `t_benchmark = fluid_interstep + fluid_callback`. `fluid_interstep_time` is not a CSV column, and `sum_column` silently summed it to 0.
- The solid solve was in no timer.
- Setup times were read from CSV rows (always 0).
- Solid sub-timers were divided by `t_benchmark` and plotted as additive.
- The "spatial" sweep set `ny = max(n, 80)`, so it never changed the solid.
- DOF = `3(nx+1)(ny+1)`, 6.4× too small.
- Memory was sampled only between stdout lines.

**Change.**
- **`COMPONENT_COLUMNS` (:73)** holds the disjoint phases `fluid_advance`, `fluid_callback` and `solid_step`, plus `step_wall = coupler_step_wall_time`.
  - `aggregate_run` (:384) reports `other = wall − Σphases`.
  - `frac_*` covers only these four, so they sum to 1.
  - Solid sub-timers are reported as `solidfrac_*` (fractions of `solid_step`).
- **`column_values`/`sum_column` (:322/:335)** raise `KeyError` when a column is not in the CSV header.
  - Post-warm-up rows with a missing phase value are dropped. They are counted in `n_dropped_rows` and a warning is issued.
- **Setup times** are read from `coupling_run_metadata.json` (`SETUP_METADATA_KEYS`, :104). If the file is missing they become NaN with a warning, never 0.
- **`problem_size` (:349):**
  - `n_structural_dof` comes from the metadata. If absent, the formula `5(2nx+1)(2ny+1)` is used with a warning and the source is recorded in `n_structural_dof_source`.
  - `n_particles` (final and max) comes from the CSV `particle_count`.
- **Legacy CSV (no `fluid_time_s`):**
  - The step wall time falls back to the sum of the six coupler stage timers (`LEGACY_STEP_WALL_STAGES`).
  - The solid-message timers are shifted back one row.
  - The run is flagged `legacy_schema`.
- **`make_cases` (:498):**
  - Sweeps are `dt`, `fluid_span` (n_span with comm_nspan = n_span, solid fixed), `solid_mesh` (`--solid-mesh-values 8x40,15x80,30x160`, fluid fixed) and `pperstep`.
  - `--sweeps` selects a subset.
  - `ny = max(...)` was removed.
- **F53, memory sampling:**
  - `MemorySampler` (:214) runs in a thread, independent of solver output.
  - It records PSS from `smaps_rollup` (fallback RSS) and labels the phase setup/simulation.
  - `read_last_step` reads only the file tail.
- **Other options and outputs:** `--dry-run`, `--overwrite` and `--config-dir` were added. Each run directory has `run_manifest.yaml` and `benchmark_metadata.yaml`.
- **`notebooks/time_complexity_analysis.ipynb`:**
  - `COMPONENTS = [fluid_advance, fluid_callback, solid_step, other]`, plus a separate `SOLID_SUBTIMERS`.
  - Plots: fluid_span vs `n_span`, solid_mesh vs `n_structural_dof`.
  - The fraction table shows `frac_sum`.
  - Memory plots use PSS when it is available.

**Verification** (`test_consumers.py`):
- On a synthetic current-schema CSV the fractions are exactly 0.25/0.125/0.5/0.125, `solidfrac_solid_solve = 0.75`, and DOF and particles come from metadata and CSV.
- On the real legacy MMS run (`verification/mms_2/.../level_2`):
  - the fractions sum to 1, and setup times come from the JSON;
  - the three phases cover 91% of the coupler stage sum (other = 8.7% > 0), which is consistent with the phases being disjoint.
- `sum_column` raises on `fluid_interstep_time`.
- `--dry-run` writes 12 configs and manifests (3 per sweep), and Julia loads them.

## F3 / F12 / F28 / F63 / F70 / F27 consumers — `notebooks/convergence.py`, `fluidfid_analysis.py`

**Original.**
- Sectional and total cl/cd were `Fz` and `−Fx` (body axes); totals came from the CSV.
- Times were `step·dt`, one dt late.
- "Tip force" was the force on the outermost strip in N, which scales as 1/n_span.
- Scales fell back to c = 0.12 and U = 8.
- `xlim` values were hard-coded, and fluidfid applied them after `savefig`.
- There were no error norms.

**Change.**
- **`convergence.py`:**
  - `wind_axes` (:175) projects each row's panel forces on that row's `lift_direction`/`drag_direction`. For legacy rows it uses the wind axes of the configured `aoa_deg`, with a warning. Body axes are never used silently.
  - `fluid_time` (:192) uses `fluid_time_s`; the legacy fallback is `(step−1)·dt` with a warning.
  - `load_force_json` (:220) computes total CL/CD (wind axes, S = span·c_ref) from the raw fluid force (`force_received`) in the JSONL, together with sectional profiles and `probe_load`. `probe_load` is the sectional force per unit span [N/m], interpolated component-wise at `ETA_PROBE = 0.95`.
  - `load_yaml`/`case_scales` (:107/:124) raise when the case config is missing (no fallbacks).
  - The `xlim(0, 100)` was removed.
  - `convergence_table` (:534) interpolates onto a common t·U/c grid and writes `convergence_table_<setting>.csv`. It contains:
    - L2 and L∞ differences against the finest level;
    - the observed order from three successive levels when the ratio is constant (NaN, with the ratios printed, otherwise).
  - The dt and particles/step labels say "fixed λ" (F17).
  - Solid `time`/`u_tip` columns are selected by exact name.
  - Execution is guarded with `if __name__ == "__main__"`.
- **`fluidfid_analysis.py`:**
  - `probe_load_from_payload` (:150) and `payload_fluid_time` (:172) apply the same per-unit-span and time conventions.
  - Fallbacks removed, hard-coded and post-save `xlim` removed, exact solid columns, main guard.

**Verification.**
- With row directions equal to the configured AoA, CL/CD are identical to the legacy fallback. Body-axis directions change CD, which shows the row directions are used.
- CL on a sample row equals Σ F·L̂ /(qS).
- The time axis equals `fluid_time_s`; the legacy axis equals `(step−1)·dt`.
- fluidfid and convergence give identical probe loads.
- The table recovers observed orders 2 and 1 for synthetic O(h²) and O(h) signals.
- A missing config raises.

## `scripts/plot_coupling_diagnostics.py` (F6 timing scope, F12, F14 consumer, F40)

**Original.**
- Required `time` and the `incremental_work_*` columns, and plotted the latter as a work audit. That metric is an algebraic identity of about 1e-16 (F14).
- Always shifted the solid timers by one row.
- `timing_scope.txt` claimed `fluid_interstep_time` differs from `fluid_advance_between_callbacks_time`. They are the same variable.

**Change.**
- `read_csv` (:89) normalises to the current schema.
  - Only `step` is required.
  - For legacy files, the `step·dt` label is converted to the fluid time, the solid-message columns are shifted, and old increment names are aliased (`COLUMN_ALIASES`, :49). Each step warns.
  - Current files are not shifted.
- `plot_work` (:173):
  - Plots `interface_energy_history.csv` (cumulative `W_f` vs `W_s`, and `cum_relative_defect`). The file is found next to the CSV or given with `--energy-csv`.
  - The legacy `incremental_work_*` metric is plotted only as "LEGACY … not an energy balance", with a warning.
- The timing plots include `solid_step_time` and `coupler_step_wall_time`.
- The summary includes `cum_interface_relative_defect`, `interface_work_defect_J`, `force_relative_increment`, `solid_step_time` and `coupler_step_wall_time`.
- `timing_scope.txt` was rewritten: disjoint phases plus sub-timers.

**Verification.**
- The repo-root legacy `coupling_history.csv` plots, with warnings.
- A synthetic current CSV plus energy CSV produces `01_interface_work` and `02_cumulative_relative_energy_defect` with no warnings. `summary.csv` holds the new metrics.

## Other audit findings in my files

| Finding | Change | File:line |
|---|---|---|
| F17 | dt levels are now 0.005/0.0025/0.00125 (r = 2). The unresolved 0.05 (σ = 0.53 m) was dropped. The docstring and manifest note describe it as a combined refinement path at fixed λ. pperstep levels restored to 1/2/4. | `scripts/solver/dt.py`, `pperstep.py` |
| F27 | Constant-ratio levels; `convergence_table`. dy_fluid is now 20/40/80/160 (includes the baseline 80). | `dy_fluid.py`, `convergence.py:534` |
| F50 | crm_rbf sets explicit (force, displacement, moment-conservative) triples and names the cases after them. | `scripts/solver/crm_rbf.py` |
| F51 | `--study all` runs only `CASE_SWEEP_STUDIES` and resets `sys.argv` (`run_solver_file`, :629). time_complexity is refused there. Every sweep file takes `--dry-run`, `--overwrite`, `--results-root` and `--config-dir` via `sweep_cli` (:527). The dead `built_in_studies()` was removed. `mms.py` and `tip_displacement.py` exit with pointers. | `run_case.py` |
| F52 | Writing into an existing non-empty case directory raises unless `--overwrite` (which deletes it). The manifest has a run id. | `run_case.py:393` |
| F53 | Threaded PSS sampler. | `time_complexity.py:214` |
| F54 | The manifest records the git commit and dirty flag, so regenerated plots can be traced. Plots were not regenerated. | `run_case.py:323` |
| F63 | No hard-coded fallback scales in convergence, fluidfid and discretization. nonlinear_analysis takes St scales from the run's saved config (`run_info`, :31). | |
| F69 | dt labels use `:g`. | `discretization_analysis.py:295, :327` |
| F29 | Poincaré and work-per-cycle use the run's `freestream_frequency_hz`, and only when the gust amplitude is non-zero. `--gust-frequency` defaults to None (override only). A no-gust run records a `gust_forcing` row. | `nonlinear_analysis.py:309-316` |
| F30 | Snapshot time is `h5['t']`, else step × the run's dt, else `--dt`, which is then logged. | `nonlinear_analysis.py:673-686` |
| F31 | Loads use `fluid_time_s`, with a legacy `(step−1)dt` fallback (`coupling_time`, :59). Loops use the transient cut and are in J (not "J/m"). Phase renamed `tip_w_<col>_phase_force_minus_tip`, "positive = force leads tip", matching `csd(tip, force)`. | `nonlinear_analysis.py:470` |
| F64 | The sweep plot's x-axis is whichever of vinf, gust_amplitude or gust_frequency varies; the plot is skipped if none does. | `nonlinear_analysis.py:816` |
| F65 | Total circulation is the norm of the vector sum of Γ. | `nonlinear_analysis.py:697` |
| F67 | Station circulation is in m²/s. Nearest-particle probes are limited to 2σ. | `nonlinear_analysis.py:494, :717` |

`nonlinear_analysis.py` also uses `fluid_time_s` for the JSONL time axis. Verified: it runs on a copy of the legacy MMS run directory with no error rows, and records the no-gust skip.

## Not done / notes for others

- **Not done:**
  - F32: spectral resolution and transient cut in `psd_metrics`.
  - F66: Lyapunov surrogate test.
  - These are methodology redesigns and nonlinear_analysis is not used for current results.
- **dx_dy_solid levels unchanged** (10/50/100 × 30/150/300, non-constant ratio). Changing the structural refinement path is a study-design decision. The 100×300 case is about 605k DOF.
- **Choices to review:**
  - The new dt (r = 2 around 0.0025 s), pperstep (1, 2, 4) and dy_fluid (20, 40, 80, 160) levels.
  - The `Sr.py` St values 0.05/0.1/0.2, which are placeholders.
- **Downstream impacts (files I don't own):**
  - New case names in `crm_rbf.py` (`force_crm_disp_crm`, …) do not match `notebooks/crm_rbf_analysis.ipynb`.
  - `kG.py` (not mine) no longer uses `run_case`. With strict `apply_update`, any remaining caller passing an unknown key now fails loudly.
- **Not run:** no coupled solver run was launched, so the full run.sh path with `VARFLEXI_CONFIG_DIR` was not exercised end to end. The env var, run.sh's `CONFIG_DIR="${VARFLEXI_CONFIG_DIR:-…}"` and every solver's `--config_path` were checked by reading the code.
