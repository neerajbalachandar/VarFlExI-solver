# Parameter sweeps and convergence (Appendix A.1, Table 13, Figs. 6-9)

Impulsive start of the clamped flexible plate wing (root fixed, Table 3 baseline in
`../common/baseline/`: U = 8 m/s, alpha = 8 deg, b = 0.80 m, c = 0.12 m, h/c = 0.12,
E = 30 GPa, rho_s = 1600 kg/m^3, 50x150 plate, N_span = 80, dt = 1e-3 s, 1 particle/step).
Nondimensional time and tip deflection: t* = t U/c_ref (one unit = 0.015 s), s* = s_tip/c_ref.

```
./run.sh --list                       # sets and cases
./run.sh                              # default sets = conv_* (one case after another)
./run.sh --set smoke                  # pipeline test, ~10 min
./run.sh --set conv_dt --resume       # skip completed cases
./run.sh --set paper_dt --dry-run     # write configs + manifests only
./run.sh --analyse-only               # figures/ + tables/ for every set with results
./run.sh --analyse-only --sets conv_dt,conv_nspan
python analysis/wake_field.py --set conv_dt --case dt_0.001   # optional near-wake vorticity
```

Results go to `results/<set>/<case>/` (`config/`, `run_manifest.yaml` with dt, sigma,
release spacing and DOF, `run.log`, `results/`). `cases.yaml` is the single definition of
every case; each case sets `n_span` and `comm_nspan` together and has an exact integer
`n_steps = total_time/dt`.

## Sets

`h` is the refinement measure used for the observed order (always r = 2 between
consecutive levels unless stated). The Table 3 discretisation at T = 1 s
(`conv_dt/dt_0.001`) is run once and reused by the other `conv_*` sets
(`analysis.reuse` in `cases.yaml`); likewise `paper_dt/dt_0.001` for `paper_pps` and the
`physical_*` sets. **Run `conv_dt` (or `paper_dt`) first** or the shared level is reported
missing.

| set | cases | h | what is refined, rationale |
|---|---|---|---|
| `smoke` | N_span 10/20/40 at dt 0.004 s, 40 steps (t* = 10.7), 8x24 plate, ports 9301-9303; `smoke_timing_table3`: Table 3 discretisation, 50 steps, port 9304 | 1/N_span | end-to-end pipeline test (runs, analysis, GCI table); the timing case calibrates the cost model below. Not physics. |
| `conv_dt_fixed_sigma` (default) | dt 0.004/0.002/0.001 s with p = 4/2/1 | dt | **pure temporal refinement**: U dt/p = 0.008 m and sigma = lambda U dt/p = 0.017 m (sigma/c = 0.14) are the same at every level, so only the time step of the fluid, the solid and the coupling changes (audit F17). The particle count at time t is identical, so cost grows only with the number of steps. |
| `conv_dt` (default) | dt 0.004/0.002/0.001/0.0005 s, p = 1 | dt | **combined space-time refinement at fixed lambda**: sigma = lambda U dt shrinks with dt (0.068 -> 0.0085 m), as in the paper's Table 13 path but with a constant ratio and four levels (two GCI triplets -> asymptotic check). Label it as such. |
| `conv_nspan` (default) | N_span 20/40/80/160 (= comm_nspan) | 1/N_span | spanwise VLM and interface-station refinement; the plate mesh is fixed (ny = 150 < 160 stations at the finest level: the CRM transfer still conserves force/moment, but the finest level is under-resolved by the plate in y). |
| `conv_pps` (default) | p = 1/2/4 at dt = 0.001 s | U dt/(p c) | wake-release refinement at fixed lambda and dt: release spacing and sigma shrink as 1/p (audit F17). |
| `conv_solid_mesh` (default) | 13x38, 25x75, 50x150, 100x300 (fluid at Table 3) | sqrt(bc/(nx ny)) | structural refinement, which the paper claims but never showed. 25x75/50x150/100x300 is an exact r = 2 triplet (GCI); 13x38 (r = 1.92/1.97) is an extra pre-asymptotic level outside the triplet. DOF = 5(2nx+1)(2ny+1): 10k / 39k / 152k / 604k. |
| `paper_dt` | dt 0.05/0.01/0.001/0.0005 s, p = 1 | dt | **reproduction** of Table 13 / Figs. 6-7 with the corrected code. dt = 0.05 s is unresolved: U dt/c = 3.3, sigma = 0.85 m > span, and 1.3 steps per first-bending period. No GCI (non-constant ratio). |
| `paper_nspan` | N_span 20/110/200 | 1/N_span | reproduction of Fig. 8 (non-nested, non-constant ratio; no GCI). |
| `paper_pps` | p = 1/2/3 | U dt/(p c) | reproduction of Fig. 9 (no GCI). |
| `physical_stiffness` (optional) | E = 1, 3, 10, 30 GPa | - | structural-property study claimed by the abstract. The Table 3 wing is very stiff (s* ~ 1e-3, first bending ~ 16 Hz); 1-3 GPa gives s* ~ 0.01-0.03 and first bending ~ 3-5 Hz, where the geometrically nonlinear plate model starts to matter. |
| `physical_vinf` (optional) | U = 4, 8, 12 m/s | - | flow-condition study at **fixed convective resolution**: dt = 0.008 m/U so U dt = 0.008 m and sigma = 0.017 m at every speed, and fixed t* = 100 (T = 3.0/1.5/1.0 s, 1500 steps each). Loads scale with U^2, the structural frequency does not, so the reduced frequency f c/U changes by 3x. |

Not ported as sets (see "Deleted files"): a Reynolds-number sweep (the production fluid
is inviscid, `viscous_scheme: none`, and has no section polar, so `nu` changes nothing)
and a gust Strouhal sweep (the baseline gust amplitude is zero, so the gust frequency
changes nothing). Both become meaningful only after the authors enable a viscous scheme or
a gust in the baseline.

Formal orders used for the reference slope and, where the convergence is oscillatory, for the
Richardson extrapolate and the GCI (`analysis.formal_order`): 1 for dt (the coupled scheme is a
staggered exchange, first order in time; see the coupled MMS of the paper, Section 6; generalized-alpha
and RK3 rVPM alone are higher order), 2 for p and the combined path
(Gaussian core smoothing error O(sigma^2) at fixed overlap), 1 for N_span (uniform VLM
with the tip singularity), 2 for the P2 Reissner-Mindlin plate (pointwise deflection /
frequency).

## Simulated time and averaging windows

* The impulsive start produces a load spike in the first step, a Wagner-like build-up of
  C_L that settles to within ~1 % by t* ~ 40 (legacy 1.5 s run; the smoke runs show C_L
  still rising at t* = 10), and a lightly damped first-bending oscillation of the tip.
* First bending ~ 15.8 Hz (smoke, 8x24 plate), i.e. a period of 4.2 t*. With the
  Rayleigh coefficients of Table 3 (eta_m = 0.8, eta_k = 1e-4) the structural damping
  ratio at 16 Hz is ~0.9 % (log decrement ~0.06), so the oscillation decays by e only
  after ~17 cycles ~ 70 t*. (The comment in `common/baseline/solid_params.yaml`, "6.3 %
  in the first bending mode (1.52 Hz)", does not describe this plate.)
* Hence the tip response is not stationary within any affordable window. The analysis
  therefore (i) fits s*(t) = s*_inf + exp(-sigma t)(a cos wt + b sin wt) for
  t* >= `fit_start_tstar` = 20 (after the C_L build-up), which gives the static
  deflection, f_1 and the log decrement without waiting for the decay, and (ii) takes
  time means over an integer number of fitted periods ending at the end of the run.
* **conv_\* sets: T = 1.0 s (t* = 66.7)**, mean window t* in [40, 66.7] (about 6 periods),
  fit window t* in [20, 66.7] (11 cycles). Cost grows as T^2 (the wake is never pruned:
  `sphere_factor` 50 removes nothing), so 1 s instead of the paper's 1.5 s halves the cost.
* **paper_\* and physical_\* sets: T = 1.5 s (t* = 100)**, the window shown in the paper's
  Figs. 6-9; mean window t* in [50, 100] (the paper averaged the second half). For the
  softest plate (E = 1 GPa, ~3 Hz, period ~22 t*) the window still holds two periods.
* Particle snapshots every 0.04 s (t* = 2.67): `nsteps_save = 0.04/dt`. The baseline
  `nsteps_save: 1` writes one HDF5 file per step (tens of GB per case). This changes
  output only.

## Cost (single thread) and disk

Model: wall = setup (~1-2.5 min) + K t_s + c_f P K^2/2, with K steps, P = (2 N_span + 1) p
particles shed per step (measured: 161 at N_span 80, p 1), c_f = 3.4e-4 s per particle per
step (fluid advance + callback, measured on the legacy 1.5 s run at 24k-284k particles)
and t_s the solid step: 5.9 s at 50x150 with `force_ramp_iters: 1` (smoke timing case; the
smoke fit at 4-8k particles gives 2.6e-4 s per particle, so c_f is conservative),
scaled as DOF^1.1 for the other meshes. Estimates (hours):

| set | per case | set total |
|---|---|---|
| `conv_dt_fixed_sigma` | 2.3 / 4.6 / (shared 9.3) | 7 |
| `conv_dt` | 0.9 / 2.7 / 9.3 / 34 | 47 |
| `conv_nspan` | 3.6 / 5.5 / (shared) / 17 | 26 |
| `conv_pps` | (shared) / 17 / 32 | 49 |
| `conv_solid_mesh` | 7.7 / 8.0 / (shared) / 15 | 31 |
| **default (conv_\*)** | | **~160 h (6.7 days)** |
| `paper_dt` | 0.1 / 0.5 / 20 / 73 | 94 |
| `paper_nspan` | 6.8 / 26 / 45 | 78 |
| `paper_pps` | (shared) / 37 / 54 | 91 |
| `physical_stiffness` | 20 each, 3 new | 59 |
| `physical_vinf` | 20 each, 2 new | 39 |

The fluid dominates and is quadratic in the number of steps. FLOWVPM is multithreaded
(`Threads.@threads`): `JULIA_NUM_THREADS=8 ./run.sh ...` (env.sh only sets 1 as default)
should cut the fluid part several-fold; threads do not change the discretisation.
`tables/run_summary.csv` records the measured wall time, step time and final particle
count of every case, so the table above can be replaced by measurements.

**Disk.** The solid writes the XDMF field and two VTU files at *every* step (~5 MB per
step at 50x150, ~20 MB at 100x300) and there is no output-stride key. A 1000-step case
needs ~5 GB, the 100x300 case ~20 GB, `conv_dt/dt_0.0005` ~10 GB. Free space on this
machine was 12 GB. Either add a solid output stride (solver change, see the report) or
delete `results/<set>/<case>/results/solid/*.vtu` and `elastodynamics-results.*` after
each case (the analysis reads only the CSV files).

## Analysis

`analysis/sensitivity_analysis.py` (= `analysis/sensitivity_analysis.ipynb`, which calls
the same functions) reads only the current output columns: `coupling_history.csv`
(`fluid_time_s`, wind-axis `cl`, `cd`, `coupler_step_wall_time`, `particle_count`),
`solid/solid_state_history.csv` (`time_s`, `tip_w_displacement` at the 3/4-chord tip
point; fallback `solid_v18_diagnostics.csv` `u_tip`) and the fluid
`<run_name>_aerodynamic_station_history.csv` (`y_cp_m`, `fz_N`, `cl_section`,
`cd_section`). Cases that are missing, running or failed are listed and skipped for the
scalars; partial histories are drawn dashed.

Outputs per set (`figures/<set>/`, vector PDF + PNG preview, `varflexi_post` style):

* `tip_history.pdf`, `tip_history_panels.pdf`: s* vs t* (Fig. 6), averaging window shaded,
  fitted s*_inf dotted;
* `aero.pdf`: (a) C_L(t*), (b) C_D(t*), (c) time-mean C_l(y/b), (d) C_d(y/b) (Figs. 7-9);
* `convergence.pdf` (conv sets): |f_h - f_ext| vs h on log-log with the formal slope;
  |f_h - f_finest| when no extrapolate exists;
* `qoi_vs_parameter.pdf` (sweep sets);
* `wake_<case>.pdf` (optional, `wake_field.py`): midspan omega_y on a fixed near-wake box.

Tables (`tables/`): `<set>_qoi.{csv,tex}` (every case: C_L, C_D, root-moment coefficient
C_M,r = 2 M_x/(q S b), s*_mean, s*_inf, f_1, log decrement, s*_peak, fit quality);
`<set>_gci.{csv,tex}` (conv sets: f_1..f_3 on the finest triplet, observed order p, Richardson
f_ext, GCI_fine [%] with F_s = 1.25, asymptotic ratio GCI_32/(r^p GCI_21), convergence type,
and p of the coarse triplet when four levels exist; Celik et al. 2008 for non-constant
ratios; oscillatory convergence -> formal p, flagged); `<set>_history_norms.csv` (RMS and
max differences of s*(t*) and C_L(t*) against the finest level with the order between
levels, audit F27); `run_summary.csv`.

QoI notes: the root moment is the aerodynamic moment of the VLM strip forces about the
root (x axis), not the elastic reaction (the solid does not output a reaction); C_M,r =
C_L for a uniform load. Sectional loads are compared per unit span (station coefficients),
never as the force on one strip (audit F28).

## Smoke result (2026-11-22, commit bae4ce9 + working tree)

`./run.sh --set smoke` (4 cases, 13 min wall) then `./run.sh --analyse-only --sets smoke`:

| case | wall | C_L | C_D | s*_inf | f_1 [Hz] | delta |
|---|---|---|---|---|---|---|
| N_span 10 | 48 s | 0.6373 | 0.01975 | 1.069e-3 | 15.79 | 0.017 |
| N_span 20 | 55 s | 0.6175 | 0.01936 | 1.029e-3 | 15.79 | 0.018 |
| N_span 40 | 81 s | 0.6075 | 0.01920 | 1.008e-3 | 15.79 | 0.016 |
| Table 3, 50 steps | 462 s | (t* = 3.3, shorter than the window) | | | | |

GCI on the smoke triplet (t* window [5, 10.7], so *not* physics): C_L p = 1.00, f_ext =
0.598, GCI_fine = 2.0 %, asymptotic ratio 0.98; C_D p = 1.31, GCI 0.7 %; s*_inf p = 0.92,
GCI 2.9 %; f_1 and delta converge oscillatorily (differences at fit-noise level).
Timing case (50x150, N_span 80, p 1): setup ~70 s, solid 5.9 s/step (2 Newton
iterations, `force_ramp_iters: 1`), fluid 0.2 s + 2.6e-4 s per particle per step, 160
particles shed per step, solid output 4.9 MB/step. `wake_field.py` on the timing case
(6 snapshots, 52x64x20 nodes, h = 0.015 m) runs in ~3 min and shows the starting vortex
leaving the fixed box at x/c ~ 4 by t* = 3.3.

## Deleted files (superseded by this folder)

`notebooks/{convergence,fluidfid_analysis,discretization_analysis,nonlinear_analysis}.py`,
`notebooks/analysis.ipynb`, `scripts/solver/{dt,dx_dy_solid,dy_fluid,pperstep,tip_displacement}.py`,
`scripts/validation/{stiffness,Re,Sr}.py`, `notebooks/plots/convergence/`,
`notebooks/plots/solver_sweep/`, `notebooks/plots/tip_{disp,force}_dy_fluid_*.pdf`.

* dt / N_span / p / structural-mesh sweeps -> sets above (constant ratio, F17/F27/F54).
* `convergence.py`, `fluidfid_analysis.py`, `discretization_analysis.py` -> `analysis/`
  (wind-axis loads, fluid time axis, per-unit-span sectional loads, no hard-coded scales
  or x-limits: F3, F12, F28, F63, F69, F70; error norms and GCI: F27).
* `stiffness.py` -> `physical_stiffness`; `Re.py`, `Sr.py`: not ported (see above).
* `analysis.ipynb` (flow field on a box that grew 90x, F33) -> `analysis/wake_field.py`
  (one fixed near-wake box, one spacing h <= sigma, trapezoidal integrals, F71).
* `nonlinear_analysis.py` (gust Poincare maps, Lyapunov estimate, spectra) was not ported:
  no paper figure uses it, the baseline has no gust, and its spectral resolution (F32) and
  Lyapunov estimate (F66) were never fixed. The frequency / damping of the impulsive-start
  response is now a least-squares fit, not a periodogram peak.
