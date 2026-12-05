# Method of manufactured solutions (paper Sec. 6-7, Tables 7-12, Fig. 5)

The verification code is `verification/mms_2` (methodology, continuum models,
deviations from production and the defects it found: `verification/mms_2/README.md`).
This study runs it on the paper baseline: `mms_config.yaml` is a copy of
`verification/mms_2/mms_config.yaml` with

* `config_dir: studies/common/baseline` (geometry and material of paper Table 3
  instead of `config/`), and
* `output_dir: studies/mms/results`,
* the standalone structural spatial target and rVPM spatial refinement path used
  for the paper figures. The spatial plate test uses a cosine span profile;
  coupled and temporal studies retain the original twist target.
* `structural.finite` and the coupled variant `two_way_finite`: the same studies with the geometrically
  exact plate (`rotation_model: finite`) on a finite-twist target (rotations up to 1.2 rad standalone,
  0.64 rad coupled); see "Finite rotations" in `verification/mms_2/README.md`.

```bash
./run.sh scalar        # scalar generalized-alpha check                     seconds
./run.sh structural    # plate: spatial + temporal, small and finite rotations ~25 min
./run.sh finite        # finite rotations only: plate spatial + temporal, coupled two_way_finite r = 1..8  ~1.5-2 h
./run.sh transfer      # CRM / MC-CRM / RBF force and displacement transfer  ~2 min
./run.sh vpm           # free-space rVPM field (Julia, direct sums)          ~20-40 min
./run.sh coupled       # all variants r = 1,2,4,8 (two_way, prescribed_structure, bc_without_surface_velocity, two_way_finite)
./run.sh coupled --levels 1,2,4,8 --variants two_way    # explicitly run paper's two-way path
./run.sh selftest      # analytic identities, Julia/Python agreement          ~2 min
./run.sh all           # all of the above
./run.sh --analyse-only
./run.sh --plot-only   # regenerate only Fig. 5 from existing results; no solver runs
```

Every subcommand ends with `run_mms.py report` (`results/MMS_REPORT.md`, with
PASS/PLATEAU/FAIL verdicts) and `analysis/mms_analysis.py`, which writes

| output | paper |
|---|---|
| `tables/table7_mms_parameters.tex` | Table 7: manufactured solution, geometry, material |
| `tables/table8_refinement.tex` | Table 8: refinement paths, expected orders |
| `tables/table9_structural.tex` | Table 9: scalar gen.-alpha, plate spatial, plate temporal |
| `tables/table10_transfer.tex` | Table 10: force (CRM, MC-CRM, RBF) and displacement (CRM, RBF) transfer |
| `tables/table11_vpm.tex` | Table 11: free-space rVPM, spatial and temporal |
| `tables/table12_coupled.tex` | Table 12: coupled FSI, three variants |
| `figures/fig5_mms.pdf` (+ `fig5a_structural_spatial`, `fig5b_transfer`, `fig5c_rvpm_spatial`, `fig5d_structural_temporal`, `fig5e_rvpm_temporal`, `fig5f_coupled_fsi`) | Fig. 5 six panels; descriptive single-panel files |
| `tables/mms_observed_orders.csv`, `tables/mms_placement_check.csv`, `tables/coupled_*_errors.csv` | data behind the tables |

`--plot-only` runs `analysis/fig5_plot.py`; it reads the existing structural,
transfer, rVPM and coupled CSV/JSON outputs and rewrites only the combined and
six panel figures. The transfer panel compares CRM, MC-CRM and RBF force
transfer, plus CRM and RBF leading-edge displacement transfer. The
coupled panel compares two-way and prescribed-structure circulation, force and
edge geometry, the maximum-in-time two-way plate displacement error, and the
kinematic-velocity negative control. Orders are reported in tables, not legends. It does not run
simulations or rewrite tables.

Fig. 5 uses panels (a) structural spatial, (b) interface transfer, (c) rVPM
spatial, (d) structural temporal, (e) rVPM temporal, and (f) coupled FSI.
Reference orders are shown as compact slope triangles. In panel (c),
`sigma ~ h^0.75`, so the leading `O(sigma^2)` smoothing error scales as
`h^1.5`; the panel labels particle spacing on the horizontal axis.

Every table cell is `error (observed order against the next-coarser level)`;
the coarsest level shows `(--)` and each block ends with the least-squares
order over all levels. A study that has not been run is marked `not run`
instead of an empty cell. Wall times are on the 6-core i5-12400 used for
development, Julia with 8 threads (`MMS_JULIA_THREADS`).

## Geometry change b = 0.96 -> 0.80 m (paper Table 3)

Placement check (`tables/mms_placement_check.csv`, computed from the target):
the manufactured fields are still well placed and were **not** changed.

* Ring (centre (-0.20, 0.48, 0.155) m, R = 0.12 m, moving with U): its support
  stays >= 51.8 mm above the plate (unchanged: the gap is set by the centre
  height and the leading edge, not by b or c); it passes over the plate between
  t = 13.4 and 21.4 ms (TE crossing was 29.4 ms with c = 0.24) and is fully
  inside the Eulerian box at t_c with >= 9.7 mm margin.
* Spanwise the ring centre is at y/b = 0.60 (was 0.50); its support ends 0.20 m
  from the tip, the box ends 0.14 m from the tip.
* Eulerian box [-0.30, 0.45] x [0.30, 0.66] x [0.06, 0.32] m: inside the span,
  60 mm above the plate.
* sigma_surf = 0.0025 b = 2.0 mm (was 2.4 mm), still below the finest coupled
  panel width b/64 = 12.5 mm.

Values of Table 7 that change with the baseline (all others are unchanged):

| quantity | old (config/) | new (studies/common/baseline) |
|---|---|---|
| span b | 0.96 m | 0.80 m |
| chord c | 0.24 m | 0.12 m |
| thickness h (h/c) | 4.8 mm (0.02) | 14.4 mm (0.12) |
| E | 5 GPa | 30 GPa |
| nu_s | 0.33 | 0.35 |
| eta_m / eta_k | 1.2 s^-1 / 5e-5 s | 0.8 s^-1 / 1e-4 s |
| x_bv = c/4, x_cp = 3c/4 | 0.06 / 0.18 m | 0.03 / 0.09 m |
| sigma_surf = 0.0025 b | 2.4 mm | 2.0 mm |
| ring centre y/b | 0.50 | 0.60 |
| max |w*| (TE tip, 2 theta0 0.75 c) | 7.2 mm | 3.6 mm |
| ring over the plate | 13.4-29.4 ms | 13.4-21.4 ms |
| coupled base panel width b/8 | 0.12 m | 0.10 m |
| plate spatial h = b/ny (4x16 ... 32x128) | 0.060 ... 0.0075 m | 0.050 ... 0.00625 m |
| transfer panel width b/n (n = 8 ... 64) | 0.12 ... 0.015 m | 0.10 ... 0.0125 m |

Unchanged: rho_s = 1600, rho_inf = 0.9 (alpha_m 0.4211, alpha_f 0.4737), the
MMS flow (U = 15 m/s, rho = 1.225, alpha = 5 deg; MMS values, not Table 3), Omega,
theta0, a_u, eps_s, Gamma* (G0, a, Omega_g, phase, beta), the ring (rho0, R,
centre, moment), the Eulerian box and all refinement paths.
The rVPM study is free space (no wing): its results do not depend on b or c.

## Notes

* The coupled study writes its per-level `case_errors.json` as each level
  finishes; the analysis reads those, so a partial run (e.g. r = 1 only) still
  fills the rows it has.
