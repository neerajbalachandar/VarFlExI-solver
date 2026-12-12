# Aeroelastic instability: U-sweep and linear p-k check (revision plan P1)

The paper's title and abstract mention flutter; this study provides the aeroelastic-instability case.
It runs the Table 3 plate, made softer, through the production solver at increasing free-stream
speed, and compares the result with an independent linear estimate.

## Setup

| item | value |
|---|---|
| plate | Table 3 geometry (b = 0.8 m, c = 0.15 m, h/c = 0.02), E = 2e7 Pa (`make_cases.py: E_FLUTTER`), rho_s, nu as Table 3 |
| modes (in vacuo, `linear_pk.py`) | 0.41 Hz 1st bending, 2.57 Hz 2nd bending, 5.06 Hz 1st torsion |
| flow | rho = 1.225, AoA 2 deg, U = 8, 12, 16, 20, 24, 28, 32, 40 m/s |
| numerics | dt = 2 ms, 3 s per case, n_span 24, 12 x 48 plate, wake sphere_factor 12.5, Table 3 transfer (MC-CRM / CRM) |

## Linear estimate (`linear_pk.py`)

- Plate modes come from the same FEniCS plate (scipy `eigsh`).
- Aerodynamics: Theodorsen strip theory with a finite-span lift slope 2 pi AR/(AR+2) (`--lift-slope 2d` for 2 pi).
- p-k iteration per mode; divergence in closed form from the quasi-steady stiffness.
- Output: `results/linear_pk/pk_roots.csv` (frequency and damping of each mode vs U) and `pk_summary.json`.

Finding for this plate:

- Static divergence comes first: U_D ≈ 19.8 m/s.
- The bending–torsion flutter estimate is U_F ≈ 58 m/s, so U_F/U_D ≈ 3. The same holds over the densities and thicknesses scanned.
- Reason: a homogeneous plate has its mass centre on the mid-chord elastic axis, and the aerodynamic centre is at c/4, ahead of it.

The U-sweep therefore measures:

- sub-critical static twist, with a Southwell extrapolation of U_D;
- torsion damping vs U;
- the post-critical nonlinear response.

The original Table 3 plate (E = 3e10) has U_D ≈ 766 m/s and is not unstable at any relevant speed.

**Open decision (authors).**
- A true flutter/LCO case needs one of:
  - a chordwise mass or stiffness offset (e.g. a tip mass aft of mid-chord, not implemented in the plate yet);
  - an external benchmark (a cantilever plate wing with published flutter/LCO measurements).
- Otherwise, state "divergence" rather than "flutter" in the paper.

## Running

```bash
cd studies/flutter
./run.sh pk                                    # linear p-k (~1 min) -> results/linear_pk/
./run.sh --set smoke                           # pipeline check (~3 min)
./run.sh paper --shard 0/4 --port 9801         # + shards 1..3 on 9802..9804: u_sweep (8 cases) + analysis
./run.sh --analyse-only                        # tables/flutter_sweep.csv, flutter_table.tex, flutter_summary.json
```

Paper outputs (`studies/paper/run.sh`):

- `figures/fig_flutter`:
  - (a) tip twist histories;
  - (b) static twist vs U with the Southwell and p-k U_D;
  - (c) torsion damping vs U against the p-k roots.
- `tables/table_flutter`.

## Analysis (`analysis/flutter_analysis.py`)

- Tip elastic twist comes from the structural AoA of the tip aerodynamic station; tip deflection from `solid_state_history.csv`.
- A damped sinusoid x_s + A exp(-sigma t) cos(omega t + phi) is fitted over t >= 0.1 s. It gives the static value, the frequency and zeta.
- Regime:
  - `failed`: the solver stopped;
  - `divergent`: the tip twist or deflection still grows (largest value over the last third > 1.2 x that over the middle third), or the torsion fit has negative damping;
  - `converged`: otherwise.
- Southwell: fit q/theta_s = 1/a - q/(a q_D) over at least 3 converged cases to get U_D.

## Cost (estimate)

Measured on the smoke run: 0.44 s per step at 2 500 particles (n_span 12), i.e. about 0.18 ms per particle.

A u_sweep case sheds about 50 particles per step (n_span 24). The wake reaches the 10 m removal sphere after 10/(U dt) steps, so the particle count levels off at:

| U | plateau particles |
|---|---|
| 8 m/s | ~30 000 |
| 16 m/s | ~15 000 |
| 40 m/s | ~6 000 |

That gives roughly 0.5–3 h per case of 1 500 steps: about 5–15 h for the set on one process. The low speeds are the expensive cases.
