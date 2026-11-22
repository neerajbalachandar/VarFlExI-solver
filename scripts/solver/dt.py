"""dt sweep at fixed total time.

What this sweep really varies (AUDIT F17): setup.jl ties the VPM core size to
the shed-particle spacing, sigma = lambda_vpm * U * dt / particles_per_step, so
refining dt at fixed lambda_vpm and particles_per_step also refines the wake
spacing, sigma and the particle count.  The results are a *combined space-time
refinement path at fixed lambda*, not a pure temporal-convergence study; label
plots accordingly (each case's run_manifest.yaml records dt_s, sigma_vpm_m and
sigma_vpm_over_c_ref).

The levels use a constant refinement ratio r = 2 around the baseline
dt = 0.0025 s (AUDIT F27), so a three-level observed order / GCI can be
computed.  The former 0.05 s level gave sigma = 0.53 m (2.2 chords, more than
half the span) and was dropped as unresolved.

Usage: python scripts/solver/dt.py [--dry-run] [--overwrite] [--results-root DIR]
"""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from run_case import run_case, sweep_cli

TOTAL_TIME = 2.0
DT_VALUES = [0.005, 0.0025, 0.00125]   # r = 2

if __name__ == "__main__":
    sweep_cli(__doc__)
    for dt in DT_VALUES:
        n_steps = round(TOTAL_TIME / dt)
        if abs(n_steps * dt - TOTAL_TIME) > 1.0e-12 * TOTAL_TIME:
            raise ValueError(f"TOTAL_TIME={TOTAL_TIME} is not an integer multiple of dt={dt}")
        run_case(
            case_name=f"dt_{dt}",
            coupling_updates={"total_time": TOTAL_TIME, "n_steps": n_steps},
            notes={"refinement_path": "combined space-time at fixed lambda_vpm and particles_per_step (sigma ~ dt)"},
        )
