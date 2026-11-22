"""Particles-per-step sweep (fluid wake fidelity).

What this sweep really varies (AUDIT F17): sigma = lambda_vpm * U * dt / p, so
at fixed dt and lambda_vpm, p changes the release spacing, the core size and
the particle count together.  Label the results as a wake-resolution path at
fixed lambda (run_manifest.yaml records sigma_vpm_m for each case).

Levels restored to more than one value with a constant ratio r = 2
(the previous script ran p = 2 only).

Usage: python scripts/solver/pperstep.py [--dry-run] [--overwrite] [--results-root DIR]
"""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from run_case import run_case, sweep_cli

PARTICLES_PER_STEP = [1, 2, 4]

if __name__ == "__main__":
    sweep_cli(__doc__)
    for p_step in PARTICLES_PER_STEP:
        run_case(
            case_name=f"particles_step_{p_step}",
            fluid_updates={"particles_per_step": p_step},
            notes={"refinement_path": "wake resolution at fixed lambda_vpm and dt (sigma ~ 1/p)"},
        )
