"""Structural mesh sweep (solid nx x ny), fluid discretisation fixed.

Tip displacement and loads versus time for each (nx, ny); see
notebooks/convergence.py (setting "dx_dy").  The structural DOF count of each
case is 5 (2nx+1)(2ny+1) (P2 Reissner-Mindlin, 5 fields) and is recorded in
run_manifest.yaml.

Usage: python scripts/solver/dx_dy_solid.py [--dry-run] [--overwrite] [--results-root DIR]
"""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from run_case import run_case, sweep_cli

NX_VALUES = [10, 50, 100]
NY_VALUES = [30, 150, 300]

if __name__ == "__main__":
    sweep_cli(__doc__)
    for x in NX_VALUES:
        for y in NY_VALUES:
            run_case(
                case_name=f"n_x_{x}_n_y_{y}",
                solid_updates={"nx": x, "ny": y},
            )
