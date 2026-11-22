"""Fluid spanwise discretisation sweep (VLM n_span), solid mesh fixed.

coupling.comm_nspan must equal fluid.n_span (the fluid aborts at init
otherwise); run_case keeps them in sync and records both in run_manifest.yaml.
The former fluid key ``n_span_comm`` was dropped: no solver reads it when
coupling.comm_nspan is set.

Levels use a constant ratio r = 2 and include the baseline n_span = 80.
When comparing loads across n_span, use force per unit span or integrated
loads, not the force on one strip (AUDIT F28).

Usage: python scripts/solver/dy_fluid.py [--dry-run] [--overwrite] [--results-root DIR]
"""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from run_case import run_case, sweep_cli

N_SPAN_VALUES = [20, 40, 80, 160]

if __name__ == "__main__":
    sweep_cli(__doc__)
    for span in N_SPAN_VALUES:
        run_case(
            case_name=f"n_span_{span}",
            fluid_updates={"n_span": span},
            coupling_updates={"comm_nspan": span},
        )
