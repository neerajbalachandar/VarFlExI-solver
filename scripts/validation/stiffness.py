"""Young's modulus sweep.

The solid reads the top-level key ``E`` (config/solid_params.yaml).  The old
script wrote ``material.E``, which created a nested mapping nobody reads (and
that the fluid parser cannot load), so every case ran the baseline E (AUDIT F16).

Usage: python scripts/validation/stiffness.py [--dry-run] [--overwrite] [--results-root DIR]
"""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from run_case import run_case, sweep_cli

YOUNGS_MODULI = [7.0e10, 4.0e10, 2.0e10]   # [Pa]

if __name__ == "__main__":
    sweep_cli(__doc__)
    for E in YOUNGS_MODULI:
        run_case(case_name=f"E_{E:.2e}", solid_updates={"E": float(E)})
