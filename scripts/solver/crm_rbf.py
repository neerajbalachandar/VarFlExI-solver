"""Interface-transfer operator comparison.

Each case sets the force operator, the displacement operator and the CRM
moment correction explicitly and is named after the full triple, so a case
called crm_crm really uses CRM in both directions (AUDIT F50: the previous
script switched only force_transfer_mode, leaving the displacement transfer at
the baseline value).

Usage: python scripts/solver/crm_rbf.py [--dry-run] [--overwrite] [--results-root DIR]
"""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from run_case import run_case, sweep_cli

# (force_transfer_mode, displacement_transfer_mode, crm_moment_conservative)
TRANSFER_CASES = [
    ("crm", "crm", False),
    ("crm", "crm", True),
    ("rbf", "rbf", False),
    ("rbf", "crm", False),
]


def case_name(force_mode: str, displacement_mode: str, moment_conservative: bool) -> str:
    suffix = "_moment" if moment_conservative else ""
    return f"force_{force_mode}{suffix}_disp_{displacement_mode}"


if __name__ == "__main__":
    sweep_cli(__doc__)
    for force_mode, displacement_mode, moment_conservative in TRANSFER_CASES:
        run_case(
            case_name=case_name(force_mode, displacement_mode, moment_conservative),
            coupling_updates={
                "force_transfer_mode": force_mode,
                "displacement_transfer_mode": displacement_mode,
                "crm_moment_conservative": moment_conservative,
            },
        )
