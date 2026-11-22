"""Not a sweep.

Tip displacement and strain energy versus time for several dt are outputs of
the dt sweep (scripts/solver/dt.py); plot them with notebooks/convergence.py
(setting "dt").  This file only exists so that `run_case.py --list-studies`
explains where that study lives.
"""

import sys

if __name__ == "__main__":
    sys.exit(
        "tip_displacement is not a separate sweep: run scripts/solver/dt.py and plot "
        "tip displacement with notebooks/convergence.py (setting 'dt')."
    )
