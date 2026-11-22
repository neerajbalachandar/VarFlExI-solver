"""Not a sweep.

The method-of-manufactured-solutions verification lives in verification/mms_2/
(see verification/mms_2/README.md and run_mms.py); it needs its own manifests
and drivers and cannot be expressed as a run_case parameter update.
"""

import sys

if __name__ == "__main__":
    sys.exit("MMS verification is not a run_case sweep: see verification/mms_2/README.md (run_mms.py).")
