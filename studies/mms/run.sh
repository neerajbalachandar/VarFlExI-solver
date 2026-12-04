#!/usr/bin/env bash
# Method of manufactured solutions (paper Sec. 6-7, Tables 7-12, Fig. 5).
# The code is verification/mms_2; this study runs it on the paper baseline
# geometry/material (studies/common/baseline, via mms_config.yaml) and writes
# results/, figures/ and tables/ here.
#
#   ./run.sh scalar        # scalar generalized-alpha check            (seconds)
#   ./run.sh structural    # plate spatial + temporal MMS              (~3 min)
#   ./run.sh transfer      # CRM / MC-CRM / RBF force + displacement   (~2 min)
#   ./run.sh vpm           # free-space rVPM field (Julia)             (~20-40 min)
#   ./run.sh coupled       # two-way r = 1,2,4,8; other variants r = 1,2,4
#   ./run.sh coupled --levels 1,2,4,8 --variants two_way   # explicitly run the paper's two-way path
#   ./run.sh selftest      # analytic identities + Julia/Python agreement
#   ./run.sh all           # selftest scalar structural transfer vpm coupled, then analysis
#   ./run.sh --analyse-only  (or: ./run.sh <study> --analyse-only: skip the run)
#   ./run.sh --plot-only   # regenerate only Fig. 5 from existing results/ CSV/JSON
#
# Every study ends with the analysis (figures/ + tables/ + results/MMS_REPORT.md).
# Extra options are passed to verification/mms_2/run_mms.py (--levels, --variants, --parts).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
ROOT="$VARFLEXI_ROOT"
if [ "${1:-}" = "--plot-only" ]; then
  shift
  exec python "$HERE/analysis/fig5_plot.py" "$@"
fi
# The MMS runs Julia with several threads (direct-sum Eulerian reconstruction);
# env.sh pins 1 for timing studies. Override with MMS_JULIA_THREADS.
export JULIA_NUM_THREADS="${MMS_JULIA_THREADS:-8}"
export FLOWUNSTEADY_PROJECT="${FLOWUNSTEADY_PROJECT:-$(cd "$ROOT/.." && pwd)}"
export JULIA_BIN="${JULIA_BIN:-julia}"
export MMS_PYTHON="${MMS_PYTHON:-$(command -v python)}"
CONFIG="$HERE/mms_config.yaml"

STUDY="${1:-all}"
[ $# -gt 0 ] && shift
ANALYSE_ONLY=0
ARGS=()
for arg in "$@"; do
  if [ "$arg" = "--analyse-only" ]; then ANALYSE_ONLY=1; else ARGS+=("$arg"); fi
done
if [ "$STUDY" = "--analyse-only" ]; then ANALYSE_ONLY=1; STUDY=none; fi

mms() { (cd "$ROOT" && python verification/mms_2/run_mms.py "$@" --config "$CONFIG" "${ARGS[@]+"${ARGS[@]}"}"); }

if [ "$ANALYSE_ONLY" -eq 0 ]; then
  case "$STUDY" in
    scalar)     mms structural --parts scalar ;;
    structural) mms structural --parts spatial,temporal ;;
    transfer)   mms transfer ;;
    vpm)        mms vpm ;;
    coupled)    mms coupled ;;
    selftest)   mms selftest ;;
    all)        mms selftest; mms structural --parts scalar,spatial,temporal; mms transfer; mms vpm; mms coupled ;;
    none)       ;;
    *) echo "unknown study '$STUDY' (scalar|structural|transfer|vpm|coupled|selftest|all|--analyse-only)" >&2; exit 2 ;;
  esac
fi
(cd "$ROOT" && python verification/mms_2/run_mms.py report --config "$CONFIG" >/dev/null)
python "$HERE/analysis/mms_analysis.py"
