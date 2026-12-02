#!/usr/bin/env bash
# Interface work conservation without a transpose relation (paper Sec. 3.3-3.5, 4.1, Table 4).
#
#   ./run.sh operator [operator_verification.py args]   # offline proof check (FEniCS + one Julia call), ~1 min
#   ./run.sh coupled [run_study.py args]                # coupled cases from cases.yaml (default set: smoke)
#   ./run.sh coupled --set operators --resume           # Table 3 discretisation, 4 operator pairs (~2 h each)
#   ./run.sh --analyse-only [--sets smoke,operators]    # figures/ + tables/ from results/
#   ./run.sh all                                        # operator + coupled smoke + analysis
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"
export MPLBACKEND="${MPLBACKEND:-Agg}"

cmd="${1:-all}"
[ $# -gt 0 ] && shift
case "$cmd" in
  operator)
    python operator_verification.py "$@"
    ;;
  coupled)
    python ../common/run_study.py "$@"
    ;;
  --analyse-only|--analyze-only|analyse|analyze)
    python analysis/work_conservation_analysis.py "$@"
    ;;
  all)
    python operator_verification.py
    python ../common/run_study.py --set smoke --resume
    python analysis/work_conservation_analysis.py
    ;;
  *)
    echo "usage: $0 {operator|coupled|--analyse-only|all} [args]" >&2
    exit 2
    ;;
esac
