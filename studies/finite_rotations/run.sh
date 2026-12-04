#!/usr/bin/env bash
# Finite-rotation Reissner-Mindlin plate: verification gate (studies/TODO.md Sec. 2).
#
#   ./run.sh tests                 unit tests of the rotation utilities (~10 s)
#   ./run.sh verify [study|all]    patch | objectivity | rollup | cantilever | mms_spatial |
#                                  mms_temporal | newton   (all: ~15-30 min)
#   ./run.sh coupled [run_study args]   coupled smoke cases (default set coupled_smoke;
#                                  --set coupled_flexible for a large-deflection coupled run)
#   ./run.sh --analyse-only        figures/ + tables/finite_rotation_gate.{md,tex,csv}
#   ./run.sh all                   tests + verify all + coupled_smoke + analysis
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"
export MPLBACKEND="${MPLBACKEND:-Agg}"
cmd="${1:-all}"; [ $# -gt 0 ] && shift
case "$cmd" in
  tests)    python ../../solid/tests/test_finite_rotation.py ;;
  verify)   python verify.py "${1:-all}" ;;
  coupled)  python ../common/run_study.py "$@" ;;
  --analyse-only|analyse) python analysis/finite_rotation_analysis.py ;;
  all)      python ../../solid/tests/test_finite_rotation.py
            python verify.py all
            python ../common/run_study.py --set coupled_smoke --resume
            python analysis/finite_rotation_analysis.py ;;
  *) echo "usage: $0 {tests|verify [study]|coupled [args]|--analyse-only|all}" >&2; exit 2 ;;
esac
