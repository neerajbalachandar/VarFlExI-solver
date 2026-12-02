#!/usr/bin/env bash
# Appendix A.1 parameter sweeps / convergence study.
#
#   ./run.sh                       # default sets (conv_*), one case after another
#   ./run.sh --set smoke           # pipeline test (minutes)
#   ./run.sh --set paper_dt --resume
#   ./run.sh --list | --dry-run    # any option of ../common/run_study.py
#   ./run.sh --analyse-only [--sets smoke,conv_dt]   # figures/ + tables/ from results/
#
# Everything except --analyse-only is passed to ../common/run_study.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"
export MPLBACKEND="${MPLBACKEND:-Agg}"

if [ "${1:-}" = "--analyse-only" ] || [ "${1:-}" = "--analyze-only" ]; then
  shift
  exec python analysis/sensitivity_analysis.py "$@"
fi

python ../common/run_study.py "$@"
