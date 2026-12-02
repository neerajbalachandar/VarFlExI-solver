#!/usr/bin/env bash
# Heathcote et al. (2008) heaving-plate validation (paper Sec. 5) through the production solver.
#   ./run.sh --list                        sets and cases
#   ./run.sh --set smoke                   pipeline check (minutes)
#   ./run.sh --set fig3_kg182 --resume     any set of cases.yaml (see README for cost)
#   ./run.sh --analyse-only                figures/ and tables/ from results/ (headless)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"
if [ "${1:-}" = "--analyse-only" ]; then
  shift
  export MPLBACKEND=Agg
  exec python analysis/heathcote_analysis.py "$@"
fi
exec python ../common/run_study.py "$@"
