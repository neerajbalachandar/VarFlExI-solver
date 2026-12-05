#!/usr/bin/env bash
# Time-complexity benchmark of the coupled solver (paper Sec. 4.2 / 5.1, Table 6).
#
#   ./run.sh                                  # smoke set (minutes) + analysis
#   ./run.sh --set scaling_nspan --set scaling_pps
#   ./run.sh --set all --threads 1 --cpu-list 2-5 --resume
#   ./run.sh --analyse-only                   # figures/ + tables/ from results/
#
# Every option except --analyse-only is passed to benchmark.py (see
# `python benchmark.py --help`). Benchmark on an otherwise idle machine: the
# load average before/after each run is recorded in benchmark_metadata.yaml.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"

# ./run.sh paper [--cpu-list 2-5]  the paper set (revision plan P3): Table 6 (8 cases x 3 repeats on
#   the Table 3 baseline, 100 steps), the scaling sets scaling_nspan / scaling_solid_mesh / scaling_pps
#   (exponents of the cost model; the committed smoke exponents are NOT publishable) and
#   particle_growth (600 steps, fluid cost vs N_p); 1 thread, resumable. Pin to idle cores with
#   --cpu-list. Results: results/<set>/benchmark_runs.csv; tables/ via the analysis.
if [ "${1:-}" = "paper" ]; then
  shift
  set -- --set paper_table6 --set scaling_nspan --set scaling_solid_mesh --set scaling_pps \
         --set particle_growth --threads 1 --resume --keep-going "$@"
fi

ANALYSE_ONLY=0
ARGS=()
for arg in "$@"; do
  if [ "$arg" = "--analyse-only" ]; then ANALYSE_ONLY=1; else ARGS+=("$arg"); fi
done

if [ "$ANALYSE_ONLY" -eq 0 ]; then
  python benchmark.py "${ARGS[@]+"${ARGS[@]}"}"
fi
python analysis/time_complexity_analysis.py
