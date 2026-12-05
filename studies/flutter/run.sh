#!/usr/bin/env bash
# Aeroelastic instability (flutter / divergence) U-sweep (revision plan P1).
#
#   ./run.sh pk                 linear p-k estimate of the u_sweep plate -> results/linear_pk/ (~1 min)
#   ./run.sh --set smoke        pipeline check (~3 min)
#   ./run.sh paper [--shard I/N --port P]   pk + u_sweep (8 speeds, resumable) + analysis
#   ./run.sh --analyse-only     tables/flutter_sweep.csv, tables/flutter_table.tex
# Anything else is passed to ../common/run_study.py (default set u_sweep).
# Results: results/u_sweep/U<speed>/ ; the paper figure is written by studies/paper/run.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../common/env.sh"
cd "$HERE"
export MPLBACKEND="${MPLBACKEND:-Agg}"
pk() {
  # same plate as the u_sweep cases (E from make_cases.py, mesh 12 x 48)
  E=$(python -c "import make_cases as m; print(m.E_FLUTTER)")
  python linear_pk.py --E "$E" --nx 12 --ny 48 --u 2:60:59 --out results/linear_pk
}
case "${1:-}" in
  pk)  pk ;;
  paper) shift
         [ -f results/linear_pk/pk_summary.json ] || pk
         # post-critical cases may stop (regime `failed` in the table): keep going, do not rerun them
         python ../common/run_study.py --set u_sweep --resume --skip-failed --keep-going "$@" \
           || echo "[flutter] some speeds failed (reported as regime 'failed')" >&2
         python analysis/flutter_analysis.py ;;
  --analyse-only|--analyze-only) python analysis/flutter_analysis.py ;;
  *) exec python ../common/run_study.py "$@" ;;
esac
