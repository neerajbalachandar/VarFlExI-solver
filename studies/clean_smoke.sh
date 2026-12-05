#!/usr/bin/env bash
# Remove the outputs of the pipeline smoke tests (COMMANDS.md step 0.2) so that no smoke number is
# left in results/, tables/ or figures/, then re-run the affected analyses (cheap) so that their
# tables are rebuilt from the real results only.
#
#   studies/clean_smoke.sh          list what would be removed
#   studies/clean_smoke.sh --yes    remove it
#
# Not touched: finite_rotations/results/coupled_smoke (an item of the finite-rotation verification
# gate, cited in its table), mms/results (verification), work_conservation/results/operator
# (offline operator verification), flutter/results/linear_pk.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

TARGETS=(
  heathcote_validation/results/smoke
  parameter_sweeps/results/smoke parameter_sweeps/figures/smoke
  time_complexity/results/smoke
  work_conservation/results/smoke work_conservation/results/smoke_run.log
  flutter/results/smoke
)
# tables built only from smoke sets; the analyses below rebuild what real results support
TABLES=(
  parameter_sweeps/tables/smoke_* parameter_sweeps/tables/run_summary.csv
  work_conservation/tables/coupled_smoke.* work_conservation/tables/wc_table3_coupled.tex
  time_complexity/tables/tc_*
)

present=()
for p in "${TARGETS[@]}" ${TABLES[@]}; do [ -e "$p" ] && present+=("$p"); done
if [ ${#present[@]} -eq 0 ]; then
  echo "no smoke outputs present"
  exit 0
fi
printf '%s\n' "${present[@]}" | while read -r p; do echo "  $(du -sh "$p" | cut -f1)  $p"; done
if [ "${1:-}" != "--yes" ]; then
  echo "dry run: pass --yes to remove the above"
  exit 0
fi
rm -rf "${present[@]}"

# shellcheck disable=SC1091
source "$HERE/common/env.sh"
export MPLBACKEND=Agg
(cd heathcote_validation && python analysis/heathcote_analysis.py >/dev/null) || true
(cd parameter_sweeps && python analysis/sensitivity_analysis.py >/dev/null) || true
(cd work_conservation && python analysis/work_conservation_analysis.py >/dev/null) || true
(cd time_complexity && python analysis/time_complexity_analysis.py >/dev/null 2>&1) || true
(cd flutter && python analysis/flutter_analysis.py >/dev/null) || true
echo "removed; analyses re-run on the remaining results"
