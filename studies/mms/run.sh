#!/usr/bin/env bash
# Method of manufactured solutions (paper Sec. 6-7, Tables 7-12, Fig. 5).
# The code is verification/mms_2; this study runs it on the paper baseline
# geometry/material (studies/common/baseline, via mms_config.yaml) and writes
# results/, figures/ and tables/ here.
#
#   ./run.sh scalar        # scalar generalized-alpha check            (seconds)
#   ./run.sh structural    # plate spatial + temporal MMS, small and finite rotations (~25 min)
#   ./run.sh finite        # finite rotations only: plate spatial + temporal (rotation_model finite,
#                          #   rotations ~1 rad, ~20 min) and the coupled two_way_finite variant
#                          #   r = 1,2,4,8 (~1-1.5 h)
#   ./run.sh transfer      # CRM / MC-CRM / RBF force + displacement   (~2 min)
#   ./run.sh vpm           # free-space rVPM field (Julia)             (~20-40 min)
#   ./run.sh diagnostics   # force-transfer MMS on aligned + cut meshes (wc_table4)  (~15 min)
#   ./run.sh coupled       # all four variants r = 1,2,4,8 (incl. two_way_finite)  (~3-4 h)
#   ./run.sh coupled --variants prescribed_structure,bc_without_surface_velocity   # only the controls
#   ./run.sh coupled_line  # coupled MMS (two_way, prescribed_structure) with the line_mccrm force transfer -> results/line_mccrm/ (~1.5 h)
#   ./run.sh selftest      # analytic identities + Julia/Python agreement
#   ./run.sh all | paper   # selftest scalar structural transfer diagnostics vpm coupled, then analysis (= the paper set)
#   ./run.sh --analyse-only  (or: ./run.sh <study> --analyse-only: skip the run)
#   ./run.sh --plot-only   # regenerate only Fig. 5 (written to studies/paper/figures/fig5_mms.pdf)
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
# Per-study convergence plots of verification/mms_2 only with VARFLEXI_DIAGNOSTICS=1;
# the paper Fig. 5 is written by studies/paper/paper_results.py.
export MMS_PLOTS="${VARFLEXI_DIAGNOSTICS:-0}"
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
    structural) mms structural --parts spatial,temporal,spatial_finite,temporal_finite ;;
    finite)     mms structural --parts spatial_finite,temporal_finite
                mms coupled --variants two_way_finite ;;
    transfer)   mms transfer ;;
    diagnostics) (cd "$ROOT" && python verification/mms_2/study_transfer_diagnostics.py --config "$CONFIG" \
                   --out "$HERE/results/transfer_diagnostics" "${ARGS[@]+"${ARGS[@]}"}") ;;
    vpm)        mms vpm ;;
    coupled)    mms coupled ;;
    coupled_line) (cd "$ROOT" && python verification/mms_2/run_mms.py coupled --config "$HERE/mms_config_line_mccrm.yaml" \
                   --results "$HERE/results/line_mccrm" --variants two_way,prescribed_structure "${ARGS[@]+"${ARGS[@]}"}")
                (cd "$ROOT" && python verification/mms_2/run_mms.py report --config "$HERE/mms_config_line_mccrm.yaml" \
                   --results "$HERE/results/line_mccrm") ;;
    selftest)   mms selftest ;;
    paper|all)  mms selftest; mms structural --parts scalar,spatial,temporal,spatial_finite,temporal_finite; mms transfer
                (cd "$ROOT" && python verification/mms_2/study_transfer_diagnostics.py --config "$CONFIG" \
                   --out "$HERE/results/transfer_diagnostics")
                mms vpm; mms coupled ;;
    none)       ;;
    *) echo "unknown study '$STUDY' (scalar|structural|finite|transfer|diagnostics|vpm|coupled|selftest|all|paper|--analyse-only)" >&2; exit 2 ;;
  esac
fi
(cd "$ROOT" && python verification/mms_2/run_mms.py report --config "$CONFIG" >/dev/null)
python "$HERE/analysis/mms_analysis.py"
