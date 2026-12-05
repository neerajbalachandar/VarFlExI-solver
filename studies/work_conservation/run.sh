#!/usr/bin/env bash
# Interface work conservation without a transpose relation (paper Sec. 3.3-3.5, 4.1, Table 4).
#
#   ./run.sh operator [operator_verification.py args]   # offline proof check (FEniCS + one Julia call), ~1 min
#   ./run.sh coupled [run_study.py args]                # coupled cases from cases.yaml (default set: smoke)
#   ./run.sh coupled --set operators --resume           # Table 3 discretisation, 4 operator pairs (~2 h each)
#   ./run.sh --analyse-only [--sets smoke,operators]    # figures/ + tables/ from results/
#   ./run.sh all                                        # operator + coupled smoke + analysis
#   ./run.sh paper [--shard I/N --port P]               # operator + coupled set operators + analysis
# Disk: particle-field snapshots (HDF5, visualisation / optional wake_field.py only; no paper item
# reads them) are written every NSTEPS_SAVE steps in the paper target (default 500; ~0.2 kB per
# particle per snapshot, the Table 3 wake reaches ~2e5 particles). NSTEPS_SAVE=40 restores dense output.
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
  paper)
    # Table 4 (operator verification) + the coupled operator comparison at the Table 3
    # discretisation (set operators, 9 pairs x 1.5 s, resumable; --shard I/N --port P to split).
    # Results: results/operator/, results/operators/<pair>/
    # With --shard I/N only shard 0 runs the offline operator verification (~15 min), so that
    # parallel shards do not write results/operator/ at the same time.
    shard0=1
    prev=""
    for a in "$@"; do
      if [ "$prev" = "--shard" ] && [ "${a%%/*}" != "0" ]; then shard0=0; fi
      case "$a" in --shard=0/*) ;; --shard=*) shard0=0 ;; esac
      prev="$a"
    done
    if [ "$shard0" -eq 1 ]; then python operator_verification.py; fi
    python ../common/run_study.py --set operators --resume --keep-going \
      --override fluid.nsteps_save="${NSTEPS_SAVE:-500}" "$@" \
      || echo "[work_conservation] some operator pairs failed; see results/operators/<pair>/run.log" >&2
    python analysis/work_conservation_analysis.py
    ;;
  all)
    python operator_verification.py
    python ../common/run_study.py --set smoke --resume
    python analysis/work_conservation_analysis.py
    ;;
  *)
    echo "usage: $0 {operator|coupled|paper|--analyse-only|all} [args]" >&2
    exit 2
    ;;
esac
