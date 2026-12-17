#!/usr/bin/env bash
# Interface work conservation without a transpose relation (paper Sec. 3.3-3.5, 4.1).
# Three operator pairs (loads / geometry): CRM / CRM, RBF / RBF, MC-CRM_l / CRM (production).
#
#   ./run.sh operator [operator_verification.py args]   # offline operator check (FEniCS + one Julia call), a few min
#   ./run.sh coupled [run_study.py args]                # coupled cases from cases.yaml (default set: smoke)
#   ./run.sh --analyse-only [--sets operators]          # tables/ (+ diagnostic figures/) from results/
#   ./run.sh all                                        # operator + coupled smoke + analysis
#   ./run.sh paper [--shard I/N --port P]               # operator + coupled set operators (3 cases, Table 3
#                                                       # discretisation, 0.5 s = 500 steps, ~2 h each) + analysis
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
    # Operator verification + the coupled comparison at the Table 3 discretisation
    # (set operators: 3 pairs x 0.5 s, resumable; --shard I/N --port P to split).
    # Results: results/operator/, results/operators/<pair>/
    # With --shard I/N only shard 0 runs the offline operator verification, so that
    # parallel shards do not write results/operator/ at the same time.
    shard0=1
    prev=""
    for a in "$@"; do
      if [ "$prev" = "--shard" ] && [ "${a%%/*}" != "0" ]; then shard0=0; fi
      case "$a" in --shard=0/*) ;; --shard=*) shard0=0 ;; esac
      prev="$a"
    done
    # SKIP_OPV=1 skips the offline verification when results/operator/ is already complete.
    if [ "$shard0" -eq 1 ] && [ -z "${SKIP_OPV:-}" ]; then python operator_verification.py; fi
    # Wake particles farther than SPHERE_FACTOR x span (default 2.5 x 0.8 m = 2.0 m) from x = 0.5 b are
    # removed every step (FLOWUnsteady remove_particles_sphere): the wake is cut ~3 spans (20 chords)
    # behind the wing instead of never (baseline 50 spans). Checked against an uncut 1.5-s run of the Table 3 baseline (not this study)
    # (mean CL, CD, tip deflection, frequency over t* 40-66.7); SPHERE_FACTOR=50 restores the old setting.
    python ../common/run_study.py --set operators --resume --keep-going \
      --override fluid.nsteps_save="${NSTEPS_SAVE:-500}" --override fluid.sphere_factor="${SPHERE_FACTOR:-2.5}" "$@" \
      || echo "[work_conservation] some operator pairs failed; see results/operators/<pair>/run.log" >&2
    python analysis/work_conservation_analysis.py
    ;;
  all)
    python operator_verification.py
    python ../common/run_study.py --set smoke --resume
    python analysis/work_conservation_analysis.py --sets smoke,operators
    ;;
  *)
    echo "usage: $0 {operator|coupled|paper|--analyse-only|all} [args]" >&2
    exit 2
    ;;
esac
