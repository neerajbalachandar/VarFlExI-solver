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
    # The offline verification takes ~15 min and ~9 GB (n_span = 160 levels; rbf_p2 is skipped where
    # its P2 trace is too large, see RBF_P2_MAX_NODES). SKIP_OPV=1 skips it when results/operator/
    # is already complete.
    if [ "$shard0" -eq 1 ] && [ -z "${SKIP_OPV:-}" ]; then python operator_verification.py; fi
    # Wake particles farther than SPHERE_FACTOR x span (default 2.5 x 0.8 m = 2.0 m) from x = 0.5 b are
    # removed every step (FLOWUnsteady remove_particles_sphere): the wake is cut ~3 spans (20 chords)
    # behind the wing instead of never (baseline 50 spans). Checked against the uncut 1.5-s Table 3 run
    # (mean CL, CD, tip deflection, frequency over t* 40-66.7); SPHERE_FACTOR=50 restores the old setting.
    python ../common/run_study.py --set operators --resume --keep-going \
      --override fluid.nsteps_save="${NSTEPS_SAVE:-500}" --override fluid.sphere_factor="${SPHERE_FACTOR:-2.5}" "$@" \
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
